"""M1: Summary memory (rolling summary, rewritten after every turn).

Design (documented in MEMORY.md):
  - After each turn the backbone model rewrites a short bullet summary of what the USER has
    said. Input to the rewrite = old summary + new user message only. The assistant's answer
    and the retrieved documents are never summarised (no tool/search output in memory, and
    no drift from the model's own mistakes).
  - Corrections replace the old fact; the old version is dropped.
  - Sections the assistant already cited are kept OUTSIDE the LLM summary, as a list built
    from Answer.citations, so the model cannot corrupt or invent them.
  - The summary is hard-capped at MAX_SUMMARY_TOKENS (override with env QA_M1_MAX_TOKENS
    for the Step 5 memory experiment) and trimmed to the harness budget when read.
  - If the model call fails or returns something unusable (empty, JSON), the new user
    message is appended to the old summary so no information is lost.
"""
from __future__ import annotations

import os
import re

from .base import Memory, MemoryRead

DEFAULT_MAX_TOKENS = 200

SUMMARY_SYSTEM = """You keep a short running summary of what the USER has told a legal assistant.
You are given the CURRENT SUMMARY and the user's NEW MESSAGE. Write the UPDATED SUMMARY.

Rules:
1. Output only a bullet list, one fact per line, each line starting with "- ". No introduction, no headings.
2. Keep every fact the user stated that could matter legally: who did what to whom, relationships, exact dates, exact amounts, places, the kind of dispute or offence, any section, Act or case the user named (exact numbers and names), what the user has already done (for example filed an FIR or sent a notice), and any request about answer style or format.
3. If the new message corrects or contradicts an earlier fact, REPLACE the old fact with the corrected one. Do not keep the old version.
4. Never add legal advice, conclusions, guesses, or section numbers that the user did not state. Record only what the user said.
5. A question is not a fact. Do not record the question itself, but if it names a section, Act or topic, record that.
6. If the new message adds nothing new, return the current summary unchanged.
7. Keep the whole summary under {max_words} words. If it is too long, shorten the wording and merge minor details, but never drop dates, amounts, names or the main dispute."""

SUMMARY_USER = """CURRENT SUMMARY:
{summary}

NEW USER MESSAGE:
\"\"\"{msg}\"\"\"

UPDATED SUMMARY:"""


class SummaryMemory(Memory):
    code = "M1"
    backend = None
    seed = 13

    def __init__(self, max_summary_tokens: int | None = None):
        env = os.environ.get("QA_M1_MAX_TOKENS")
        self.max_tokens = max_summary_tokens or (int(env) if env else DEFAULT_MAX_TOKENS)
        self.summary: dict[str, str] = {}
        self.cited: dict[str, list[str]] = {}
        # cost of the summary-writing calls (not part of the per-turn tokens the harness logs)
        self.write_tokens_in = 0
        self.write_tokens_out = 0
        self.write_calls = 0
        self.fallbacks = 0

    # ------------------------------------------------------------ helpers
    def _count(self, text: str) -> int:
        if self.backend is not None and hasattr(self.backend, "count_tokens"):
            return self.backend.count_tokens(text)
        return max(1, len(text) // 4)

    def _trim(self, lines: list[str], budget: int) -> list[str]:
        """Drop lines from the end until the text fits (oldest facts are kept)."""
        lines = list(lines)
        while lines and self._count("\n".join(lines)) > budget:
            lines.pop()
        return lines

    @staticmethod
    def _clean(raw: str) -> list[str]:
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).replace("```", "").strip()
        if not raw or raw.lstrip().startswith("{"):   # empty, or a JSON answer instead of a summary
            return []
        lines = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln or ln.lower().startswith(("updated summary", "summary")):
                continue
            ln = ln.lstrip("*•").strip()
            if not ln.startswith("-"):
                ln = "- " + ln
            lines.append(ln)
        return lines

    def _generate(self, messages):
        """Summaries are always written by the BASE model (adapter off), so the fine-tuned
        answer format cannot leak into memory and M1+A0 / M1+A1 share one summary quality."""
        model = getattr(self.backend, "model", None)
        if model is not None and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                return self.backend.generate(messages, self.seed)
        return self.backend.generate(messages, self.seed)

    # ------------------------------------------------------------ interface
    def reset(self, session_id):
        self.summary[session_id] = ""
        self.cited[session_id] = []

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        summary = self.summary.get(session_id, "")
        cited = self.cited.get(session_id, [])
        if not summary and not cited:
            return MemoryRead(text="", doc_ids=[], items=[], retrieval_hint="")
        lines = [ln for ln in summary.splitlines() if ln.strip()]
        extra = [f"- Sections the assistant already cited: {', '.join(cited)}"] if cited else []
        # fit the summary into the budget, leaving room for the cited-sections line
        reserve = count_tokens("\n".join(extra)) if extra else 0
        keep = []
        for ln in lines:
            if count_tokens("\n".join(keep + [ln])) + reserve > budget_tokens:
                break
            keep.append(ln)
        text = "\n".join(keep + extra)
        # retrieval hint: the user facts as plain words, so the retriever can find the topic
        hint = " ".join(re.sub(r"^-\s*", "", ln) for ln in keep)
        return MemoryRead(text=text, doc_ids=list(cited), items=[{"line": ln} for ln in keep + extra],
                          retrieval_hint=hint)

    def write(self, session_id, turn, user_msg, answer, state):
        old = self.summary.get(session_id, "")
        # sections the assistant cited (built from the structured answer, not from the model's prose)
        cited = self.cited.setdefault(session_id, [])
        for c in getattr(answer, "citations", []) or []:
            if c not in cited:
                cited.append(c)
        del cited[:-8]

        max_words = max(40, int(self.max_tokens * 0.6))
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM.format(max_words=max_words)},
            {"role": "user", "content": SUMMARY_USER.format(summary=old or "(empty)", msg=user_msg.strip())},
        ]
        lines, used_fallback = [], False
        try:
            raw, tin, tout = self._generate(messages)
            self.write_tokens_in += tin
            self.write_tokens_out += tout
            self.write_calls += 1
            lines = self._clean(raw)
        except Exception:
            lines = []
        if lines:
            lines = self._trim(lines, self.max_tokens)
        else:  # fallback: never lose the user's words
            used_fallback = True
            self.fallbacks += 1
            lines = [ln for ln in old.splitlines() if ln.strip()] + ["- " + user_msg.strip()[:300]]
        self.summary[session_id] = "\n".join(lines)
        return [{"turn": turn, "stored": "summary", "fallback": used_fallback,
                 "summary_tokens": self._count(self.summary[session_id]), "summary": self.summary[session_id]}]