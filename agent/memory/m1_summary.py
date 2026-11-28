"""M1: Summary memory (rolling summary, rewritten after every turn).

Design (documented in MEMORY.md):
  - After each turn the BASE model (adapter switched off) rewrites a short bullet summary of
    what the USER has said. Input to the rewrite = old summary + new user message only. The
    assistant's answer and the retrieved documents are never summarised (no tool/search
    output in memory, and no drift from the model's own mistakes).
  - Messages that are only a question add no facts, so the rewrite is skipped for them
    (this stops the model from inventing "facts" while answering). A question that names a
    section ("What does section 302 say?") is still processed.
  - Corrections replace the old fact; the old version is dropped.
  - Code guards drop summary lines the user did not say (recorded questions, meta notes,
    section numbers the user never gave).
  - The same call also writes one "SEARCH:" line of plain legal terms. It is used only as
    the retrieval hint (to bridge the gap between everyday words and statute wording) and is
    never shown to the model.
  - Sections the assistant already cited are kept OUTSIDE the LLM summary, from
    Answer.citations, so the model cannot corrupt or invent them.
  - The summary is hard-capped at max_tokens (env QA_M1_MAX_TOKENS overrides it for the
    Step 5 memory experiment) and trimmed to the harness budget when read.
  - If the model call fails or returns something unusable, the new user message is appended
    to the old summary so no information is lost.
"""
from __future__ import annotations

import os
import re

from .base import Memory, MemoryRead

DEFAULT_MAX_TOKENS = 200

SUMMARY_SYSTEM = """You keep a short running summary of what the USER has told a legal assistant.
You are given the CURRENT SUMMARY and the user's NEW MESSAGE. Write the UPDATED SUMMARY.

Rules:
1. Output a bullet list, one fact per line, each line starting with "- ". No introduction, no headings, no notes in brackets. After the bullets, add ONE last line starting with "SEARCH:" (see rule 8).
2. Keep every fact the user stated that could matter legally: who did what to whom, relationships, exact dates, exact amounts, places, the kind of dispute or offence, any section, Act or case the user named (exact numbers and names), what the user has already done (for example filed an FIR or sent a notice), and any request about answer style or format.
3. If the new message corrects or contradicts an earlier fact, REPLACE the old fact with the corrected one. Do not keep the old version.
4. In the bullets, record ONLY what the user said. Never add legal advice, conclusions, inferences or section numbers the user did not state. For example, never write that no offence occurred, that something was voluntary, or that a law applies.
5. Never record the user's questions or requests (no lines like "The user asks..."). If a question names a section, Act or case, record only that name.
6. If the new message adds nothing new, return the current summary unchanged.
7. Keep the bullets under {max_words} words. If too long, shorten the wording and merge minor details, but never drop dates, amounts, names or the main dispute.
8. The SEARCH line has 3 to 6 plain legal words that a statute or judgment would use for the conduct the user describes (for example: theft moveable property dishonestly). These words are only used to look up law texts. Base them on the corrected facts, and update them if the facts change.

Example of a correction.
CURRENT SUMMARY:
- Bilal stole Rs. 350,000 from the user's house on 10 September 2026.
SEARCH: theft moveable property dishonestly
NEW MESSAGE: Sorry, I handed him the money myself so he could buy a car for me, and he spent it on himself.
UPDATED SUMMARY:
- On 10 September 2026 the user handed Bilal Rs. 350,000 to buy a car for the user.
- Bilal spent the money on himself.
SEARCH: criminal breach of trust entrusted property dishonestly misappropriates"""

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
        self.user_text: dict[str, str] = {}     # everything the user has said (for the guard)
        self.search: dict[str, str] = {}        # legal search terms (retrieval hint only)
        # cost of the summary-writing calls (not part of the per-turn tokens the harness logs)
        self.write_tokens_in = 0
        self.write_tokens_out = 0
        self.write_calls = 0
        self.fallbacks = 0
        self.skipped = 0                         # question-only turns where no rewrite was made

    # ------------------------------------------------------------ helpers
    def _count(self, text: str) -> int:
        if self.backend is not None and hasattr(self.backend, "count_tokens"):
            return self.backend.count_tokens(text)
        return max(1, len(text) // 4)

    def _trim(self, lines: list[str], budget: int) -> list[str]:
        """Last resort if the model ignores the length rule: drop lines from the end."""
        lines = list(lines)
        while len(lines) > 1 and self._count("\n".join(lines)) > budget:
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
            if not ln or ln.lower().startswith(("updated summary", "summary", "search:")):
                continue
            ln = ln.lstrip("*•").strip()
            if not ln.startswith("-"):
                ln = "- " + ln
            lines.append(ln)
        return lines

    @staticmethod
    def _guard(lines: list[str], user_text: str) -> list[str]:
        """Drop lines the user did not say: meta notes, recorded questions, and section
        numbers the user never gave."""
        seen = set(re.findall(r"\d+[A-Za-z]?", user_text))
        keep = []
        for ln in lines:
            if re.match(r"-\s*\(", ln) or re.search(r"\b(note:|the user'?s? question|request for)", ln, flags=re.I):
                continue
            if re.match(r"-\s*(the )?user\s+(asks?|asked|wants?|is asking|requests?|would like)", ln, flags=re.I):
                continue
            nums = re.findall(r"(?:sections?|sec\.|s\.)\s*(\d+[A-Za-z]?)", ln, flags=re.I)
            if any(n not in seen for n in nums):
                continue
            keep.append(ln)
        return keep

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
        self.user_text[session_id] = ""
        self.search[session_id] = ""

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
        hint = self.search.get(session_id, "")      # legal search terms; never shown to the model
        return MemoryRead(text=text, doc_ids=list(cited), items=[{"line": ln} for ln in keep + extra],
                          retrieval_hint=hint)

    def write(self, session_id, turn, user_msg, answer, state):
        old = self.summary.get(session_id, "")
        old_search = self.search.get(session_id, "")
        self.user_text[session_id] = self.user_text.get(session_id, "") + " " + user_msg

        # sections the assistant cited (from the structured answer, not from the model's prose)
        cited = self.cited.setdefault(session_id, [])
        for c in getattr(answer, "citations", []) or []:
            if c not in cited:
                cited.append(c)
        del cited[:-8]

        # a pure question adds no facts: skip the rewrite so the model cannot invent any
        has_ref = re.search(r"\b(section|sec\.|s\.)\s*\d", user_msg, flags=re.I)
        if not has_ref:
            facts = [s for s in re.split(r"(?<=[.!?])\s+", user_msg.strip()) if s and not s.endswith("?")]
            if not facts:
                self.skipped += 1
                return [{"turn": turn, "stored": "skipped (question only)", "fallback": False,
                         "summary_tokens": self._count(old), "summary": old,
                         "search": old_search}]
            user_msg = " ".join(facts)

        max_words = max(40, int(self.max_tokens * 0.6))
        current = (old or "(empty)") + (f"\nSEARCH: {old_search}" if old_search else "")
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM.format(max_words=max_words)},
            {"role": "user", "content": SUMMARY_USER.format(summary=current, msg=user_msg.strip())},
        ]
        lines, used_fallback = [], False
        try:
            raw, tin, tout = self._generate(messages)
            self.write_tokens_in += tin
            self.write_tokens_out += tout
            self.write_calls += 1
            m = re.search(r"^\s*SEARCH:\s*(.+)$", raw, flags=re.M | re.I)
            if m:
                self.search[session_id] = m.group(1).strip()[:150]
                raw = raw[:m.start()] + raw[m.end():]
            lines = self._guard(self._clean(raw), self.user_text[session_id])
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
                 "summary_tokens": self._count(self.summary[session_id]),
                 "summary": self.summary[session_id], "search": self.search.get(session_id, "")}]