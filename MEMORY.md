# MEMORY.md — Group G31, memory type M1 (summary memory)

Code: `agent/memory/m1_summary.py`. M1 is switched off by running with `--memory M0`; nothing else changes.

## 1. What our memory stores
Per conversation, three things:
- **Summary**: a short bullet list of the facts the *user* stated, rewritten after every turn by the base model (adapter switched off, so M1+A0 and M1+A1 get the same summary quality).
- **Search line**: 1 to 4 words naming the offence or legal wrong the facts describe (for example `theft`). It is used only as `retrieval_hint` and is never shown to the model.
- **Cited list**: up to 8 document ids the assistant cited, taken from `Answer.citations` (not from the model's prose).

The summary is capped at 200 tokens (environment variable `QA_M1_MAX_TOKENS` changes it for the Step 5 experiment). The harness budget of 768 tokens is never reached.

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | Facts the user stated: parties, relationships, dates, amounts, places, the kind of dispute, any section, Act or case the user named, what the user already did, format requests. Plus the search line and the ids the assistant cited. |
| When is it written? | After every turn. Messages that are only a question (and name no section) skip the rewrite, so the model cannot invent facts while answering. In a mixed message only the non-question sentences are summarised. |
| What is never written? | The assistant's answers, retrieved documents, tool outputs, legal conclusions or inferences, the user's questions, section numbers the user never gave (a code guard drops those lines), bracketed meta notes. |
| How is a new item checked before it is kept? | No scoring. Code guards drop lines such as "The user asks..." and lines naming a section number the user never wrote. If the model returns empty text or JSON, the raw user message is appended instead (`fallbacks` counter). If the summary is over the cap, the newest lines are dropped. |
| What happens when the user corrects an earlier fact? | The prompt tells the model to replace the old fact and gives a worked example. The search line is rewritten from the corrected facts. Verified in Example 2. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back? | The summary bullets plus one line "Sections the assistant already cited: ...". The cited ids are returned as `doc_ids`. |
| How is it ordered? | In the order written (oldest fact first). |
| What is dropped first when it does not fit? | The last (newest) bullets. This is a weakness: a late fact is lost before an early one. It did not trigger in the 200-token runs we looked at. |
| What do we add to `retrieval_hint`, and why? | Only the search line. BM25 matches words, and everyday words ("took my phone") do not match statute wording ("Whoever commits theft"): queries with the offence name found PPC-378 and PPC-379, queries with the user's words returned judgments. Limit: the hint never contains a section number, which hurts amendment questions (Example 3). |

## 4. State versus memory
Retrieved documents, raw answers, token counts and the token cost of the summary calls stay in graph state and traces. The harness counts only the answer call in `tokens_in` and `tokens_out`, so the extra summary call per turn is not in those totals; it is visible in latency (`memory_write` span) and in `SummaryMemory.write_tokens_in/out`.

## 5. Three example conversations
Examples 1 and 2 are interactive runs with M1+A1, seed 13 (not part of `results/`). Example 3 is from the dev traces.

### Example 1: memory carries a fact across turns
| Turn | User | Summary after the turn | Search line |
| --- | --- | --- | --- |
| 1 | Someone took my mobile phone from my shop on 3 March 2025. | - On 3 March 2025, someone took the user's mobile phone from their shop. | theft |
| 2 | I know who did it. It was my neighbour. | - On 3 March 2025, the user's neighbour took their mobile phone from their shop. | theft |
| 3 | We tried to settle it ourselves but it did not work. | previous bullet plus: - The user and the neighbour tried to settle the issue themselves but it did not work. | theft |
| 4 | I still have the shop's CCTV footage. | adds: - The user still has the shop's CCTV footage. | theft |
| 5 | Based on what I told you at the start, which section of the Pakistan Penal Code, 1860 sets the punishment for this? | question only: rewrite skipped | theft |

At turn 5 memory held all four facts and the hint `theft` made retrieval return PPC-379 first (`PPC-379, PPC-439, PPC-108, PPC-111, PPC-401`). The final answer was nevertheless Section 361 (error E5): memory worked, generation failed.
[FILL optional: replace this with a dev turn where the final answer was also right. Find one with the helper command given with these documents.]

### Example 2: the user corrects an earlier fact
| Turn | User | Summary after the turn | Search line |
| --- | --- | --- | --- |
| 1 | My friend Bilal stole Rs. 350,000 from my house on 10 September 2026. | - Bilal stole Rs. 350,000 from the user's house on 10 September 2026. | theft |
| 2 | Sorry, I need to correct that. He did not take it from my house. I handed him the Rs. 350,000 myself so he could buy a used car for me, and he spent it on himself. | - On 10 September 2026 the user handed Bilal Rs. 350,000 to buy a used car for the user. - Bilal spent the money on himself. | criminal breach of trust |
| 3 | We have known each other since university. | adds: - The user and Bilal have known each other since university. | criminal breach of trust |
| 4 | Going by the corrected facts, which section of the Pakistan Penal Code, 1860 sets the punishment, and what is the maximum prison term? | question only: rewrite skipped | criminal breach of trust |

"stole" and "from my house" are gone after turn 2, and the hint switched from theft to breach of trust. At turn 4 retrieval returned `PPC-406, PPC-407, PPC-405, PPC-408, PPC-409`, and the answer was "Section 406 ... seven years", citing PPC-406, which is correct.

### Example 3: a case where memory still fails
Dev session `DEV-T4-0079`, turn 5, M1+A1, seed 42. The user earlier said they were preparing a case note on Section 160 of the Pakistan Penal Code, 1860, and now asks "Has this section been amended? ... in which year?".
- Memory held "Section 160 of the Pakistan Penal Code, 1860" and the cited list held `PPC-160`.
- The search line was `criminal breach of trust`, so retrieval returned `PPC-405, PPC-406, PPC-405, PPC-407, PPC-410`. The text of PPC-160 never reached the prompt.
- The model invented an amendment note ("Pakistan Penal Code (Amdt.) Act, 1980"). The gold note is "Subs. by Ord. No. 86 of 2002".
- `cite_check` did not flag it, because PPC-160 counted as seen through the memory ids.

Cause: the hint is an offence name and never carries the section number the user named. The same pattern appears in several T4 rows of `ERRORS.csv`. We did not change the code after the runs, so results stay reproducible. A fix for future work is to add any section number the user named to the hint.

Known smaller issues: the question-only filter splits sentences at abbreviations such as "v." and "Cr.Appeal", so a few single-turn judgment questions still triggered a summary rewrite that invented content (for example a Supreme Court of India case). It did not change any score, because the summary is written after the answer. The cited list can keep a wrong assistant citation and reuse it later (`DEV-T3-0048`).
