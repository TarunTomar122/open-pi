# Paraphrases of the Google robot instructions

Fractal (RT-1) and BC-Z together have 682 distinct instructions, written in a few fixed templates. The
v2 loader samples the original 70% of the time and one of these paraphrases 30% of the time.

| Source | Episodes | Distinct instructions | Paraphrases |
|---|---|---|---|
| Fractal | 87,204 | 578 | 5,780 |
| BC-Z | 39,350 | 104 | 1,033 |
| Both | 126,554 | 682 | 6,813 |

679 instructions have 10 paraphrases. "pick up the ceramic bowl" and "pick up the ceramic cup" have 9, and
"wipe the white sponge on the table" has 5.

## Files

- `google_paraphrases.json`: `{"<original>": ["p1", ...]}`. The keys are the stored strings byte for byte,
  slips included ("pick 7up can can from ...", and one with a trailing `'`). Paraphrases are lower case with
  no full stop, like the stores' own text.
- `instructions.json`: the strings and episode counts of each store. They match `meta/plan.json` and
  `meta/episodes.parquet` of both v2 stores exactly.
- `paraphrase.py`: `uv run paraphrase.py gen`, then `judge`, then `build`. Replies are kept in `work/` (not
  in git), so a stopped run resumes. The rules can be re-run without the API, but new text needs it.

## Method

1. Qwen 3.5 397B (`Qwen/Qwen3.5-397B-A17B-FP8`, thinking off) writes 14 candidates per instruction, four
   instructions a call, until each has 10 that pass or the rounds run out.
2. Rules check every candidate. It must name exactly the same objects, each in the same role (what moves,
   where from, where to, which tool), keep the goal, start as a command, write "the" before each object, and
   use only words from a list for that kind of task. That is what keeps new objects, places and steps out.
   Verbs that name a motion the video may not show (drag, nudge, push, drop) are rejected unless the
   instruction is about one, and BC-Z's "push" and "drag" are never swapped.
3. The same model then gives each candidate a verdict on objects, roles, goal and grammar.
4. The 10 that share the fewest words are kept.

## Counts

12,630 distinct candidates: 6,813 kept, 4,840 rejected by the rules, 7 by the second pass, 228 never
judged and 742 valid but not needed. Rejections by rule: 4,113 for a word outside the list (many are fine
English, only stricter than needed), 275 for an ambiguous word order, 154 for a missing "the", 122 for roles,
104 for objects, 41 for a lost goal, 17 not a command, 10 for the wrong motion, 4 for a new place.

The rules do most of the work. The second pass flags little, and it is the same model that wrote the text, so
it is a weak check.

## Check by hand

Two random sets of 30 originals were read by the agent that wrote this script, not by a person. The first found no wrong object or role, but did find sets
without "the". Reading the rarer tasks alongside it found "push" and "drag" swapped, and fridge doors that
"slide". Those became rules and the sets were redone. The second set, read on the final file, had no errors.

Known limits:

- Many paraphrases differ only in the verb ("put", "set", "position"), most of all for "move X near Y".
- A few are stiff ("transfer the apple near the orange", "rest the orange into the bottom drawer").
- "wipe the white sponge on the table" is unclear in the original, so its 5 are close to it.
