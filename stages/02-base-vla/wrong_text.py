"""The text of a wrong-instruction negative (V2.md, section 5b), for every source alike: v2.BridgeV2Source and v2_frames.V2Frames.
V and Q must tell such a negative by the picture that does not fit it. Any other sign gives it away: until 26 December the
text was drawn evenly from the list of different tasks, always in its first wording and in lower case, and a rare or lower-case text
meant "negative" (from the words alone, an AUROC of 0.70 on Bridge and 0.87 on Fractal). Only numpy and the standard library: the v2 loader needs no torch."""
from __future__ import annotations

import numpy as np

STREAM, TRIES = 4242, 64


def key(text) -> str:
    """An instruction as a task key: lower case, single spaces, no full stop (v2.task_text, v2_frames._task)."""
    return " ".join(str(text or "").split()).lower().rstrip(".").strip()


def other_text(episode, unrated, shown, own, draw: int):
    """Another task's text, by the draw number, or None. It is the text of the episode of a randomly drawn row (episode(g), g a
    generator), so it comes as often as in the true draws, long episodes more often than short ones, and it is shown as a
    true draw of that episode shows it (shown(ep, draw): the phrasing and the paraphrase). unrated: episodes that give no value data, so no true draw
    of the value expert shows them. own: the keys of the sample's own texts."""
    g = np.random.default_rng((int(draw), STREAM))
    for _ in range(TRIES):
        ep = episode(g)
        if ep in unrated:
            continue
        text = shown(ep, int(draw))
        if key(text) and key(text) not in own:
            return text
    return None
