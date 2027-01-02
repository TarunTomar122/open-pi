"""Is an episode a copy of one we already have, or worse, of one we test on? A fingerprint of its joint states.

The same recording is on the Hub more than once: uploaded again by someone else, cut shorter, merged into another set, or converted from
LeRobot v2.1 to v3.0. Its pictures are encoded again each time, but the measured joint states stay the same numbers. So an episode's fingerprint
is the set of its distinct states (five arm joints and the gripper, rounded to 0.01), one 64-bit hash each. Two episodes are the same recording when
at least half of the distinct states of the shorter one are in the other, and at least MIN_SHARED of them: two different recordings share next to none,
whatever the task, for all six numbers would have to agree.

An Index holds many episodes, each with a role:
  test    an episode of an owner no run may train on (sources.v4_test_owners), read from the uploader's own tables at their full rate, so that a copy
          cut at another frame, which has other rows on our 5 Hz grid, is found too. A set with one such episode is left out whole
  train   an episode of a packed store: its copies are left out one by one
so100_v4_pack.py makes the index ("fingerprints"), asks it before it packs a set, and keeps its test part in the store, where filter_v2.py asks again.

What it does not find: a copy in other units (degrees turned into percent), mirrored, or with filtered or resampled states."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROUND = 0.01
SHARE, MIN_SHARED = 0.5, 8
FORMAT = "open-pi state fingerprints 1"
SLOTS = (0, 1, 2, 3, 4, 6)             # a stored row's arm joints and gripper (slot 5 is empty)
_MIX = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB], np.uint64)


def hashes(state) -> np.ndarray:
    """The sorted distinct uint64 hashes of an episode's states: [n, 6] as the uploader has them, or [n, 7] as a store does."""
    S = np.asarray(state, np.float64)
    if S.ndim != 2 or S.shape[1] not in (6, 7):
        raise ValueError(f"states {S.shape}: 6 numbers a row, or 7 in a store")
    if S.shape[1] == 7:
        S = S[:, SLOTS]
    x = np.round(np.nan_to_num(S) / ROUND).astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = np.zeros(len(x), np.uint64)
        for j in range(6):                            # multiply, shift and add: every joint and its place count
            h = (h ^ (x[:, j] * _MIX[j])) * np.uint64(0xFF51AFD7ED558CCD)
            h ^= h >> np.uint64(33)
    return np.unique(h)


class Index:
    """Episodes by their hashes. names: "<role>:<store or set>/<episode>"."""

    def __init__(self, names=(), parts=(), owners=()):
        self.names, self.parts = list(names), [np.asarray(p, np.uint64) for p in parts]
        self.owners = sorted(set(owners))             # the test owners of whom it has at least one episode
        self._table = None

    def __len__(self):
        return len(self.names)

    def add(self, name: str, h: np.ndarray):
        self.names.append(name)
        self.parts.append(h)
        self._table = None

    def role(self, k: int) -> str:
        return self.names[k].partition(":")[0]

    def only(self, role: str) -> "Index":
        at = [k for k in range(len(self)) if self.role(k) == role]
        return Index([self.names[k] for k in at], [self.parts[k] for k in at], self.owners)

    def _sorted(self):
        if self._table is None:
            h = np.concatenate(self.parts) if self.parts else np.zeros(0, np.uint64)
            e = np.repeat(np.arange(len(self.parts)), [len(p) for p in self.parts]) if self.parts else np.zeros(0, int)
            order = np.argsort(h, kind="stable")
            self._table = h[order], e[order], np.array([len(p) for p in self.parts], int)
        return self._table

    def copies(self, h: np.ndarray) -> list[tuple[str, float]]:
        """[(name, share of the shorter one's states that both have)] of the episodes that are the same recording as the one with the hashes h,
        the nearest first."""
        H, E, size = self._sorted()
        if not len(H) or not len(h):
            return []
        a, b = np.searchsorted(H, h, "left"), np.searchsorted(H, h, "right")
        n = b - a
        if not n.any():
            return []
        at = np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        seen = np.bincount(E[at], minlength=len(size))
        k = np.flatnonzero(seen >= MIN_SHARED)
        share = seen[k] / np.minimum(size[k], len(h))
        k, share = k[share >= SHARE], share[share >= SHARE]
        order = np.argsort(-share, kind="stable")
        return [(self.names[k[i]], round(float(share[i]), 3)) for i in order]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, format=FORMAT, names=np.array(self.names, str), sizes=np.array([len(p) for p in self.parts], np.int64),
                            owners=np.array(self.owners, str), hashes=np.concatenate(self.parts) if self.parts else np.zeros(0, np.uint64))
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> "Index":
        with np.load(path, allow_pickle=False) as z:
            if str(z["format"]) != FORMAT:
                raise SystemExit(f"{path}: not an index of state fingerprints")
            ends = np.cumsum(z["sizes"])
            H = z["hashes"]
            return cls(z["names"].tolist(), [H[e - n:e] for e, n in zip(ends, z["sizes"])], z["owners"].tolist())


def add_store(index: Index, store: Path, role: str = "train"):
    """Every episode of a packed SO-100 store."""
    for set_name, ep, h in store_hashes(store):
        index.add(f"{role}:{store.name}/{set_name}/{ep}", h)


def store_hashes(store: Path):
    """(set, episode, hashes) of every episode of a packed store, in its order."""
    import pyarrow.parquet as pq
    et = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "set"])
    name = dict(zip(et["episode"].to_pylist(), et["set"].to_pylist()))
    for shard in sorted(set(et["shard"].to_pylist())):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "state"])
        ep = t["episode"].to_numpy()
        S = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        for e in np.unique(ep).tolist():
            if e in name:
                yield name[e], e, hashes(S[ep == e])


def mark(rows: list[dict], store: Path, index_path=None) -> int:
    """For filter_v2.py: an episode of the store that copies a test episode gets the reason "duplicate" and dup_of its name, and with it every other
    episode of its set. index_path: default the store's own meta/test_fingerprints.npz. Returns how many episodes that were."""
    path = Path(index_path) if index_path else store / "meta" / TEST_INDEX
    if not path.exists():
        raise SystemExit(f"{store.name}: no {path}: nobody can say whether it holds copies of the test sets (so100_v4_pack.py fingerprints, then --merge)")
    index = Index.load(path).only("test")
    if not len(index):
        raise SystemExit(f"{path} holds no test episode")
    hit = {}
    for set_name, ep, h in store_hashes(store):
        got = index.copies(h)
        if got:
            hit.setdefault(set_name, got[0][0])
    n = 0
    for x in rows:
        if x["set"] in hit:
            n += 1
            if "duplicate" not in x["reasons"]:
                x["reasons"].append("duplicate")
            x["dup_of"] = hit[x["set"]]
    return n


TEST_INDEX = "test_fingerprints.npz"
