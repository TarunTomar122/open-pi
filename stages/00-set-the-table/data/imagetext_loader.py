"""The stage-2 image-text loader: records of derived/imagetext/index.parquet with their images.

Like loader.py, there is no PyTorch in here: ImageTextRecords has __len__ and __getitem__, so it
plugs into torch.utils.data.DataLoader. It needs numpy, pyarrow and Pillow.

One sample:
  image    uint8, 256 x 256 x 3 (every source was resized to this size by P12; Bridge frames come
           straight from the frame store)
  turns    list of (question, answer) pairs about the image; the text loss falls on the answers
  source, group, task, id, split   as in imagetext.py

The stage-2b mix samples the five groups with fixed shares (decisions.md, section 4).
group_weights() gives one weight per record so that a weighted sampler (for example
torch.utils.data.WeightedRandomSampler) draws each group with its share and every record within
a group equally often.
"""
from __future__ import annotations

import io
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from common import Paths

STAGE_2B_MIX = dict(A=0.40, B=0.20, C=0.10, D=0.15, E=0.15)   # decisions.md, section 4


class TarReader:
    """Reads byte ranges out of tar files by path: one seek and one read. Handles are opened
    lazily and per process, so the object is safe in DataLoader workers."""

    def __init__(self, root):
        self.root = root
        self._fds, self._pid = {}, None

    def read(self, rel_path: str, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        fd = self._fds.get(rel_path)
        if fd is None:
            fd = self._fds[rel_path] = os.open(self.root / rel_path, os.O_RDONLY)
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise IOError(f"short read in {rel_path} at {offset}: {len(data)} of {size} bytes")
        return data


class ImageTextRecords:
    """split: "train" or "heldout". sources / groups / tasks: keep only these (None = all).

    If p12_verify.py has written records/bridge_verified.parquet, its rows replace the Bridge rows
    of the index (the second detector dropped the box records it could not confirm). The Bridge
    rows of the index differ from bridge.parquet in nothing else, so p12_check.py need not rerun.
    verified_bridge=False reads the index as it is."""

    def __init__(self, split: str = "train", root=None, sources=None, groups=None, tasks=None, index=None,
                 verified_bridge: bool = True):
        self.paths = paths = Paths(root)
        t = pq.read_table(index or paths.imagetext / "index.parquet")
        verified = paths.imagetext / "records" / "bridge_verified.parquet"
        self.bridge_verified = bool(index is None and verified_bridge and verified.exists())
        if self.bridge_verified:
            v = pq.read_table(verified).select(t.schema.names).cast(t.schema)
            t = pa.concat_tables([t.filter(pc.not_equal(t["source"], "bridge")), v])
        mask = pc.equal(t["split"], split)
        for col, keep in (("source", sources), ("group", groups), ("task", tasks)):
            if keep is not None:
                mask = pc.and_(mask, pc.is_in(t[col], value_set=pa.array(list(keep))))
        t = t.filter(mask)
        self.ids = t["id"]
        self.turns = t["turns"].combine_chunks()
        enc = pc.dictionary_encode(t["image_tar"].combine_chunks())
        self.tar_names = enc.dictionary.to_pylist()
        self.tar_code = enc.indices.to_numpy().astype(np.int32)
        self.offset = t["image_offset"].to_numpy()
        self.size = t["image_size"].to_numpy()
        self.source = t["source"].to_numpy(zero_copy_only=False)
        self.group = t["group"].to_numpy(zero_copy_only=False)
        self.task = t["task"].to_numpy(zero_copy_only=False)
        self.split = split
        self.reader = TarReader(paths.root)

    def __len__(self):
        return len(self.offset)

    def image(self, i: int) -> np.ndarray:
        data = self.reader.read(self.tar_names[self.tar_code[i]], int(self.offset[i]), int(self.size[i]))
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.size != (256, 256):
            raise ValueError(f"record {self.ids[i]} has an image of {im.size}, not 256 x 256")
        return np.asarray(im)

    def __getitem__(self, i: int) -> dict:
        return dict(
            image=self.image(i),
            turns=[(d["q"], d["a"]) for d in self.turns[i].as_py()],
            source=self.source[i], group=self.group[i], task=self.task[i], id=self.ids[i].as_py(), split=self.split,
        )

    def group_weights(self, mix: dict = STAGE_2B_MIX) -> np.ndarray:
        """One sampling weight per record: group g gets share mix[g], spread evenly over its records.
        Groups missing from mix get weight 0; the weights sum to 1."""
        w = np.zeros(len(self), np.float64)
        present = {g: (self.group == g) for g in mix}
        total = sum(mix[g] for g, m in present.items() if m.any())
        for g, m in present.items():
            if m.any():
                w[m] = mix[g] / total / m.sum()
        return w
