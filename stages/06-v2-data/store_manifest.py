"""meta/manifest.json, the last file written into a store of sources.MANIFEST_LAST: the size of every other file of it. A store without one, or
in which a listed file is missing or has another size, is not whole (a packing or a copy that stopped partway), and the loader refuses it.
The same rule as the grounding pool's manifest.json (imagetext_loader.pool_files). Standard library only."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

NAME = "meta/manifest.json"
TARS = True                      # False: the picture files are not looked at (shortcut_probe.py reads the tables only)
_open: set[Path] = set()


def files(store) -> dict[str, int]:
    """{name: size} of every file of the store but the manifest and what an unfinished job left."""
    store = Path(store)
    out = {p.relative_to(store).as_posix(): p.stat().st_size for p in sorted(store.rglob("*")) if p.is_file()}
    return {f: n for f, n in out.items() if f != NAME and ".tmp" not in f and not f.endswith(".part")}


def drop(store):
    """Before anything of the store changes: from here on it is not whole."""
    (Path(store) / NAME).unlink(missing_ok=True)


def write(store, **more) -> dict:
    """The last step of a packing job. more: other facts to keep beside the list."""
    p = Path(store) / NAME
    out = dict(more, files=files(store))
    tmp = p.with_name(f"{p.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, p)
    return out


@contextlib.contextmanager
def unfinished(store):
    """Within it, this process may read a store that has no manifest yet: the packing job's own look at what it made."""
    p = Path(store).resolve()
    _open.add(p)
    try:
        yield
    finally:
        _open.discard(p)


def check(store) -> dict:
    """The manifest of a whole store, or RuntimeError."""
    store = Path(store)
    if store.resolve() in _open:
        return {}
    if not (store / NAME).exists():
        raise RuntimeError(f"{store} has no {NAME}, which is written last: its packing or its copy stopped partway. Finish it, or copy it again")
    want = json.loads((store / NAME).read_text())["files"]
    size = lambda f: (store / f).stat().st_size if (store / f).is_file() else None
    if bad := [f for f, n in want.items() if (TARS or not f.endswith(".tar")) and size(f) != n]:
        raise RuntimeError(f"{store}: {len(bad)} of {len(want)} files are missing or have another size than {NAME} says (first: {bad[0]}): a partial or "
                           "mixed copy. Copy it again")
    return json.loads((store / NAME).read_text())
