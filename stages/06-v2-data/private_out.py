"""Where pictures of people may be written on this machine: never inside a git repository. The project's is public, and one
`git add` would stage them. Standard library only: the machine that starts a Modal job has little else."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent


def outside_repo(folder, option: str = "--out") -> Path:
    """The folder with its links followed, or SystemExit when it is inside a git repository or worktree, or this code's own
    tree. A folder that git ignores is refused too: an ignore rule can change, and `git add -f` does not read it."""
    p = Path(folder).expanduser().resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists() or d == HERE.parents[1]:
            raise SystemExit(f"{option} {folder} is inside the repository {d}, and people's faces are in these pictures: name a folder outside it")
    return p
