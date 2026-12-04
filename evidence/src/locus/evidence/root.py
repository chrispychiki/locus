"""Where a deployment is: its deployment root, the folder of the git clone the running Locus comes from.

The climb from a starting point stops at the first folder holding a `.git`: the git working tree the start is in. A `.git` file marks a git worktree, which shares the clone's history and none of what the deployment accretes, so it is refused, and the climb never passes it into a deployment around it. A `.git` directory marks a clone, which is the deployment root only if this Locus's own source is in it (SOURCE); any other repository, an operator's site or another deployment's clone, is refused.

It imports only the standard library, so install.sh runs it before any environment exists, refused by the same rule and in the same words as every verb.
"""

import sys
from pathlib import Path

# The folder this Locus's own source is in. A test that stands up a deployment of its own points
# this at it (evidence/tests/_support.py's own_deployment); nothing else sets it.
SOURCE = Path(__file__).resolve().parent


def working_tree(start: Path) -> Path | None:
    """The git working tree `start` is in: `start` itself or the nearest folder above it holding a `.git`; None when there is none."""
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            return directory
    return None


def find_root(start: Path) -> Path | None:
    """The deployment root `start` is in: its working tree, when that tree's `.git` is a directory and it is the working tree this Locus's source is in; None otherwise (refusal says why)."""
    tree = working_tree(start)
    if (
        tree is not None
        and (tree / ".git").is_dir()
        and working_tree(SOURCE) == tree.resolve()
    ):
        return tree
    return None


def refusal(start: Path) -> str:
    """Why `start` is in no deployment root."""
    tree = working_tree(start)
    if tree is None:
        return (
            f"not inside a Locus deployment: no .git in {start} or any folder above it — "
            f"a deployment is the git clone of Locus this `locus` runs from; the setup skill "
            f"has the steps"
        )
    if (tree / ".git").is_dir():
        return (
            f"not inside a Locus deployment: {tree} is a git repository, but not the clone of "
            f"Locus this `locus` runs from — if it is a Locus clone, run its own: "
            f"{tree}/.venv/bin/locus, or `uv run locus` there"
        )
    return (
        "You're in a git worktree, not the deployment root, where the deployment's "
        "recordings, analyses and spend ledger are kept."
    )


if __name__ == "__main__":
    start = Path(sys.argv[1]).absolute()
    found = find_root(start)
    if found is None:
        print(refusal(start), file=sys.stderr)
        raise SystemExit(1)
    print(found)
