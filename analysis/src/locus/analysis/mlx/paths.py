"""Where the local server's lock, socket and logs are.

A server belongs to the deployment whose code it runs (deployment), and keeps its socket and logs in that deployment's data/mlx/ (server_dir). The lock (LOCK), which says which process is the server (lifecycle.py), is the one file outside it: two resident models is a state a machine does not recover from, so every deployment in the user account finds the same lock, and the account runs one server at a time. It is in the account's home folder, found from the account and not from the environment, so no process the user runs, whatever its HOME or XDG_CACHE_HOME, finds another lock and starts a second server beside the first.

Nothing may delete the lock or the socket while a server runs. Without the lock's file, a second server could start beside it; without the socket's, every process that needs the server waits until it is stopped. The server reads whatever files its requests name, its logs hold what they ask, and uvicorn lets any user open the socket, so what keeps every other user out is server_dir, which only its owner can open (lifecycle._start).
"""

import os
import pwd
from contextlib import suppress
from pathlib import Path

from locus.evidence import root
from locus.evidence.deployment import DATA_DIR
from locus.evidence.refusal import Refused

LOCK = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache" / "locus" / "mlx-server.lock"


def deployment() -> Path:
    """The deployment root of the deployment whose code this is (root.py's rule, applied to Locus's own source). Refused, in the words every verb uses, when there is none: code run from a git worktree, or from no clone, has no deployment for a server to belong to."""
    found = root.find_root(root.SOURCE)
    if found is None:
        raise Refused(root.refusal(root.SOURCE))
    return found


def server_dir() -> Path:
    return deployment() / DATA_DIR / "mlx"


def socket_path() -> Path:
    return server_dir() / "socket"


def serve_log() -> Path:
    return server_dir() / "serve.log"


def memory_log() -> Path:
    return server_dir() / "memory.jsonl"


def rendered_prompt() -> Path:
    """The last request's rendered prompt (serve.py's install_prompt_recording)."""
    return server_dir() / "rendered_prompt.txt"


# A log rolls at this size, one generation back, and only the server rolls either: the memory log
# as it is written, a line a second through every request, and the serve log as a server starts and
# as each request ends, since a server can stay up for days.
LOG_MAX_BYTES = 64 * 1024**2


def roll_if_full(log: Path) -> None:
    # A log can be deleted at any moment.
    with suppress(FileNotFoundError):
        if log.stat().st_size >= LOG_MAX_BYTES:
            log.replace(log.with_name(log.name + ".1"))
