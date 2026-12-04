"""The local server's lifecycle: the first process that needs the server starts it, and it stays up, the last model it served in memory, until stop-server.sh stops it (stop).

The account's server is whichever process holds a lock on one file (paths.LOCK). The kernel frees the lock when its process dies, however it dies, so it is never left stale, and names the holder (POSIX, F_GETLK) to anyone who asks without taking it. A socket can't stand in for it, since a server can close its socket while still holding its model, and neither can a pid file, which can name a dead process or one that reused its pid. The server takes the lock before anything else, so of two starting at once one goes no further, then writes its pid and deployment root into the file (claim). Only the holder touches the socket, replacing the one the last server left. A run from another deployment that finds the lock held is refused and told how to stop that server.

A free lock does not mean the dead server's memory is back: macOS frees the two at its own pace and reports nothing that says when the memory is. The dead server asks for no more once its lock is free, and all that comes between it and the next model's load is the next server's boot, which starts by taking the lock (serve.py's _boot); nothing bounds how long macOS may take.
"""

import atexit
import fcntl
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import suppress

from locus.evidence.refusal import Refused
from locus.evidence.speak import say

from . import paths

# What a server that finds another running exits with.
ALREADY_RUNNING = 75

# What the server's process runs. An import and not -m, under which the module would load a second
# time, with a lock and state of its own, as __main__.
SERVE = "from locus.analysis.mlx.serve import main; main()"

# macOS keeps 104 bytes for a socket's path, the NUL that ends it included.
SOCKET_PATH_MAX = 103

KEPT_ENV = ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME")

# How a process reaches the network: its proxies, and the certificates it trusts, which a proxy
# that inspects TLS or a private Hub mirror needs.
NETWORK_ENV = tuple(
    name
    for proxy in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY")
    for name in (proxy, proxy.lower())
) + ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")


def server_environ() -> dict[str, str]:
    """The environment a server this process starts runs under for the rest of its life: what any process needs (KEPT_ENV), and how this process reaches the Hugging Face Hub (NETWORK_ENV and Hugging Face's own settings), with Hugging Face's home as this process resolves it, so the server's models are where this process's are. mlx-vlm's settings and the deployment's credentials don't reach it.

    What a request is served on is the deployment's code, packages and Hugging Face cache (serve.runtime) and the settings the request carries, whichever process started the server. The starter's network settings decide only whether the server's own fetches succeed (a model's files, Gemma 4's canonical template); a change to them reaches the server when it restarts."""
    from huggingface_hub import constants

    from .count import steady_environ

    kept = {
        name: value
        for name, value in steady_environ().items()
        if name in KEPT_ENV or name in NETWORK_ENV or name.startswith("HF_")
    }
    return {**kept, "HF_HOME": constants.HF_HOME}


# macOS's struct flock: start, length, pid, type, whence.
_FLOCK = "qqihh"


def _open_lock() -> int:
    paths.LOCK.parent.mkdir(parents=True, exist_ok=True)
    return os.open(paths.LOCK, os.O_RDWR | os.O_CREAT, 0o644)


def _held() -> tuple[int, str | None] | None:
    """The pid of the account's local server and the deployment root it serves, or None when there is no server. The root is None until the server has written its own record whole (claim): a record with another pid is the last server's, and one with no newline is still being written. Never called by the server itself: a process loses a POSIX lock when it closes any descriptor of the file."""
    fd = _open_lock()
    try:
        asked = struct.pack(_FLOCK, 0, 0, 0, fcntl.F_WRLCK, os.SEEK_SET)
        _, _, pid, kind, _ = struct.unpack(
            _FLOCK, fcntl.fcntl(fd, fcntl.F_GETLK, asked)
        )
        written = os.pread(fd, 1 << 16, 0).decode(errors="replace")
    finally:
        os.close(fd)
    if kind == fcntl.F_UNLCK:
        return None
    line, whole, _ = written.partition("\n")
    record = json.loads(line) if whole else {}
    return pid, record.get("deployment") if record.get("pid") == pid else None


def holder() -> int | None:
    """The pid of the account's local server, or None when there is none."""
    held = _held()
    return None if held is None else held[0]


def claim() -> None:
    """Make this process the account's local server for the rest of its life, or exit with ALREADY_RUNNING when another is."""
    lock = _open_lock()
    try:
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(
            "another local server is already running in this user account", flush=True
        )
        raise SystemExit(ALREADY_RUNNING) from None
    # The last server's record goes before this one's is written, so a reader finds this one's
    # whole or not at all (_held).
    os.ftruncate(lock, 0)
    record = {"pid": os.getpid(), "deployment": str(paths.deployment())}
    os.pwrite(lock, f"{json.dumps(record)}\n".encode(), 0)
    # Only the deployment's server rolls its log, so no two processes roll it at once. What this
    # one says goes on in the file its starter opened, and reads, until it serves
    # (serve.roll_own_log).
    paths.roll_if_full(paths.serve_log())


# One thread at a time, so a script's runs that start together start one server, not one each.
_starting = threading.Lock()


def up() -> None:
    """Have this deployment's local server up: started when there is none, and again when the last one is gone. Refused when this code is in no deployment (paths.deployment), when its socket's path is too long for macOS, when another deployment's server is up (serving_elsewhere), and when it cannot start."""
    socket_path = paths.socket_path()
    length = len(os.fsencode(socket_path))
    if length > SOCKET_PATH_MAX:
        raise Refused(
            f"the local server would listen on {socket_path}, a path of {length} bytes, "
            f"and macOS takes a socket's path up to {SOCKET_PATH_MAX}: the deployment "
            f"root has to be at a shorter path to run a local model"
        )
    with _starting:
        _up()


def _up() -> None:
    """Return once this deployment's server takes connections. One is started only when the account has none: while this deployment's is starting, or stopping, this waits."""
    waiting_for = None
    while not _listening():
        held = _held()
        if held is None:
            _start()
            continue
        if (refusal := _refused_by(*held)) is not None:
            raise Refused(refusal)
        running, _ = held
        if running != waiting_for:
            waiting_for = running
            say(f"waiting for the local server, pid {running}, to take requests")
        time.sleep(0.2)


def elsewhere() -> str | None:
    """Why a run here is refused while the account's server is another deployment's, or None when it is not."""
    held = _held()
    return None if held is None else _refused_by(*held)


def _refused_by(running: int, deployment: str | None) -> str | None:
    if deployment is None or deployment == str(paths.deployment()):
        return None
    return (
        f"the local server up in this user account, pid {running}, is the deployment at "
        f"{deployment}'s, and serves only its runs; an account runs one at a time, since "
        f"two resident models is a state the machine does not recover from. "
        f"analysis/scripts/stop-server.sh stops it, with whatever it is serving, and the "
        f"next run here starts this deployment's own"
    )


def _listening() -> bool:
    """Whether a server takes connections on the socket. Asked of the socket and not of /health, whose answer can be slow from a server that is up and busy."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        try:
            connection.connect(str(paths.socket_path()))
        except OSError:
            return False
    return True


def _start() -> None:
    """Start the server, detached, saying everything into its log, and return once a server answers or this one finds another already running. Refused, with what it said, when it ends any other way."""
    server_dir = paths.server_dir()
    server_dir.mkdir(parents=True, exist_ok=True)
    # Its owner's alone, before a server listens in it (paths.py), however it was left.
    server_dir.chmod(0o700)
    # What it says is read from the file opened here, not by its name, which the deployment's
    # server can give to a new file at any time (claim).
    with open(paths.serve_log(), "ab+") as log:
        said_from = log.tell()
        server = subprocess.Popen(
            [sys.executable, "-P", "-c", SERVE],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            cwd=server_dir,
            env=server_environ(),
            start_new_session=True,
        )
        while server.poll() is None:
            if _listening():
                return
            time.sleep(0.2)
        if server.returncode == ALREADY_RUNNING:
            return
        log.seek(said_from)
        said = log.read()[-4000:].decode(errors="replace").strip()
    raise Refused(f"the local server did not start (exit {server.returncode}):\n{said}")


def still_up() -> str | None:
    """The reminder that the server outlives whoever used it, or None when there is no server."""
    if holder() is None:
        return None
    return (
        "the local server is still up; analysis/scripts/stop-server.sh stops it when "
        "you're done"
    )


_reminds = False


def remind_at_exit() -> None:
    """Have this process say the reminder (still_up) once, as it exits."""
    global _reminds
    _reminds = True


@atexit.register
def _remind() -> None:
    if _reminds and (reminder := still_up()):
        say(reminder)


def stop() -> None:
    """Kill the account's local server, whichever deployment's it is, with whatever it is serving, and return once it is dead; what stop-server.sh runs. Its death is read from its lock: a killed server whose starter is still running stays a zombie, which its pid reads as alive."""
    server = holder()
    if server is None:
        print("no local server is running")
        return
    # It can have ended, and been reaped, since it was asked for. Another process could even have
    # its pid by now, but only once every other pid has been used in between.
    with suppress(ProcessLookupError):
        os.kill(server, signal.SIGKILL)
    while holder() == server:
        time.sleep(0.1)
    print(f"local server pid {server} is dead")
