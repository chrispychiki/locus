"""The local server's lifecycle over real processes and its own lock and socket, the lock and each deployment each test's own, with a stand-in for the server that loads no model."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from _analysis_support import relocating
from locus.analysis.mlx.paths import deployment as real_deployment

# What each stand-in server runs, after its relocation: the real lifecycle calls in the order the
# server's boot makes them, then a /health, over the socket as the server serves it. It records
# its pid once the account's one server is its own, and its environment, and listens once nothing
# is at `gate`. It is told everything in its code, since its environment is the server's. Like the
# server it outlives whoever started it, so it ends once the test's own process is gone, and a test
# run that is killed before it stops its stand-ins leaves none running.
STAND_IN = """
import json, os, sys, threading, time
from locus.analysis.mlx import lifecycle, paths


def _orphaned():
    while True:
        try:
            os.kill({test_process}, 0)
        except ProcessLookupError:
            os._exit(0)
        time.sleep(0.5)


threading.Thread(target=_orphaned, daemon=True).start()
paths.LOG_MAX_BYTES = {log_max_bytes}
lifecycle.claim()
if os.path.exists({broken!r}):
    sys.exit("the dial is unset")
with open({environ!r}, "w") as environ:
    json.dump(dict(os.environ), environ)
with open({served!r}, "a") as served:
    served.write(f"{{os.getpid()}}\\n")
time.sleep(0.2)
while os.path.exists({gate!r}):
    time.sleep(0.05)

import uvicorn

async def health(scope, receive, send):
    await send({{"type": "http.response.start", "status": 200, "headers": []}})
    await send({{"type": "http.response.body", "body": b"{{}}"}})

uvicorn.run(health, uds=str(paths.socket_path()), lifespan="off")
"""

# A process that holds the lock at argv[1], as a server does between taking it and writing its
# record, says so, and holds it until it is killed.
HOLDING = """
import fcntl, os, sys, time

lock = os.open(sys.argv[1], os.O_RDWR)
fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
print("held", flush=True)
time.sleep(600)
"""

# A process that uses the server: it says the server's pid, or the refusal, and stays until its
# stdin closes. Each line it is sent has it use the server again.
USER = """
import os, sys
from locus.analysis.mlx import lifecycle
from locus.evidence.refusal import Refused

lifecycle.SERVE = os.environ["STAND_IN"]
while True:
    try:
        lifecycle.up()
        print(lifecycle.holder(), flush=True)
    except Refused as refused:
        print("refused:", str(refused).replace("\\n", " "), flush=True)
    if not sys.stdin.readline():
        break
"""

# A script whose runs, on several threads, need the server at once.
THREADS = """
import os
from concurrent.futures import ThreadPoolExecutor

lifecycle.SERVE = os.environ["STAND_IN"]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(lambda _: lifecycle.up(), range(6)))
print("up")
"""

# A process that has the reminder said once it exits, asking for it as often as a script's runs do.
REMINDED = """
import os
from locus.analysis.mlx import lifecycle

lifecycle.SERVE = os.environ["STAND_IN"]
for _ in range(3):
    lifecycle.remind_at_exit()
if os.environ.get("UP"):
    lifecycle.up()
print("done", flush=True)
"""


def until(what, seconds=15):
    deadline = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.05)


class Machine:
    def __init__(self, root: Path, short: Path):
        self.users: list[subprocess.Popen] = []
        # Where its users run from, which is in no deployment.
        self.cwd = root / "cwd"
        self.cwd.mkdir()
        self.served = root / "served"
        self.broken = root / "broken"
        self.gate = root / "gate"
        self.environ = root / "environ"
        self.lock = short / "mlx-server.lock"
        self.at(short / "deployment")

    def at(self, deployment: Path) -> None:
        """Have the machine's processes be the deployment at `deployment`'s, with the server's files in `dir`."""
        self.deployment = deployment
        self.dir = deployment / "data" / "mlx"
        self.env = {**os.environ, "STAND_IN": self.stand_in()}

    def stand_in(
        self, deployment: Path | None = None, log_max_bytes=64 * 1024**2
    ) -> str:
        return relocating(deployment or self.deployment, self.lock) + STAND_IN.format(
            log_max_bytes=log_max_bytes,
            test_process=os.getpid(),
            broken=str(self.broken),
            environ=str(self.environ),
            served=str(self.served),
            gate=str(self.gate),
        )

    def user(self, deployment: Path | None = None, **env) -> subprocess.Popen:
        user = subprocess.Popen(
            [
                sys.executable,
                "-c",
                relocating(deployment or self.deployment, self.lock) + USER,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**self.env, **env},
            cwd=self.cwd,
        )
        self.users.append(user)
        return user

    def run(self, call: str) -> str:
        code = (
            relocating(self.deployment, self.lock)
            + f"from locus.analysis.mlx import lifecycle\n{call}"
        )
        return subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=self.env,
            cwd=self.cwd,
        ).stdout.strip()

    def reminded(self, **env) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", relocating(self.deployment, self.lock) + REMINDED],
            capture_output=True,
            text=True,
            check=True,
            env={**self.env, **env},
            cwd=self.cwd,
        )

    def holder(self) -> int | None:
        return json.loads(
            self.run("import json; print(json.dumps(lifecycle.holder()))")
        )

    def servers(self) -> list[int]:
        return [int(pid) for pid in self.served.read_text().split()]

    def served_environ(self) -> dict[str, str]:
        return json.loads(self.environ.read_text())


@pytest.fixture
def machine(tmp_path):
    # tmp_path can be too long for a socket.
    with TemporaryDirectory(dir="/tmp") as short:
        machine = Machine(tmp_path, Path(short))
        yield machine
        for user in machine.users:
            user.kill()
            user.wait()
        machine.run("lifecycle.stop()")


def said(user) -> str:
    return user.stdout.readline().strip()


def again(user) -> str:
    """What a user says of using the server again."""
    user.stdin.write("\n")
    user.stdin.flush()
    return said(user)


def test_the_server_outlives_every_process_that_used_it_until_it_is_stopped(machine):
    starter, other = machine.user(), machine.user()
    server = int(said(starter))
    assert int(said(other)) == server == machine.holder()
    for user in (starter, other):
        user.kill()
        user.wait()
    time.sleep(2.5)
    assert machine.holder() == server
    assert int(said(machine.user())) == server
    assert machine.run("lifecycle.stop()") == f"local server pid {server} is dead"
    assert machine.holder() is None


def test_a_processs_threads_start_one_server(machine):
    assert machine.run(THREADS) == "up"
    assert machine.servers() == [machine.holder()]
    assert "already running" not in (machine.dir / "serve.log").read_text()


def test_the_reminder_is_said_once_as_the_process_exits(machine):
    """Asked for as often as there are runs, and with no server up, not said at all."""
    reminder = "the local server is still up; analysis/scripts/stop-server.sh stops it when you're done"
    none, up = machine.reminded(), machine.reminded(UP="1")
    assert (none.stdout, none.stderr) == ("done\n", "")
    assert (up.stdout, up.stderr) == ("done\n", f"{reminder}\n")


def test_processes_starting_at_once_share_one_server(machine):
    users = [machine.user() for _ in range(6)]
    assert len({said(user) for user in users}) == 1
    assert machine.servers() == [machine.holder()]


def test_a_killed_server_is_replaced_at_the_next_use(machine):
    """The next one listens over the socket file it left."""
    user = machine.user()
    first = int(said(user))
    os.kill(first, signal.SIGKILL)
    until(lambda: machine.holder() is None)
    assert (machine.dir / "socket").is_socket()
    second = int(again(user))
    assert second != first and machine.holder() == second


def test_a_starting_server_is_waited_for_until_it_takes_requests(machine):
    machine.gate.touch()
    starter = machine.user()
    until(lambda: machine.holder() is not None)
    server = machine.holder()
    waiting = machine.user()
    assert waiting.stderr.readline().strip() == (
        f"waiting for the local server, pid {server}, to take requests"
    )
    machine.gate.unlink()
    assert int(said(starter)) == int(said(waiting)) == server
    assert machine.servers() == [server]


def test_a_run_from_another_deployment_is_refused_while_the_server_is_up(machine):
    """The account's one server serves only the deployment that started it, and once it is stopped the other deployment starts its own."""
    server = int(said(machine.user()))
    other = machine.deployment.with_name("other")
    answer = said(machine.user(other, STAND_IN=machine.stand_in(other)))
    assert answer.startswith(
        f"refused: the local server up in this user account, pid {server}, is the "
        f"deployment at {machine.deployment}'s, and serves only its runs"
    )
    assert machine.run("lifecycle.stop()") == f"local server pid {server} is dead"
    own = int(said(machine.user(other, STAND_IN=machine.stand_in(other))))
    assert own != server and own == machine.holder()
    assert (other / "data" / "mlx" / "socket").is_socket()


def test_the_last_servers_record_is_not_taken_for_the_holders(machine):
    """Between taking the lock and writing its own record a server leaves the last one's in the file, which names another deployment: a run here waits for the holder instead of being refused."""
    machine.lock.write_text(json.dumps({"pid": 1, "deployment": "/elsewhere"}) + "\n")
    holding = subprocess.Popen(
        [sys.executable, "-c", HOLDING, str(machine.lock)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert said(holding) == "held"
    user = machine.user()
    assert user.stderr.readline().strip() == (
        f"waiting for the local server, pid {holding.pid}, to take requests"
    )
    holding.kill()
    holding.wait()
    assert int(said(user)) == machine.holder()


def test_code_in_no_deployment_is_refused_in_every_verbs_words(tmp_path, monkeypatch):
    """Code run from a git worktree, or from no clone at all, has no deployment for a server to belong to; one run from a clone is that clone's."""
    from locus.evidence import root
    from locus.evidence.refusal import Refused

    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: elsewhere\n")
    for source in (worktree / "src", tmp_path / "nowhere"):
        monkeypatch.setattr(root, "SOURCE", source)
        with pytest.raises(Refused) as refused:
            real_deployment()
        assert str(refused.value) == root.refusal(source)
    clone = tmp_path / "clone"
    (clone / ".git").mkdir(parents=True)
    monkeypatch.setattr(root, "SOURCE", clone / "src")
    assert real_deployment() == clone


def test_a_server_too_busy_to_answer_is_used_without_waiting(machine):
    """A server takes requests as long as it listens, however long it takes to answer one: here, never."""
    server = int(said(machine.user()))
    os.kill(server, signal.SIGSTOP)
    user = machine.user()
    assert int(said(user)) == server
    user.stdin.close()
    user.wait()
    assert user.stderr.read() == ""


def test_the_server_runs_on_none_of_its_starters_settings(machine, tmp_path):
    """Only what any process needs, how its starter reaches the network and Hugging Face's settings reach it, with Hugging Face's home as its starter found it: not mlx-vlm's settings, not the deployment's credentials, and not the cache directory Hugging Face's home was found from."""
    said(
        machine.user(
            KV_BITS="4",
            MLX_VLM_SERVER_API_KEY="key",
            CLOUDFLARE_API_TOKEN="token",
            XDG_CACHE_HOME=str(tmp_path / "cache"),
            HF_TOKEN="hf-token",
            https_proxy="http://proxy:3128",
            SSL_CERT_FILE="/certs.pem",
        )
    )
    environ = machine.served_environ()
    assert environ["HF_TOKEN"] == "hf-token"
    assert environ["https_proxy"] == "http://proxy:3128"
    assert environ["SSL_CERT_FILE"] == "/certs.pem"
    assert environ.get("HF_HOME") == os.environ.get(
        "HF_HOME", str(tmp_path / "cache" / "huggingface")
    )
    assert (
        not {
            "KV_BITS",
            "MLX_VLM_SERVER_API_KEY",
            "CLOUDFLARE_API_TOKEN",
            "XDG_CACHE_HOME",
            "STAND_IN",
        }
        & environ.keys()
    )


def test_only_its_owner_can_open_the_servers_directory(machine):
    """uvicorn lets any user open the socket, so the directory is what keeps them out, even one that was left open."""
    machine.dir.mkdir(parents=True)
    machine.dir.chmod(0o755)
    said(machine.user())
    assert (machine.dir / "socket").is_socket()
    assert machine.dir.stat().st_mode & 0o777 == 0o700


def test_a_socket_path_too_long_for_macos_is_refused(machine):
    """The longest path macOS takes is served, and one byte more is refused before anything is made."""
    within = len("/data/mlx/socket")
    taken = len(os.fsencode(machine.deployment.parent)) + len("/") + within
    longest = machine.deployment.parent / ("x" * (103 - taken))
    machine.at(longest)
    assert len(os.fsencode(machine.dir / "socket")) == 103
    assert int(said(machine.user())) == machine.holder()

    longer = longest.with_name(longest.name + "x")
    answer = said(machine.user(longer, STAND_IN=machine.stand_in(longer)))
    assert answer.startswith("refused:") and "104 bytes" in answer
    assert not longer.exists()


def test_a_stop_returns_though_the_killed_server_is_unreaped(machine):
    """A server its starter has not reaped is still in the process table, where its pid reads as alive."""
    user = machine.user()
    server = int(said(user))
    assert machine.run("lifecycle.stop()") == f"local server pid {server} is dead"
    os.kill(server, 0)
    assert machine.run("lifecycle.stop()") == "no local server is running"


def test_a_server_that_cannot_start_refuses_with_what_it_said(machine):
    machine.broken.touch()
    user = machine.user()
    answer = said(user)
    assert answer.startswith("refused: the local server did not start (exit 1)")
    assert answer.endswith("the dial is unset")


def test_a_failed_start_is_quoted_from_its_own_log_though_it_rolled(machine):
    """The server rolls the full log as it starts and then fails: its starter still says why, from the file it opened, whose earlier lines are kept beside the next."""
    machine.dir.mkdir(parents=True)
    (machine.dir / "serve.log").write_text("earlier\n" * 20)
    machine.broken.touch()
    answer = said(machine.user(STAND_IN=machine.stand_in(log_max_bytes=100)))
    assert answer == (
        "refused: the local server did not start (exit 1): the dial is unset"
    )
    rolled = (machine.dir / "serve.log.1").read_text()
    assert rolled == "earlier\n" * 20 + "the dial is unset\n"
    assert not (machine.dir / "serve.log").exists()


def test_the_server_does_not_need_the_directory_it_was_started_from(machine):
    first = machine.user()
    server = int(said(first))
    first.kill()
    first.wait()
    machine.cwd.rmdir()
    machine.cwd.mkdir()
    cwd = subprocess.run(
        ["lsof", "-a", "-p", str(server), "-d", "cwd", "-Fn"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"n{machine.dir.resolve()}\n" in cwd
    assert int(said(machine.user())) == server


def test_a_server_already_dead_and_reaped_is_stopped(machine):
    """It ends, and its starter reaps it, between stop asking which it is and killing it."""
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    asked = f"pids = iter([{ended.pid}, None]); lifecycle.holder = lambda: next(pids)"
    assert machine.run(f"{asked}; lifecycle.stop()") == (
        f"local server pid {ended.pid} is dead"
    )
