"""Where the deployment is: its deployment root, the folder of the git clone the running Locus comes from. The climb from cwd stops at the first folder holding a `.git`: a worktree, whose `.git` is a file, is refused, nested inside a deployment root or anywhere else; a clone's folder is the root only when this Locus's source is in it, so any other repository is refused. install.sh is refused by the same module, and uninstall.sh removes only a link into its own folder. A command's scratch and a deployment's caches live under its data/cache/. Real git, real worktrees."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from _support import own_deployment
from locus.evidence.deployment import cache_file, deployment_root, scratch
from locus.evidence.refusal import Refused

REPO = Path(__file__).resolve().parents[3]
ROOT_MODULE = Path("evidence") / "src" / "locus" / "evidence" / "root.py"
WORKTREE_REFUSAL = (
    "You're in a git worktree, not the deployment root, where the deployment's "
    "recordings, analyses and spend ledger are kept."
)


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def deployed(tmp_path):
    """A deployment root: a git clone's folder holding the deployment's tracked files, committed, with one worktree nested inside it and one beside it."""
    folder = tmp_path / "deployed"
    (folder / "store").mkdir(parents=True)
    (folder / "store" / "wrangler.toml").write_text('name = "w"\n')
    (folder / ".gitignore").write_text(".env*\n/.claude/\n")
    for script in ("install.sh", "uninstall.sh", ROOT_MODULE):
        (folder / script).parent.mkdir(parents=True, exist_ok=True)
        (folder / script).write_bytes((REPO / script).read_bytes())
        (folder / script).chmod(0o755)
    _git("init", "-q", "-b", "main", cwd=folder)
    _git("add", ".", cwd=folder)
    _git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "-m",
        "c",
        cwd=folder,
    )
    nested = folder / ".claude" / "worktrees" / "nested"
    _git("worktree", "add", "-q", "--detach", str(nested), cwd=folder)
    _git("worktree", "add", "-q", "--detach", str(tmp_path / "beside"), cwd=folder)
    return folder.resolve()


def test_the_root_is_found_from_anywhere_under_it(deployed, monkeypatch):
    own_deployment(deployed, monkeypatch)
    (deployed / "store" / "deep").mkdir()
    monkeypatch.chdir(deployed / "store" / "deep")
    assert deployment_root() == deployed


def test_a_worktree_nested_in_the_root_is_refused(deployed, monkeypatch):
    nested = deployed / ".claude" / "worktrees" / "nested"
    monkeypatch.chdir(nested / "store")
    with pytest.raises(Refused, match=re.escape(WORKTREE_REFUSAL)):
        deployment_root()


def test_a_worktree_elsewhere_is_refused(deployed, monkeypatch):
    beside = deployed.parent / "beside"
    monkeypatch.chdir(beside)
    with pytest.raises(Refused, match=re.escape(WORKTREE_REFUSAL)):
        deployment_root()


def test_another_repository_is_refused(deployed, tmp_path, monkeypatch):
    own_deployment(deployed, monkeypatch)
    site = tmp_path / "site"
    _git("init", "-q", str(site), cwd=tmp_path)
    monkeypatch.chdir(site)
    with pytest.raises(Refused, match="not inside a Locus deployment") as refused:
        deployment_root()
    assert "not the clone of Locus this `locus` runs from" in str(refused.value)
    assert f"run its own: {site}/.venv/bin/locus, or `uv run locus` there" in str(
        refused.value
    )


def test_a_folder_in_no_working_tree_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Refused, match="not inside a Locus deployment"):
        deployment_root()


def test_the_module_answers_as_a_script_with_nothing_but_python(deployed, tmp_path):
    def run(start):
        return subprocess.run(
            [sys.executable, "-I", str(deployed / ROOT_MODULE), str(start)],
            capture_output=True,
            text=True,
            check=False,
        )

    found = run(deployed / "store")
    assert (found.returncode, found.stdout.strip()) == (0, str(deployed))
    nested = run(deployed / ".claude" / "worktrees" / "nested")
    assert nested.returncode == 1
    assert nested.stdout == ""
    assert nested.stderr.strip() == WORKTREE_REFUSAL
    second = tmp_path / "second"
    _git("init", "-q", str(second), cwd=tmp_path)
    other = run(second)
    assert other.returncode == 1
    assert "not inside a Locus deployment" in other.stderr, "another deployment's clone"
    nested_code = subprocess.run(
        [
            sys.executable,
            "-I",
            str(deployed / ".claude" / "worktrees" / "nested" / ROOT_MODULE),
            str(deployed),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert nested_code.returncode == 1
    assert "not inside a Locus deployment" in nested_code.stderr, (
        "a nested worktree's code, run in the clone around it"
    )


def test_a_cache_file_is_one_path_from_cwd_or_a_named_root(deployed, monkeypatch):
    own_deployment(deployed, monkeypatch)
    monkeypatch.chdir(deployed / "store")
    found = cache_file("ids.json")
    assert found == deployed / "data" / "cache" / "ids.json"
    monkeypatch.chdir(deployed.parent)
    assert cache_file("ids.json", deployed) == found
    assert found.parent.is_dir()


def test_a_scratch_folder_lasts_as_long_as_its_block(deployed, monkeypatch):
    own_deployment(deployed, monkeypatch)
    monkeypatch.chdir(deployed)
    family = deployed / "data" / "cache" / "work"
    with scratch("work") as one, scratch("work") as two:
        assert one != two and one.parent == two.parent == family
        (one / "file").write_text("x")
    assert list(family.iterdir()) == []


def test_a_killed_processs_scratch_is_cleared_and_a_running_ones_kept(
    deployed, monkeypatch
):
    own_deployment(deployed, monkeypatch)
    monkeypatch.chdir(deployed)
    family = deployed / "data" / "cache" / "work"
    ended = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    dead = family / f"{ended.stdout.strip()}-left"
    running = family / f"{os.getppid()}-kept"
    for folder in (dead, running):
        folder.mkdir(parents=True)
    with scratch("work"):
        pass
    assert sorted(family.iterdir()) == [running]


def _stubbed_path(tmp_path) -> dict:
    """PATH with uv, bun and sqlite3 stubbed: `uv run … python <args>` runs Python as install.sh asks it to find the deployment root; anything else records that it ran and fails, so nothing past install.sh's check can touch the machine."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "uv").write_text(
        "#!/bin/sh\n"
        'if [ "$1" = run ]; then\n'
        '  while [ "$1" != python ]; do shift; done; shift\n'
        f'  exec {sys.executable} "$@"\n'
        "fi\n"
        f'echo "uv $*" >> {tmp_path / "ran"}\n'
        "exit 1\n"
    )
    for tool in ("bun", "sqlite3"):
        (stubs / tool).write_text(
            f'#!/bin/sh\necho "{tool} $*" >> {tmp_path / "ran"}\nexit 1\n'
        )
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    return {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"}


def _install_from(folder: Path, tmp_path: Path):
    return subprocess.run(
        [str(folder / "install.sh")],
        check=False,
        env=_stubbed_path(tmp_path),
        capture_output=True,
        text=True,
    )


def test_install_runs_only_at_the_deployment_root(deployed, tmp_path):
    for folder in (
        deployed / ".claude" / "worktrees" / "nested",
        deployed.parent / "beside",
    ):
        refused = _install_from(folder, tmp_path)
        assert refused.returncode == 1
        assert refused.stderr.strip() == WORKTREE_REFUSAL
    copied = deployed / "copied"
    for script in ("install.sh", ROOT_MODULE):
        (copied / script).parent.mkdir(parents=True, exist_ok=True)
        (copied / script).write_bytes((REPO / script).read_bytes())
        (copied / script).chmod(0o755)
    inside = _install_from(copied, tmp_path)
    assert inside.returncode == 1
    assert f"{copied} is not a git clone of its own" in inside.stderr
    assert not (tmp_path / "ran").exists(), "nothing past the check ran"

    _install_from(deployed, tmp_path)
    assert "uv self update" in (tmp_path / "ran").read_text(), (
        "the root passes the check"
    )


def _uninstall(folder: Path, bin_dir: Path, tmp_path: Path):
    stubs = tmp_path / "uv-stub"
    stubs.mkdir(exist_ok=True)
    (stubs / "uv").write_text(f'#!/bin/sh\necho "{bin_dir}"\n')
    (stubs / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "AWS_CONFIG_FILE": str(tmp_path / "no-aws-config"),
    }
    return subprocess.run(
        [str(folder / "uninstall.sh")],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )


def test_uninstall_leaves_a_link_into_another_folder(deployed, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    link = bin_dir / "locus"
    link.symlink_to(deployed / ".venv" / "bin" / "locus")
    done = _uninstall(deployed / ".claude" / "worktrees" / "nested", bin_dir, tmp_path)
    assert done.returncode == 0, done.stderr
    assert link.is_symlink()
    assert "left alone" in done.stdout


def test_uninstall_removes_its_own_link(deployed, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    link = bin_dir / "locus"
    link.symlink_to(deployed / ".venv" / "bin" / "locus")
    done = _uninstall(deployed, bin_dir, tmp_path)
    assert done.returncode == 0, done.stderr
    assert not link.is_symlink()
