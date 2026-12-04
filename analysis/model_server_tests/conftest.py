"""The suite that needs the model server: the bundled mlx server.

It runs only when this directory is named: `uv run pytest model_server_tests --card <card name>` from analysis/. Every test runs on that local card's model, starting the server as any run does (lifecycle.up), and skips with a reason when mlx cannot run on the machine (it needs Apple silicon under macOS); a test marked `family` runs only on a card of that family. The server records only its latest request's rendered prompt, so a test marked `reads_rendering` runs while no other test of the suite runs, on any worker.
"""

import fcntl
import os
import platform
import sys
from pathlib import Path

import pytest

ANALYSIS = Path(__file__).resolve().parents[1]
# The analysis and evidence support modules, where the fixtures these tests run under live.
sys.path.insert(0, str(ANALYSIS / "tests"))
sys.path.insert(0, str(ANALYSIS.parent / "evidence" / "tests"))

from _analysis_support import (
    shipped_card_roster,  # noqa: F401 — autouse fixture
    spend_isolation,  # noqa: F401 — autouse fixture
)
from _support import (
    contained,  # noqa: F401 — autouse fixture, registered by import
    distilled_db,  # noqa: F401
    own_deployment,
)


def _unservable_platform() -> str | None:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return None
    return f"mlx runs only on Apple silicon under macOS; this machine is {platform.system()} on {platform.machine()}"


def pytest_addoption(parser):
    parser.addoption("--card", help="the local card whose model the suite runs on")


def pytest_configure(config):
    # Where the tests' own helpers find the card (test_integration.served_model).
    os.environ["LOCUS_TEST_CARD"] = config.getoption("card") or ""
    config.addinivalue_line(
        "markers", "family(name): runs only on a card of that family"
    )
    config.addinivalue_line(
        "markers",
        "reads_rendering: reads the server's record of the latest request's rendered prompt, "
        "so runs while no other test of the suite does",
    )


@pytest.fixture(autouse=True)
def rendering_record_held(request, tmp_path_factory):
    """Every test holds the lock shared and a test reading the rendering holds it alone, so no request of another test lands between its own request and its read. The lock file is in the parent of each worker's temp directory, which all workers share."""
    alone = request.node.get_closest_marker("reads_rendering") is not None
    with open(tmp_path_factory.getbasetemp().parent / "rendering.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if alone else fcntl.LOCK_SH)
        yield


@pytest.fixture(autouse=True)
def own_deployment_on_the_real_server(tmp_path, monkeypatch):
    """Everything a test's runs keep goes to a deployment of the test's own at its directory, and its requests go to the real deployment's server, the one the suite runs on."""
    from locus.analysis.mlx import paths

    real = paths.deployment()
    own_deployment(tmp_path, monkeypatch)
    monkeypatch.setattr(paths, "deployment", lambda: real)


@pytest.fixture(scope="session", autouse=True)
def served_card(request) -> str:
    """The name of the card the suite runs on, with the server up for it."""
    from locus.analysis.mlx import lifecycle

    lifecycle.up()
    return request.config.getoption("card")


def pytest_collection_modifyitems(config, items):
    from locus.analysis.model.cards import LocalCard, cards_of, local_card

    here = [i for i in items if Path(i.path).is_relative_to(Path(__file__).parent)]
    if not here:
        return
    name = config.getoption("card")
    reason = _unservable_platform()
    if reason is None and name not in cards_of(LocalCard):
        raise pytest.UsageError(
            f"name the local card to run on: --card, one of {', '.join(cards_of(LocalCard))}"
        )
    for item in here:
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))
            continue
        family = item.get_closest_marker("family")
        if family is not None and family.args[0] != local_card(name).family:
            item.add_marker(
                pytest.mark.skip(reason=f"a {family.args[0]} test; this runs on {name}")
            )
