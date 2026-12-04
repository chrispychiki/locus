"""Analyses as code: a window priced and its analysis run from Python, as `locus analyze` does from the shell.

    from locus.analysis.analyses import price, run

    priced = price(["01794239858518-3rgy"], "Where did the visitor hesitate, and why?")
    print(priced)                # the price report's headline
    record = run(priced)         # the analysis, start to answer
    record["response_path"]      # the answer

`price` counts the composed model-payload exactly, spending nothing, and returns a Price: the report `locus analyze` prints (`.report`) and what it priced. `run` takes a Price — nothing runs that was not priced first — and runs that analysis as `locus analyze --run` does: its directory under `analyses/` (the record's `dir`), announced on stdout the moment it exists (`started <stamp>  <dir>`), everything it says in the `analysis.log` inside. It returns the analysis's record, or raises Refused (locus.evidence.refusal) when it cannot run as asked, the message saying what would let it. Two kinds of refusal have their own class:

- PayloadOverflow — the payload is over the card's fit budget; the price report is attached (`.price`). A Price that did not fit is refused before anything starts; one that did is priced again when it runs, since counts are never stored.
- SpendWall — a declared spend cap is reached.

Any other refusal is a name that does not resolve (a slice, the card, a site's context) or makes no window, a local server that cannot start, or a deployment that can run no analysis (a script run outside the deployment root, a missing extra or key, a declaration that does not parse). `price` raises Refused too.

Anything else the run raises is raised as itself, its traceback in the analysis's log. Whatever is raised once the analysis has its directory names that log in a note.

Several analyses are several `run`s on threads, which share what the process has loaded. Each says its narration, its result and how it ended into its own log; anything else code writes to stdout or stderr goes to the script's own:

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=at_once) as pool:
        runs = {pool.submit(run, p): p for p in prices}
        for done in as_completed(runs):
            record = done.result()

`at_once` is how many run at a time, each rendering its screenshots in a browser of its own; what that costs and buys on each backend is in the analyze-recordings skill. Analyses reach the model in the order their rendering finishes, not the order they started: take results as they complete.

The cards can be any mix, in any order. A run on a local card starts the local server when it is not up, and the server loads the model each request names. It stays up until `analysis/scripts/stop-server.sh` stops it, and a script that ran on a local card says so on stderr as it exits.

Run a script using this with `uv run python <file>` from inside the deployment root, which gives it the deployment's environment; the file itself can live anywhere. A SIGTERM or SIGKILL to the script takes its analyses with it: each log then ends without a result line, and its directory keeps the transcripts written so far. Ctrl-C (SIGINT) reaches only the main thread, so runs on a pool carry on to their end; a script meant to stop on it sets `signal.signal(signal.SIGINT, signal.SIG_DFL)`.
"""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from locus.evidence.clock import utc_stamp
from locus.evidence.db import connect
from locus.evidence.deployment import export_declared
from locus.evidence.refusal import Refused
from locus.evidence.speak import say, saying_into, started

from .engine import PayloadOverflow
from .mlx import lifecycle
from .resolve import (
    card,
    derived_root,
    events_db,
    site_contexts,
    slice_address,
)
from .select_screenshots import SCREENSHOT_INTERVAL_MS
from .spend import SpendWall

__all__ = [
    "PayloadOverflow",
    "Price",
    "Refused",
    "SpendWall",
    "price",
    "run",
]


@dataclass(frozen=True)
class Price:
    """One window priced: what was priced — the slice addresses, the question, the card, the activity-screenshot interval — and the report, as `locus analyze` prints it."""

    slices: tuple[str, ...]
    question: str
    model: str
    screenshot_interval_ms: int
    report: dict

    @property
    def fits(self) -> bool:
        return self.report["turn1"]["fits"]

    def __str__(self) -> str:
        return self.report["headline"]


def price(
    slices: list[str],
    question: str,
    *,
    model: str | None = None,
    screenshot_interval_ms: int = SCREENSHOT_INTERVAL_MS,
) -> Price:
    """Price the analysis of `question` over `slices` — whole slices by id (`<visitor>/<slice>` where an id is shared), or exactly one route-boundary piece (`<slice>#<k>`) — on the card named `model`, or the deployment's default. Counted exactly, spending nothing."""
    if isinstance(slices, str):
        raise TypeError(
            "slices is a list of slice addresses — one slice is a list of one"
        )
    slices = tuple(slices)
    export_declared()
    with _window(slices, model, screenshot_interval_ms) as (
        _,
        conn,
        window,
        _,
        named,
        contexts,
    ):
        report = _headlined(
            _priced(conn, window, question, named, contexts, screenshot_interval_ms),
            named,
        )
    return Price(slices, question, named, screenshot_interval_ms, report)


def run(price: Price) -> dict:
    """Run the priced analysis to its answer on this thread and return its record — window.json's manifest with the analysis `dir` and the answer's `response_path` — or raise."""
    if not isinstance(price, Price):
        raise TypeError("run takes the Price that price() returned")
    if not price.fits:
        raise PayloadOverflow(price.report)
    export_declared()
    if _local(price.model):
        lifecycle.remind_at_exit()
    with homed(
        list(price.slices), price.model, price.screenshot_interval_ms
    ) as analysis:
        log = analysis.dir / "analysis.log"
        started(analysis.dir)
        try:
            with saying_into(log):
                return answered(analysis, price.question, alone=False)
        except BaseException as ending:
            ending.add_note(f"its log: {log}")
            raise


@contextmanager
def _window(slices, model: str | None, screenshot_interval_ms: int):
    """What an analysis names, checked and resolved against the deployment: (db path, connection, window, slice rows, card, site contexts)."""
    from .window import resolve_window

    if screenshot_interval_ms <= 0:
        raise Refused(
            f"screenshot_interval_ms is the milliseconds between activity-screenshots, "
            f"so it is positive; got {screenshot_interval_ms}"
        )
    db = events_db()
    conn = connect(db)
    try:
        addressed = [slice_address(conn, s) for s in slices]
        window_start = window_end = None
        if any(ws is not None or we is not None for _, ws, we in addressed):
            if len(addressed) > 1:
                raise Refused(
                    "a piece address is an analysis of its own — name it alone"
                )
            _, window_start, window_end = addressed[0]
        rows = [row for row, _, _ in addressed]
        slice_ids = [row["id"] for row in rows]
        try:
            window = resolve_window(conn, slice_ids, window_start, window_end)
        except ValueError as unwindowed:
            # Every wall on what a window may name fires in resolve_window.
            raise Refused(str(unwindowed)) from None
        yield db, conn, window, rows, card(model), site_contexts(conn, slice_ids)
    finally:
        conn.close()


def _priced(conn, window, question, model, contexts, screenshot_interval_ms) -> dict:
    from .engine import price_analysis

    return price_analysis(
        conn,
        window,
        question=question,
        model=model,
        site_contexts=contexts,
        screenshot_interval_ms=screenshot_interval_ms,
    )


def _headlined(price: dict, model: str) -> dict:
    """The price report: its fit-and-cost headline first, the whittling surfaces (per-slice, pieces) after."""
    turn1 = price["turn1"]
    cost = (
        f", turn-1 input ${price['pricing']['turn1_input_usd']}"
        if "pricing" in price
        else ""
    )
    server = _local_server(model)
    verdict = (
        ""
        if turn1["fits"]
        else f"; over the fit budget of {price['budget_tokens']} tokens, and "
        f"{turn1['widest_interval_tokens']} at the widest screenshot interval"
    )
    return {
        "current_timestamp": utc_stamp(),
        "headline": (
            f"{price['model']}: "
            f"{'fits' if turn1['fits'] else 'does not fit'} — "
            f"{turn1['total_tokens']} tokens ({turn1['text_tokens']} text "
            f"+ {turn1['screenshot_tokens']} screenshots), {turn1['context_pct']}% "
            f"of context{cost}" + (server["line"] if server else "") + verdict
        ),
        **price,
        **({"local_server": server} if server else {}),
    }


def _local_server(model: str) -> dict | None:
    """The local server as a local card's price report states it, or None for a paid card: whether it is up and, when it answers, the model it has loaded and how busy it is, with the report's line. Neither decides whether the card can run, since a run starts the server and the server loads the card's model; only another deployment's server being up refuses the run (lifecycle.elsewhere), which the line then says."""
    from typing import assert_never

    from .model.cards import GeminiCard, LocalCard, declared_card
    from .model.openai_compat import server_health

    match declared := declared_card(model):
        case LocalCard():
            pass
        case GeminiCard():
            return None
        case _:
            assert_never(declared)
    from .mlx import lifecycle

    health = server_health()
    elsewhere = lifecycle.elsewhere() if health is None else None
    # /health can be slow from a server that is up and busy.
    up = health is not None or (elsewhere is None and lifecycle.holder() is not None)
    if elsewhere is not None:
        line = f"; a run is refused: {elsewhere}"
    elif up and health is None:
        line = "; the local server is up and did not say how busy it is"
    elif health is None:
        line = "; the local server is not up: a run starts it"
    else:
        line = (
            f"; the local server has {health['admission']['running']} running, "
            f"{health['admission']['waiting']} waiting, served one at a time"
        )
    return {
        "up": up,
        "loaded_model": None if health is None else health["loaded_model"],
        "admission": None if health is None else health["admission"],
        "line": line,
    }


def _local(model: str) -> bool:
    from .model.cards import LocalCard, declared_card

    return isinstance(declared_card(model), LocalCard)


def _home(db: str, rows: list[sqlite3.Row]) -> Path:
    """Make the analysis's directory, named by occasion, then subject — the UTC moment it ran (first, so the family sorts chronologically), then the visitor and which of their slices. Two analyses over the same subject are different artifacts by design; the directory is created exclusively, so two that start in the same microsecond take consecutive ones."""
    from .engine import home_analysis

    first = rows[0]
    slice_part = first["recorder_slice"].rpartition("-")[2] or first["recorder_slice"]
    # The visitor id rides whole: any id a surface emits pastes into an AE equality or an
    # R2 filter as-is, so no surface ever teaches an abbreviated one.
    subject = f"{first['visitor_id']}-{slice_part}"
    if len(rows) > 1:
        subject += f"_plus{len(rows) - 1}"
    moment = datetime.now(UTC)
    while True:
        stamp = moment.strftime("%Y-%m-%dT%H-%M-%S-%fZ")
        try:
            return home_analysis(derived_root(db) / "analyses" / f"{stamp}_{subject}")
        except FileExistsError:
            moment += timedelta(microseconds=1)


@dataclass(frozen=True)
class Homed:
    """An analysis checked and given its directory, ready to run."""

    dir: Path
    conn: sqlite3.Connection
    window: object
    model: str
    site_contexts: dict
    screenshot_interval_ms: int


@contextmanager
def homed(slices, model: str | None, screenshot_interval_ms: int):
    """An analysis's names resolved, then its directory made (Homed); `locus analyze --run` and `run` both start here. The spend walls are checked and, on a local card, its server is up (lifecycle.up) before the directory is made, so a refusal leaves nothing in `analyses/`."""
    from .model.cards import declared_pricing
    from .spend import check_walls

    with _window(slices, model, screenshot_interval_ms) as (
        db,
        conn,
        window,
        rows,
        named,
        contexts,
    ):
        if declared_pricing(named):
            check_walls()
        if _local(named):
            lifecycle.up()
        yield Homed(
            _home(db, rows), conn, window, named, contexts, screenshot_interval_ms
        )


def answered(analysis: Homed, question: str, *, alone: bool) -> dict:
    """Run the analysis to its answer and say its result line into its log, or raise; an overflow found at the wire is said and raised with its whole price report. `alone` is a run that is its process's whole work, `locus analyze --run`'s: on a local card, its result ends with the reminder that the server is still up, and a run that fails says the reminder before its failure."""
    from .engine import run_analysis

    def reminder() -> str | None:
        return lifecycle.still_up() if alone and _local(analysis.model) else None

    try:
        try:
            result = run_analysis(
                analysis.conn,
                analysis.window,
                out_dir=analysis.dir,
                question=question,
                model=analysis.model,
                site_contexts=analysis.site_contexts,
                screenshot_interval_ms=analysis.screenshot_interval_ms,
            )
        except PayloadOverflow as overflow:
            report = _headlined(overflow.price, analysis.model)
            say(json.dumps(report))
            raise PayloadOverflow(report) from None
    except BaseException:
        if said := reminder():
            say(said)
        raise
    still_up = reminder()
    say(
        json.dumps(
            {
                "current_timestamp": utc_stamp(),
                "headline": f"answered — {Path(result['response_path']).name}"
                + (
                    f"; {result['refused_screenshots']} pulled screenshot(s) "
                    f"refused — no room left in the context"
                    if result["refused_screenshots"]
                    else ""
                )
                + (f"; {still_up}" if still_up else ""),
                **result,
            }
        )
    )
    return result
