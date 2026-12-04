"""The analyses library's own machinery: how a run's ending reaches its caller, its log kept apart from its neighbours' when several run on threads, and the directory it is given."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from locus.analysis import analyses, engine
from locus.analysis.analyses import (
    PayloadOverflow,
    Price,
    Refused,
    _home,
    price,
    run,
)
from locus.evidence.speak import beating, say, saying_into

OVER = {
    "model": "m",
    "budget_tokens": 100,
    "turn1": {
        "fits": False,
        "total_tokens": 150,
        "text_tokens": 50,
        "screenshot_tokens": 100,
        "widest_interval_tokens": 90,
        "context_pct": 75.0,
    },
}


def priced(question: str, slice_id: str = "01794239858518-3rgy") -> Price:
    return Price(
        (slice_id,), question, "m", 1000, {"turn1": {"fits": True}, "headline": "h"}
    )


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    """run over a stand-in window and engine: each question names what the stand-in run does."""
    from locus.analysis.model import cards

    @contextmanager
    def window(slices, model, screenshot_interval_ms):
        rows = [{"recorder_slice": slices[0], "visitor_id": "v"}]
        yield str(tmp_path / "events.db"), None, None, rows, "m", {}

    monkeypatch.setattr(analyses, "_window", window)
    monkeypatch.setattr(analyses, "_local_server", lambda model: None)
    monkeypatch.setattr(cards, "declared_card", lambda model: None)
    monkeypatch.setattr(cards, "declared_pricing", lambda model: None)

    def run_analysis(conn, window, *, out_dir, question, **kwargs):
        if question == "answer":
            say("asking m")
            return {
                "dir": str(out_dir),
                "response_path": str(out_dir / "1_answer_response.txt"),
                "refused_screenshots": 0,
            }
        if question == "overflow":
            raise PayloadOverflow(OVER)
        if question == "boom":
            raise RuntimeError("boom")
        if question.startswith("chatter "):
            tag = question.removeprefix("chatter ")
            with beating(f"pulse {tag}", every_s=0.01):
                for i in range(50):
                    say(f"say {tag} {i}")
                    print(f"print {tag} {i}")
                    sys.stderr.write(f"stderr {tag} {i}\n")
                    time.sleep(0.002)
            return {
                "dir": str(out_dir),
                "response_path": str(out_dir / "1_answer_response.txt"),
                "refused_screenshots": 0,
            }
        raise AssertionError(question)

    monkeypatch.setattr(engine, "run_analysis", run_analysis)


def test_a_run_announces_its_directory_and_returns_its_record(deployment, capsys):
    record = run(priced("answer"))
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("started ") and line.endswith(f"  {record['dir']}")
    log = (Path(record["dir"]) / "analysis.log").read_text()
    assert "asking m" in log
    assert '"headline": "answered' in log.splitlines()[-1]


@pytest.mark.parametrize("local", [True, False])
def test_the_reminder_is_a_lone_runs_result_and_a_scripts_exit(
    deployment, monkeypatch, local
):
    """On a local card alone: `locus analyze --run` ends its result with it, and a script asks for it as it exits, its analyses' own results saying nothing of it."""
    from locus.analysis.mlx import lifecycle
    from locus.analysis.model import cards

    asked = []
    card = object.__new__(cards.LocalCard) if local else None
    monkeypatch.setattr(cards, "declared_card", lambda model: card)
    monkeypatch.setattr(lifecycle, "still_up", lambda: "still up")
    monkeypatch.setattr(lifecycle, "remind_at_exit", lambda: asked.append(True))

    def headline(log: Path) -> str:
        return json.loads(log.read_text().splitlines()[-1])["headline"]

    record = run(priced("answer"))
    answer = "answered — 1_answer_response.txt"
    assert headline(Path(record["dir"]) / "analysis.log") == answer
    assert asked == [True] * local

    with analyses.homed(["s"], "m", 1000) as analysis:
        log = analysis.dir / "analysis.log"
        with saying_into(log):
            analyses.answered(analysis, "answer", alone=True)
    assert headline(log) == answer + ("; still up" if local else "")
    assert asked == [True] * local


def test_a_refusal_before_the_directory_is_raised_with_no_log(deployment, monkeypatch):
    @contextmanager
    def unresolved(slices, model, screenshot_interval_ms):
        raise Refused("no slice x")
        yield

    monkeypatch.setattr(analyses, "_window", unresolved)
    with pytest.raises(Refused, match="no slice x") as refused:
        run(priced("answer"))
    assert not getattr(refused.value, "__notes__", None)


def test_a_refusal_is_raised_as_itself_and_said_in_its_log(deployment):
    """An overflow found while the analysis runs carries the price report as `price` returns it, headline and all, as one refused before the run does."""
    with pytest.raises(PayloadOverflow) as refused:
        run(priced("overflow"))
    assert refused.value.price["headline"].startswith("m: does not fit")
    assert refused.value.price["turn1"] == OVER["turn1"]
    log = Path(refused.value.__notes__[0].removeprefix("its log: ")).read_text()
    assert "over the fit budget" in log and "Traceback" not in log


def test_slices_given_as_any_iterable_are_priced_and_kept(deployment, monkeypatch):
    monkeypatch.setattr(analyses, "export_declared", lambda: None)
    monkeypatch.setattr(
        analyses, "_priced", lambda *args: {**OVER, "turn1": {**OVER["turn1"]}}
    )
    assert price(iter(["a", "b"]), "q").slices == ("a", "b")
    with pytest.raises(TypeError):
        price("a", "q")


def test_anything_else_is_raised_as_itself_with_its_traceback_in_the_log(
    deployment,
):
    with pytest.raises(RuntimeError, match="boom") as raised:
        run(priced("boom"))
    log = Path(raised.value.__notes__[0].removeprefix("its log: ")).read_text()
    assert "Traceback" in log and "RuntimeError: boom" in log


def test_a_price_that_did_not_fit_is_refused_before_anything_starts(deployment):
    over = Price(("s",), "answer", "m", 1000, {**OVER, "headline": "h"})
    with pytest.raises(PayloadOverflow):
        run(over)


def test_two_analyses_on_a_pool_keep_their_logs_apart(deployment):
    """Narration and a pulse's beats each land in the log of the run they were said in; what other code writes to stdout or stderr lands in neither."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, priced("chatter one", "01794239858518-aaaa"))
        second = pool.submit(run, priced("chatter two", "01794239858518-bbbb"))
        records = first.result(timeout=30), second.result(timeout=30)
    for record, mine, theirs in zip(records, ("one", "two"), ("two", "one")):
        log = (Path(record["dir"]) / "analysis.log").read_text()
        for kind in ("say", "pulse"):
            assert f"{kind} {mine}" in log
            assert f"{kind} {theirs}" not in log
        assert "print " not in log and "stderr " not in log


def test_two_analyses_in_one_microsecond_take_consecutive_directories(
    tmp_path, monkeypatch
):
    moment = datetime(2026, 11, 17, 12, 0, 0, 500, tzinfo=UTC)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment

    monkeypatch.setattr(analyses, "datetime", Frozen)
    rows = [{"recorder_slice": "01794239858518-3rgy", "visitor_id": "v"}]
    db = str(tmp_path / "events.db")
    first, second = _home(db, rows), _home(db, rows)
    assert first.name == "2026-11-17T12-00-00-000500Z_v-3rgy"
    assert second.name == "2026-11-17T12-00-00-000501Z_v-3rgy"
    assert first.is_dir() and second.is_dir()
    assert isinstance(first, Path)
