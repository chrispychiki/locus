"""The tool-call reading over upstream's real parsers: a near miss read after its one repair, any other unreadable call left as the turn's text, and every readable turn read as upstream reads it."""

import json

import locus.analysis.mlx.tool_calls as tc
import pytest
from locus.analysis.prompts import request_screenshots_tool
from locus.evidence.refusal import Refused
from mlx_vlm.server import openai as server_openai
from mlx_vlm.server import responses_state
from mlx_vlm.tools.parsers import gemma4, qwen3_coder
from mlx_vlm.tools.types import ToolCallParseError

TOOLS = [{"type": "function", "function": request_screenshots_tool()}]
UPSTREAM = responses_state.parse_assistant_tool_calls


@pytest.fixture
def read(monkeypatch):
    monkeypatch.setattr(server_openai, "parse_assistant_tool_calls", UPSTREAM)
    tc.install_tool_calls()
    return server_openai.parse_assistant_tool_calls


def qwen(value: str) -> str:
    return (
        "<tool_call>\n<function=request_screenshots>\n<parameter=screenshots>\n"
        f"{value}\n</parameter>\n</function>\n</tool_call>"
    )


def arguments(result) -> list:
    return [json.loads(call["function"]["arguments"]) for call in result.calls]


@pytest.mark.parametrize(
    ("module", "text", "repair"),
    [
        (qwen3_coder, qwen('[{timestamp: 1000, label: "S1"}]'), "bare keys quoted"),
        (
            qwen3_coder,
            # JSON's true, so not a Python literal either, the way upstream reads a tuple.
            qwen(
                '{"timestamp": 1000, "zoom": true}, {"timestamp": 2000, "zoom": false}'
            ),
            "outer brackets added",
        ),
        (
            gemma4,
            "<|tool_call>call:request_screenshots screenshots:[{timestamp:1000}]<tool_call|>",
            "braces added",
        ),
    ],
)
def test_a_near_miss_is_read_after_its_one_repair(read, caplog, module, text, repair):
    try:
        assert not UPSTREAM(text, module, TOOLS).calls
    except ToolCallParseError:
        pass
    result = read(text, module, TOOLS)
    assert [call["function"]["name"] for call in result.calls] == [
        "request_screenshots"
    ]
    assert arguments(result)[0]["screenshots"][0]["timestamp"] == 1000
    assert any(repair in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("module", "text", "rest"),
    [
        (
            qwen3_coder,
            "Let me look. " + qwen("{timestamp: 1000}, {timestamp: 2000}"),
            "Let me look.",
        ),
        (qwen3_coder, "Answer. <tool_call>\nnonsense\n</tool_call>", "Answer."),
        (gemma4, "Answer. <|tool_call>what even<tool_call|>", "Answer."),
    ],
)
def test_any_other_unreadable_call_leaves_the_turn_as_its_text(
    read, module, text, rest
):
    with pytest.raises(ToolCallParseError):
        UPSTREAM(text, module, TOOLS)
    result = read(text, module, TOOLS)
    assert result.calls == []
    assert result.remaining_text == rest


@pytest.mark.parametrize(
    "text",
    [
        # Markers missing, its argument written as a tag of its own, and its objects not a
        # list: the call it reads to carries none of the required screenshots.
        (
            '<function=request_screenshots>\n    <screenshots>\n        {"timestamp": 1025}\n'
            '        {"timestamp": 7425}\n    </screenshots>\n</function>\n</tool_call>'
        ),
        "<function=delete_everything>\n<parameter=x>\n1\n</parameter>\n</function>",
        # A whole call written without its markers: upstream has already streamed it as text.
        (
            '<function=request_screenshots>\n<parameter=screenshots>\n[{"timestamp": 1000}]\n'
            "</parameter>\n</function>"
        ),
    ],
)
def test_a_call_that_is_not_a_near_miss_stays_text(read, text):
    result = read(text, qwen3_coder, TOOLS)
    assert result.calls == []
    assert result.remaining_text == text


@pytest.mark.parametrize(
    ("module", "text"),
    [
        (qwen3_coder, qwen('[{"timestamp": 1000}]')),
        (
            gemma4,
            "<|tool_call>call:request_screenshots{screenshots:[{timestamp:1000}]}<tool_call|>",
        ),
        (qwen3_coder, "The visitor clicked [01:02.003] and left."),
        (gemma4, "The visitor clicked [01:02.003] and left."),
    ],
)
def test_a_readable_turn_is_read_as_upstream_reads_it(read, module, text):
    assert _without_ids(read(text, module, TOOLS)) == _without_ids(
        UPSTREAM(text, module, TOOLS)
    )


def _without_ids(result):
    calls = [{k: v for k, v in call.items() if k != "id"} for call in result.calls]
    return calls, result.remaining_text, result.errors


def test_a_turn_cut_at_the_token_limit_keeps_upstreams_reading(read):
    text = "Answer. <tool_call>\nnonsense\n</tool_call>"
    assert _without_ids(
        read(text, qwen3_coder, TOOLS, finish_reason="length")
    ) == _without_ids(UPSTREAM(text, qwen3_coder, TOOLS, finish_reason="length"))


def test_refuses_boot_on_upstream_source_drift(monkeypatch):
    monkeypatch.setattr(
        tc,
        "EXPECTED_SHA256",
        {**tc.EXPECTED_SHA256, "gemma4.parse_tool_call": "0" * 64},
    )
    before = server_openai.parse_assistant_tool_calls
    with pytest.raises(Refused, match="upstream drift"):
        tc.install_tool_calls()
    assert server_openai.parse_assistant_tool_calls is before
