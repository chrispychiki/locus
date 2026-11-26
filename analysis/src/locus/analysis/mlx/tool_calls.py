"""A tool call the model wrote one known repair away from readable is read; any other unreadable call is the turn's text.

Upstream reads a turn's tool calls with the served family's parser (tools/parsers: qwen3_coder for Qwen, gemma4 for Gemma 4) over the text between the call markers, and when the turn carries a call region but no call in it can be read, it fails the whole response: the stream ends on an error, and the turn the model wrote is lost.

`install_tool_calls` keeps upstream's reading for every turn it reads, and adds two outcomes to a turn whose calls it cannot read:

- **A near miss is read.** A call is a near miss when one known repair makes it a call the family's own parser reads, to a tool the request declared: a Qwen array argument that is valid JSON once its outer brackets are added, or an array or object argument once its bare keys are quoted; a Gemma 4 call whose arguments are written without the braces around them. Every repaired turn goes through upstream's own extractor again, so a repair only ever hands upstream text in the form its parser reads, and the serve log names each repair with the call as written. A call that needs two repairs, names a tool the request did not declare, or comes out of its repair without every argument that tool requires, is not a near miss.
- **Anything else is the turn's text.** Upstream drops the unreadable call from the reply's text, as it drops every call region, and the reply carries what the model wrote around it, with no calls; the serve log names the call. A turn cut at the token limit keeps upstream's reading, which already never fails one.

Nothing is streamed of a call the parser cannot read (tools/streaming.py opens a call only once its name and a value have parsed), so a call read by repair reaches the client whole in the stream's last chunk, as any call does. Every upstream function the reading rests on is pinned; on drift the server refuses to boot (patching.py).
"""

import json
import logging
import re

from .patching import expect_source

logger = logging.getLogger("locus.analysis.mlx.tool_calls")

EXPECTED_SHA256 = {
    "responses_state.parse_assistant_tool_calls": "c83d8a546e4a78fcbe1aab4768e43d89d800eb3532b8349720639343f919f941",
    "extractor.process_tool_calls": "94ea1b7b4d61068407708a57fb6b0ae22aab3f4a8e610dabc95b39e9a718c903",
    "ParseResult.raise_if_failed": "c896c345d4b4900d87a40d03e077d9ed7da12689becf8d027e5087b4430939e0",
    "ToolCallDeltaState.feed": "7a840d7e9249ea92408731097621e8342f30a42514c5cb4f6ccc55ab35cdbc67",
    "ToolCallDeltaState.finish": "a2e2a9af2cf55d48ca7277fdcc9ad4136c34762043c698ce8daa3bfd34407cdf",
    "qwen3_coder.parse_tool_call": "11b66a18f34fdb0417aefa584c71f602ca1db631b283ab62bfea800758ff6d88",
    "qwen3_coder._parse_xml_function_call": "c2146d97ec1cbb915f9c5338d30c381469ad82bb71794d8fb003699f5e03c39b",
    "qwen3_coder._convert_param_value": "682cc6f965f8ebd37008d7d9e1eaa263e83f851955be4c050009494184532cac",
    "gemma4.parse_tool_call": "9149e1fc6bc3240fea4dda68c527ecf623af317c6e82271dd3c5609be2081852",
}

OWES = (
    "The reading rests on: the chat handler reaching parse_assistant_tool_calls through the "
    "server module's name; that function splitting the thinking off and handing the rest to "
    "process_tool_calls, which reads each region between the parser's markers with "
    "parse_tool_call and collects what fails as errors; raise_if_failed raising only when a "
    "turn not cut at the token limit has errors and no calls; the streaming state streaming "
    "nothing of a call its parser cannot read; Qwen's parser reading an array or object "
    "parameter as JSON, else a Python literal, else failing; and Gemma 4's parser needing "
    "the braces after the call's name — re-verify those against the installed version, then "
    "re-pin (analysis/src/locus/analysis/mlx/tool_calls.py)."
)

_QWEN_CALL = re.compile(r"<function=([^>\n]+)>.*</function>", re.DOTALL)
_QWEN_PARAMETER = re.compile(r"(<parameter=([^>\n]+)>)(.*?)(</parameter>)", re.DOTALL)
_BARE_KEY = re.compile(r"([{,]\s*)([A-Za-z_]\w*)(\s*:)")
_GEMMA_CALL = re.compile(r"(?:call:)?([\w.:-]+)\{.*\}", re.DOTALL)
_GEMMA_UNBRACED = re.compile(r"(?:call:)?([\w.:-]+)[ \t]+(\S.*)", re.DOTALL)


def _complete(call: dict, tools) -> bool:
    """Whether a call names a tool the request declared and carries every argument that tool requires."""
    name = call["function"]["name"]
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or function.get("name") != name:
            continue
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            return False
        required = (function.get("parameters") or {}).get("required") or []
        return isinstance(arguments, dict) and all(k in arguments for k in required)
    return False


def _family(tool_module) -> str | None:
    name = getattr(tool_module, "__name__", "").rsplit(".", 1)[-1]
    return name if name in ("qwen3_coder", "gemma4") else None


def _json_argument(value: str, kind: str):
    """The one repair that turns a Qwen array or object argument into JSON of its declared kind, as (value, repair), or None when none or more than one does."""
    candidates = []
    if kind in ("array", "arr", "list") or kind.startswith("list"):
        candidates.append(("[" + value.strip() + "]", "outer brackets added"))
    quoted = _BARE_KEY.sub(r'\1"\2"\3', value)
    if quoted != value:
        candidates.append((quoted, "bare keys quoted"))
    found = []
    for text, repair in candidates:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list if kind.startswith(("arr", "list")) else dict):
            found.append((parsed, repair))
    return found[0] if len(found) == 1 else None


def _qwen_region(body: str, tools, parser) -> tuple[str, str] | None:
    """A Qwen call region repaired: each parameter the parser cannot convert, of an array or object type, given its one repair."""
    match = _QWEN_CALL.search(body)
    if not match:
        return None
    config = parser._get_arguments_config(match[1].strip(), tools)
    repairs = []

    def repaired(parameter):
        name = parameter[2]
        value = parameter[3].removeprefix("\n").removesuffix("\n")
        kind = str((config.get(name) or {}).get("type", "")).strip().lower()
        if not kind.startswith(("arr", "list", "obj", "dict")):
            return parameter[0]
        try:
            parser._convert_param_value(value, name, config)
            return parameter[0]
        except (ValueError, SyntaxError, TypeError):
            pass
        fixed = _json_argument(value, kind)
        if fixed is None:
            repairs.append(None)
            return parameter[0]
        repairs.append(f"{name}: {fixed[1]}")
        return parameter[1] + "\n" + json.dumps(fixed[0]) + "\n" + parameter[4]

    text = _QWEN_PARAMETER.sub(repaired, body)
    if not repairs or None in repairs:
        return None
    return text, "; ".join(repairs)


def _gemma_region(body: str) -> tuple[str, str] | None:
    """A Gemma 4 call region whose arguments were written without the braces around them, braced."""
    text = body.strip()
    if _GEMMA_CALL.fullmatch(text):
        return None
    match = _GEMMA_UNBRACED.fullmatch(text)
    if not match or ":" not in match[2]:
        return None
    return f"call:{match[1]}{{{match[2].strip()}}}", "braces added around the arguments"


def _reads(tool_module, body: str, tools) -> bool:
    """Whether the parser reads a call region, as upstream's extractor judges it: any exception is a failure."""
    try:
        tool_module.parse_tool_call(body.strip(), tools)
    except Exception:  # noqa: BLE001 — the extractor fails a region on any exception alike
        return False
    return True


def near_miss(content: str, tool_module, tools) -> tuple[str, str] | None:
    """The turn's text with its unreadable call given its one repair, and the repair named, or None when the turn is not a near miss."""
    family = _family(tool_module)
    if family is None:
        return None
    start, end = tool_module.tool_call_start, tool_module.tool_call_end
    pattern = re.compile(f"{re.escape(start)}(.*?){re.escape(end)}", re.DOTALL)
    regions = pattern.findall(content)
    if not regions:
        return None
    fixed, named = content, []
    for body in regions:
        if _reads(tool_module, body, tools):
            continue
        if family == "qwen3_coder":
            repair = _qwen_region(body, tools, tool_module)
        else:
            repair = _gemma_region(body)
        if repair is None:
            return None
        fixed = fixed.replace(start + body + end, start + repair[0] + end, 1)
        named.append(repair[1])
    return (fixed, "; ".join(named)) if named else None


def verify_upstream() -> None:
    """Refuse the boot unless every upstream function the reading rests on is the pinned source (patching.py owns the policy)."""
    from mlx_vlm.server import responses_state
    from mlx_vlm.tools import extractor
    from mlx_vlm.tools.parsers import gemma4, qwen3_coder
    from mlx_vlm.tools.streaming import ToolCallDeltaState
    from mlx_vlm.tools.types import ParseResult

    pinned = {
        "responses_state.parse_assistant_tool_calls": responses_state.parse_assistant_tool_calls,
        "extractor.process_tool_calls": extractor.process_tool_calls,
        "ParseResult.raise_if_failed": ParseResult.raise_if_failed,
        "ToolCallDeltaState.feed": ToolCallDeltaState.feed,
        "ToolCallDeltaState.finish": ToolCallDeltaState.finish,
        "qwen3_coder.parse_tool_call": qwen3_coder.parse_tool_call,
        "qwen3_coder._parse_xml_function_call": qwen3_coder._parse_xml_function_call,
        "qwen3_coder._convert_param_value": qwen3_coder._convert_param_value,
        "gemma4.parse_tool_call": gemma4.parse_tool_call,
    }
    for what, fn in pinned.items():
        expect_source("tool calls", what, fn, EXPECTED_SHA256[what], OWES)


def install_tool_calls() -> None:
    """Read a near-miss tool call after its one repair, and return any other unreadable call as the turn's text, never as a failed response."""
    from mlx_vlm.server import openai as server_openai
    from mlx_vlm.server import responses_state
    from mlx_vlm.tools import extractor
    from mlx_vlm.tools.types import ToolCallParseError

    verify_upstream()
    original = responses_state.parse_assistant_tool_calls

    def reading(
        text,
        tool_module,
        tools,
        *,
        starts_in_thinking=False,
        thinking_start_token=None,
        thinking_end_token=None,
        finish_reason=None,
    ):
        try:
            result = original(
                text,
                tool_module,
                tools,
                starts_in_thinking=starts_in_thinking,
                thinking_start_token=thinking_start_token,
                thinking_end_token=thinking_end_token,
                finish_reason=finish_reason,
            )
        except ToolCallParseError:
            result = None
        if result is not None and (result.calls or finish_reason == "length"):
            return result
        content = (
            responses_state.ThinkingStreamState(
                starts_in_thinking, thinking_start_token, thinking_end_token
            )
            .feed(text, last=True)
            .content
            or ""
        )
        repair = near_miss(content, tool_module, tools)
        if repair is not None:
            read = extractor.process_tool_calls(repair[0], tool_module, tools)
            if (
                read.calls
                and not read.errors
                and all(_complete(call, tools) for call in read.calls)
            ):
                logger.warning(
                    f"tool call read after one repair ({repair[1]}); as written: {content.strip()!r}"
                )
                return read
        if result is None:
            logger.warning(
                f"tool call could not be read, so the turn is its text without it; as written: {content.strip()!r}"
            )
            return extractor.process_tool_calls(content, tool_module, tools)
        return result

    server_openai.parse_assistant_tool_calls = reading
