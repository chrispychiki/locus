"""Analysis-side test scaffolding: the shipped Gemini card's name, hand-built claims and verdicts, a scripted Conversation, and the offline count.
The event builders, db builders, and the fixtures both suites share live in evidence/tests/_support.py, which conftest.py puts on the import path."""

import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from locus.analysis.ground.claims import Claim, ClaimType, TimestampComponents
from locus.analysis.model.cards import GeminiCard, cards_of, gemini_card
from locus.analysis.model.protocol import Conversation

REPO = Path(__file__).resolve().parents[2]


def gemini_name() -> str:
    """The shipped Gemini card's name, from the roster shipped_card_roster pins for each test."""
    return cards_of(GeminiCard)[0]


def card_roster(
    monkeypatch, root: Path, roster: dict[str, str], default: str | None = None
) -> Path:
    """Point the card roster at a test-built one: one <name>.toml per entry under root/cards, the card named by `default` stamped `default = true`. A body that declares no `model` gets `model = "<name>"` filled in, so a test states the field only when the field is what it tests. Returns the roster directory."""
    from locus.analysis.model import cards as cards_module

    directory = root / "cards"
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in roster.items():
        if "model" not in tomllib.loads(body):
            body = f'model = "{name}"\n{body}'
        if name == default:
            body = f"default = true\n{body}"
        (directory / f"{name}.toml").write_text(body)
    monkeypatch.setattr(cards_module, "cards_dir", lambda: directory)
    return directory


# A valid whole card of each client, for a test to override the one field it is about (card_body).
LOCAL_CARD = {
    "conversation": "openai-compatible",
    "family": "qwen3",
    "image_tokens": {"activity_screenshots": 600, "pulled_screenshots": 1200},
    "thinking_budget": 1,
    "max_tokens": 2,
    "context_tokens": 1000,
    "headroom": 0.8,
    "sampling": {"temperature": 1.0},
}
GEMINI_CARD = {
    "conversation": "gemini",
    "thinking_levels": ["low"],
    "context_tokens": 1000,
    "headroom": 0.5,
    "max_output_tokens": 64,
    "pricing": {
        "input_per_mtok": 1.0,
        "cached_input_per_mtok": 0.1,
        "output_per_mtok": 2.0,
    },
}


def revised(card, **fields):
    """`card` with `fields` set over it, read again by the roster's own check — a card the roster would refuse is refused here too."""
    from locus.analysis.model.cards import card_from

    return card_from(
        card.name, {**card.model_dump(exclude={"name"}, exclude_none=True), **fields}
    )


def a_local_card(name: str = "local", **fields):
    """A whole local card built in code, as the roster would read it: LOCAL_CARD with `fields` set over it."""
    from locus.analysis.model.cards import card_from

    return card_from(name, {"model": name, **LOCAL_CARD, **fields})


def card_body(card: dict, **fields) -> str:
    """A card's TOML: `card` with `fields` set over it, a field set to None left out."""
    import json

    def value(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + " }"
        if isinstance(v, (str, list)):
            return json.dumps(v)
        return repr(v)

    merged = {k: v for k, v in {**card, **fields}.items() if v is not None}
    return "".join(f"{k} = {value(v)}\n" for k, v in merged.items())


def remark_default(
    monkeypatch, tmp_path: Path, name: str, dirname: str = "remarked-cards"
) -> Path:
    """A copy of the current roster with `default = true` moved to `name`, monkeypatched in — the switch the change-deployment skill describes, done to a copy so the shipped files stay untouched."""
    from locus.analysis.model import cards as cards_module

    directory = tmp_path / dirname
    directory.mkdir()
    for path in cards_module.cards_dir().glob("*.toml"):
        body = path.read_text().replace("default = true\n", "")
        if path.stem == name:
            body = f"default = true\n{body}"
        (directory / path.name).write_text(body)
    monkeypatch.setattr(cards_module, "cards_dir", lambda: directory)
    return directory


def claim(
    claim_id,
    kind=ClaimType.OBSERVATION,
    start=None,
    end=None,
    supports=None,
    label=None,
):
    ts = lambda s: TimestampComponents(minutes=0, seconds=s, milliseconds=0)
    return Claim(
        claim_id=claim_id,
        claim_text=f"claim {claim_id}",
        claim_type=kind,
        supporting_claim_ids=supports,
        label=label,
        start_timestamp_components=ts(start) if start is not None else None,
        end_timestamp_components=ts(end) if end is not None else None,
    )


def slice_rows(conn, slice_ids, window_start=None, window_end=None):
    """The window's slice table in window.json's own shape — what the oracle-side suites hand to evaluate/judge, built by the one real implementation."""
    from dataclasses import asdict

    from locus.analysis.window import slice_table

    return [asdict(s) for s in slice_table(conn, slice_ids, window_start, window_end)]


class Verdicts:
    """What the judge's sized batch schema parses to — the one shape both grounding suites script."""

    def __init__(self, evaluations):
        self.evaluations = evaluations


OFFLINE_GRID = 32


def offline_image_tokens(model, width, height):
    """The offline count's price of one image: a token per started grid cell of pixels."""
    return -(-width // OFFLINE_GRID) * -(-height // OFFLINE_GRID)


def offline_processed_size(model, width, height):
    """The offline processor's sizing: each side up to the next whole grid cell."""
    return (
        -(-width // OFFLINE_GRID) * OFFLINE_GRID,
        -(-height // OFFLINE_GRID) * OFFLINE_GRID,
    )


def install_offline_count(monkeypatch):
    """Count requests without mlx or a model's files. What ships is the server's own count (mlx/count.py), proven against the live server in model_server_tests; here a request costs one token per word of its text, its tool declarations included, plus offline_image_tokens for each image at the size it is sent at, sized on an OFFLINE_GRID-pixel grid — so a suite's expected counts are its own arithmetic."""
    import json

    from locus.analysis.mlx import count
    from PIL import Image

    def prompt_tokens(request):
        tools = request.get("tools")
        words, sizes = len(json.dumps(tools).split()) if tools else 0, []
        for message in request["messages"]:
            content = message.get("content") or ""
            if isinstance(content, str):
                words += len(content.split())
                continue
            for part in content:
                if part["type"] == "text":
                    words += len(part["text"].split())
                else:
                    with Image.open(part["image_url"]["url"]) as image:
                        sizes.append(image.size)
        return words + sum(offline_image_tokens(None, *size) for size in sizes)

    monkeypatch.setattr(count, "prompt_tokens", prompt_tokens)
    monkeypatch.setattr(count, "image_tokens", offline_image_tokens)
    monkeypatch.setattr(count, "grid", lambda model: OFFLINE_GRID)
    monkeypatch.setattr(count, "processed_size", offline_processed_size)


class ScriptedConversation(Conversation):
    """A Conversation whose replies are pre-scripted. Records what it was asked
    per call (tools offered, response schema), every image, and tool
    results — so a test can assert on the real wire shape. `parts` keeps
    everything in the order it was added, which is what a test of composition
    asserts on; `texts`/`images`/`tool_results` are views of it.

    Every image costs one token and the context holds `room` of them, so a test
    can drive the engine's serve-while-it-fits boundary with small numbers."""

    def __init__(self, responses=(), system_prompt="", room=1_000_000, record_dir=None):
        super().__init__(record_dir)
        self.system_prompt = system_prompt
        self.responses = list(responses)
        self.room = room
        self.parts = []
        self.texts = []
        self.images = []
        self.image_pushed = []
        self.tool_results = []
        self.calls = []

    def _add_user_text(self, text):
        self.parts.append(("text", text))
        self.texts.append(text)

    def _add_user_image(self, image_path, pushed):
        self.parts.append(("image", str(image_path)))
        self.images.append(str(image_path))
        self.image_pushed.append(pushed)
        return f"sent://{image_path}"

    def image_tokens(self, image_path):
        return 1

    def screenshot_size(self, width, height, *, pushed):
        return width, height

    def context_remaining(self, appending=()):
        from locus.analysis.model.protocol import tool_parts

        pending = sum(1 for part in appending if part[0] == "image") + sum(
            1
            for part in appending
            if part[0] == "tool"
            for kind, _ in tool_parts(part[2])
            if kind == "image"
        )
        return self.room - len(self.images) - pending

    def _add_tool_result(self, call_id, parts):
        """A reply that is text alone is kept as its string; one with images keeps its parts, and its images count against the room like any other."""
        content = parts[0][1] if [kind for kind, _ in parts] == ["text"] else parts
        self.parts.append(("tool", call_id, content))
        self.tool_results.append((call_id, content))
        sent = []
        for kind, value in parts:
            if kind == "image":
                self.images.append(str(value))
                self.image_pushed.append(False)
                sent.append(f"sent://{value}")
        return sent

    def _get_response(self, *, response_schema=None, tools=None):
        self.calls.append(
            {
                "tools": [t["name"] for t in tools] if tools else None,
                "schema": getattr(response_schema, "__name__", response_schema),
            }
        )
        return self.responses.pop(0)

    @property
    def execution_mode(self):
        return "scripted"


def horizon_at(root: Path) -> None:
    """A retention horizon declared under a test deployment root — every load and doctor holds the db to one. The suites' recordings are stamped at a fixed moment in the past, so the horizon declared here is the one that reaches them; a test of the horizon itself overwrites it."""
    from _support import T0
    from locus.evidence.retention import CONFIG_FILE

    recorded = datetime.fromtimestamp(T0 / 1000, UTC).date()
    reach = (datetime.now(UTC).date() - recorded).days + 1
    (root / "store").mkdir(exist_ok=True)
    (root / CONFIG_FILE).write_text(f"retention_days = {reach}\n")


def row(ts, kind, **kw):
    from locus.evidence.hydrate import pack_raw

    base = {
        "id": ts,
        "timestamp": ts,
        "type_str": kind,
        "url": None,
        "tag": None,
        "class": None,
        "text": None,
        "x": None,
        "y": None,
        "input": None,
        "hidden": None,
        "extra": None,
        "md": None,
        "diff": None,
        "raw_json": pack_raw("{}"),
        "user_id": None,
        "device": None,
        "os": None,
        "browser": None,
    }
    base.update(kw)
    return base


def paid_conversation(tmp_path, replies, wire_log=None):
    from types import SimpleNamespace

    from locus.analysis.model.gemini import GeminiConversation

    conversation = GeminiConversation(
        "sys",
        card=gemini_card(gemini_name()),
        cache_path=tmp_path / "cache.db",
        record_dir=tmp_path / "payloads",
    )

    def create(**kwargs):
        if wire_log is not None:
            wire_log.append(kwargs)
        return replies.pop(0)

    conversation.client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    return conversation


@pytest.fixture(autouse=True)
def gemini_key(monkeypatch):
    """The Gemini fakes never reach the wire, but the SDK client refuses to construct keyless."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-not-used")


@pytest.fixture(autouse=True)
def shipped_card_roster(monkeypatch):
    """Tests chdir off the working tree freely, and the card declarations resolve from the deployment root at cwd — pin them to the repo's shipped ones so a moved cwd never strands a card lookup, and a working tree that is no deployment root, a git worktree's, still reads its own.
    A test of the declarations themselves overrides with its own roster (card_roster)."""
    from locus.analysis.model import cards

    monkeypatch.setattr(cards, "cards_dir", lambda: REPO / "config" / "cards")


# Python that has the process that runs it take {deployment!r} for the deployment its code is in,
# with every file of the server's under it, and {lock!r} for the account's lock. A test's processes
# run it first: the lock is found from the user's account and the deployment from Locus's own
# source, which no environment a test sets can move.
RELOCATING = """
from pathlib import Path as _Path
from locus.analysis.mlx import paths as _paths
_paths.deployment = lambda: _Path({deployment!r})
_paths.LOCK = _Path({lock!r})
"""


def relocating(deployment: Path, lock: Path) -> str:
    return RELOCATING.format(deployment=str(deployment), lock=str(lock))


@pytest.fixture(autouse=True)
def no_local_server(monkeypatch, tmp_path_factory):
    """No test starts a local server, asks whether one is up, or touches the server's files: a run or a call on a local card finds it up and says nothing of it, and the server's files and the lock are in a directory of the test's own. test_lifecycle.py starts stand-ins, in processes of their own."""
    from locus.analysis.mlx import lifecycle, paths

    directory = tmp_path_factory.mktemp("mlx-server")
    monkeypatch.setattr(paths, "deployment", lambda: directory / "deployment")
    monkeypatch.setattr(paths, "LOCK", directory / "lock")
    monkeypatch.setattr(lifecycle, "up", lambda: None)
    monkeypatch.setattr(lifecycle, "still_up", lambda: None)
    monkeypatch.setattr(lifecycle, "remind_at_exit", lambda: None)


@pytest.fixture(autouse=True)
def spend_isolation(tmp_path_factory, monkeypatch):
    """Every test runs against its own spend home: the declaration and ledger land in a throwaway root, the price-registry fetch is offline, and the once-per-process verification throttle is reset — so no test writes spend into the real deployment or touches the network. The root starts as a fresh clone does — the repo's shipped spend.toml, byte-identical — and spend tests overwrite that declaration and seed the ledger as they need."""
    from locus.analysis import spend

    root = tmp_path_factory.mktemp("spend_root")
    (root / "config").mkdir()
    (root / "config" / "spend.toml").write_text(
        (REPO / "config" / "spend.toml").read_text()
    )
    monkeypatch.setattr(spend, "_root", lambda: root)
    monkeypatch.setattr(spend, "_memo_path", lambda: root / "price_registry_memo.json")

    def offline():
        raise OSError("network disabled under test")

    monkeypatch.setattr(spend, "_fetch_registry", offline)
    monkeypatch.setattr(spend, "_VERIFIED", set())
    return root
