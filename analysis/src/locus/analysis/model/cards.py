"""Model cards — caller-side model facts, nothing else.

The roster is `config/cards/` under the deployment root: one TOML file per card, the file's stem the card's name — the deployment's name for the model, the name `locus analyze --model` and the spend ledger speak.
Every card declares `model`, the id its client speaks to the backend — the repo or local directory an openai-compatible server loads (a relative directory is the deployment root's), the model a Gemini call addresses — and no two cards declare it alike: a card is 1:1 with its model, held by refusal at load, which is what lets a card's name stand for its model everywhere.
Which card a bare invocation runs on is the one marked `default = true`. More than one marked card refuses at load; none marked refuses only at the moment something asks for the default.

What a valid card is lives in the card types below, one per client: LocalCard for an OpenAI-compatible server, GeminiCard for Gemini's own API. Each declares every field its client's cards carry, what a valid value is, and the rules that tie fields together; any other key is refused, since nothing would read it. `_cards` is the one place card files are read, and it turns every file into its card type before any reader sees it, so a card wrong in any way knowable from the card alone refuses every read, naming its file, and no reader checks a card fact again. A new fact about a card is a field on its type. One check needs the model's files and runs where they are read: a local card's image_tokens against what the model's processor encodes (mlx/count.py).

Every card names the client that speaks to it in `conversation`, which picks its card type when the file is read; factory.py builds the client from that type. The card's name is a label.

Every entry, either client, declares two composition facts: context_tokens (the model's native context — max_position_embeddings, no RoPE scaling) and headroom, the fraction of it one call's model-payload may claim.
Headroom is the whole reserve.
What follows turn 1 — the model's reasoning and answers, the screenshots they pull, a citation repair — cannot be counted before the model has spoken, so it is not counted; a share of the context is left free for it (and for the card's output ceiling, which every turn's room counts as spent), and every turn after the first is measured exactly, at the wire, against what is actually left.
The share is a round number wide enough for what ordinary runs do after turn 1, repair included.

An openai-compatible card additionally is the caller's complete statement of generation intent: the repo to request and its sampling regime (the model vendor's published recommendations for thinking, the one mode the bundled server runs).
Config is a client-side notion only: every value is sent explicitly on every request, so the persisted payload is the full record of what was asked for.
The server is upstream mlx-vlm behind an operational layer; it holds no opinion of ours. max_tokens caps total generation, thinking included, so it sits above thinking_budget, and is sized from measurement: thinking_budget plus 8192 of visible output — every visible output measured in operation (answers, verdict batches up to 29 claims, claim-extraction JSON) sits under ~2.5k tokens, so 8192 is ~3x the observed maximum.
Resize from new measurements, never by feel.

An openai-compatible card also declares its `family`, `image_tokens`, and `base_url`.
The bundled server bounds its memory with patches bound to each supported family's modules (Qwen's in mlx/fused_attention.py and mlx/image_features.py, Gemma 4's in mlx/gemma4.py), so a model outside those families would be served without those bounds, and the count's per-image shortcut has been judged on those families' processors alone (mlx/count.py JUDGED_PROCESSORS); `family` states the card's membership, one of Family.
`image_tokens` is a table keyed by an analysis's two kinds of screenshot, `activity_screenshots` (the pushed set) and `pulled_screenshots` (the served pulls). Each value is the token count of one screenshot of that kind at any viewport: the renderer draws the screenshot at the largest size on the model's grid whose cost in the server's count fits the value (budget.image_geometry). Pricing counts the window's screenshots at the activity value, so how much a window holds follows the card.
An openai-compatible card whose model thinks inside other markers than upstream's `<think>` and `</think>` declares them as `thinking_markers = [start, end]`: the bundled server's thinking budget and thinking-aware grammar match those tokens (mlx/serve.py serving_env).
An openai-compatible card may also declare `chat_template_kwargs`, a table of options to the model's chat template, sent verbatim on every request in the field of that name, the one vLLM and SGLang take; the bundled server hands it to the template (mlx/chat_turns.py).
`base_url` is the OpenAI-compatible endpoint the backend dials, an http URL with an explicit host and port (the bundled server speaks plain http) — and the one home for that address: the bundled mlx server derives its bind host/port from the same field at boot, so analysis and the server cannot drift. A machine runs one local server, holding one model at a time, so every local card's base_url names the same host and port, and a roster whose local cards name two refuses.
Gemini cards carry none of these: their image dial is `media_resolution`, the same table keyed by the same two kinds, mapping each to the tier it rides (screenshot_tier says what a kind left out rides) — flat-priced per image within a tier, with the choosing rationale beside the dial in the card file.

A `pricing` block — per-token prices in USD per million tokens (fresh input, cached input, output; thinking bills at the output rate) — is what declares a card's calls billed, the same way `conversation` declares its client: a card with prices has every generation call spend-governed (walled and ledgered, spend.py) at exactly those rates, and a card without them is free.
Every Gemini card declares the block, because its wire always bills.
The shipped openai-compatible cards declare none: a call to the bundled server spends nothing real.

Sampling is the declared boundary: a card may only carry sampling fields the bundled server verifiably honors end to end.
Upstream's batched sampler implements temperature/top_p/top_k (min_p is accepted at the wire and dropped before the draw) — verified at mlx-vlm 0.8.1 (https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.1/mlx_vlm/server/generation.py: _make_sampler builds _PositionedTargetSampler from temperature/top_p/top_k/seed; a request setting top_n_sigma, p_less or typical_p gets another sampler, which no card claims); presence_penalty runs as a logit processor over the tokens the request has generated, the bundled server's own (mlx/presence_penalty.py).
Extend Sampling only after verifying the engine honors the new field at the draw.
"""

import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, get_args
from urllib.parse import urlparse

from locus.evidence.refusal import Refused
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
    with_config,
)

CARDS_DIR = "cards"

IMAGE_KINDS = ("activity_screenshots", "pulled_screenshots")

# Every card value is what its TOML file states: no unknown keys, no infinities, and no conversion
# between types but the one strict mode allows, a whole number where a float is declared.
_DECLARED = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

Tokens = Annotated[int, Field(gt=0)]
Word = Annotated[str, Field(min_length=1)]
Price = Annotated[float, Field(ge=0)]
Family = Literal["qwen3", "gemma4"]


class Pricing(TypedDict):
    """Prices in USD per million tokens; thinking bills at the output rate."""

    __pydantic_config__ = _DECLARED
    input_per_mtok: Price
    cached_input_per_mtok: Price
    output_per_mtok: Price


# What a pricing block holds, as a refusal states it.
_PRICES = f"USD per million tokens for {', '.join(Pricing.__annotations__)}, from the model's pricing page"


class Sampling(TypedDict, total=False):
    """The sampling fields the bundled server honors at the draw."""

    __pydantic_config__ = _DECLARED
    temperature: Annotated[float, Field(ge=0)]  # 0 draws greedily
    top_p: Annotated[float, Field(ge=0, le=1)]
    top_k: Annotated[int, Field(ge=0)]
    presence_penalty: float


# One screenshot's token count for each kind of screenshot, every kind declared.
ImageTokens = with_config(_DECLARED)(
    TypedDict("ImageTokens", dict.fromkeys(IMAGE_KINDS, Tokens))
)


def _literal_values(union) -> tuple[str, ...]:
    """The string literals of an SDK open-union type (Union[Literal[...], UnrecognizedStr]) — read from the installed SDK rather than hand-typed, so a value the API adds or drops is never silently wrong."""
    for arg in get_args(union):
        values = get_args(arg)
        if values and all(isinstance(v, str) for v in values):
            return values
    raise TypeError(f"no string literals found in {union!r}")


def media_resolutions() -> tuple[str, ...]:
    """The settable per-image resolution tiers of Gemini's API, derived from the installed SDK."""
    from google.genai import interactions

    return _literal_values(interactions.MediaResolution)


def _tier(tier: str) -> str:
    if tier not in media_resolutions():
        raise ValueError(f"a tier is one of {media_resolutions()}")
    return tier


Tier = Annotated[str, AfterValidator(_tier)]


# The tier each kind of screenshot rides, any kind left out (screenshot_tier says what it rides then).
MediaResolution = with_config(_DECLARED)(
    TypedDict("MediaResolution", dict.fromkeys(IMAGE_KINDS, Tier), total=False)
)
_TIER_TABLE = TypeAdapter(MediaResolution)


def tier_table(table: dict) -> MediaResolution:
    """A tier table from outside any card — the one an analysis's record says its screenshots rode — checked by the same rule as a card's, or a ValueError naming what is wrong."""
    try:
        return _TIER_TABLE.validate_python(table)
    except ValidationError as invalid:
        faults = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'the table'}: "
            f"{error['msg'].removeprefix('Value error, ')}"
            for error in invalid.errors()
        )
        raise ValueError(
            f"media_resolution {table!r} is not a tier table — {faults}; the kinds are "
            f"{list(IMAGE_KINDS)}, each mapped to one of {media_resolutions()}"
        ) from None


def screenshot_tier(table: MediaResolution, *, pushed: bool) -> str | None:
    """The tier a screenshot rides under a tier table: a pulled one at pulled_screenshots; a pushed one at activity_screenshots, or at pulled_screenshots when the table names no activity tier; None — the API's own default tier — when the table names neither."""
    if pushed and "activity_screenshots" in table:
        return table["activity_screenshots"]
    return table.get("pulled_screenshots")


def _endpoint(url: str) -> str:
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        parsed, port = None, None
    if parsed is None or parsed.scheme != "http" or not parsed.hostname or not port:
        raise ValueError(
            "an absolute http URL with an explicit host and port (http://host:port/...): "
            "the bundled server speaks plain http, and analysis and the server agree on "
            "one endpoint"
        )
    return url


class _Card(BaseModel):
    """What every card declares, whichever client it names."""

    model_config = _DECLARED | ConfigDict(frozen=True)

    name: str = Field(
        description="the card's name: its file's stem, never declared in the file"
    )
    model: Word = Field(
        description="the model its client speaks to the backend; the filename is a label and never stands in for it"
    )
    default: bool = Field(
        False, description="`default = true` marks the card a bare invocation runs on"
    )
    context_tokens: Tokens = Field(description="the model's context size in tokens")
    headroom: Annotated[float, Field(gt=0, le=1)] = Field(
        description="the fraction of its context one call's model-payload may claim"
    )
    pricing: Pricing | None = Field(
        None,
        description=f"{_PRICES}; a card declaring them is billed",
    )

    @model_validator(mode="before")
    @classmethod
    def _named_by_its_file(cls, data: Any, info: ValidationInfo) -> Any:
        if not info.context or "name" not in info.context:
            raise TypeError("a card is built from its file: card_from(name, declared)")
        if isinstance(data, dict):
            if "name" in data:
                raise ValueError(
                    "`name` is the card's file's stem and never declared in it"
                )
            data = {**data, "name": info.context["name"]}
        return data

    @property
    def output_ceiling(self) -> int:
        raise NotImplementedError

    @model_validator(mode="after")
    def _room_for_the_reply(self):
        claimed = int(self.context_tokens * self.headroom)
        if claimed + self.output_ceiling > self.context_tokens:
            raise ValueError(
                f"headroom {self.headroom} lets turn 1 claim {claimed} of the "
                f"{self.context_tokens}-token context, leaving less than the "
                f"{self.output_ceiling}-token output ceiling — lower headroom or the ceiling"
            )
        return self


class LocalCard(_Card):
    """A card for an OpenAI-compatible server — the bundled mlx server at `base_url`."""

    conversation: Literal["openai-compatible"]
    max_tokens: Tokens = Field(
        description="the cap on one reply's generation, thinking included"
    )
    thinking_budget: Tokens = Field(
        description="the tokens a reply may think before it answers"
    )
    sampling: Sampling = Field(
        description="the generation config sent on every request, only fields the bundled server honors at the draw (Sampling in cards.py)"
    )
    family: Family = Field(
        description="the model's family: the bundled server's memory bounds patch only these families' modules, and the count's per-image shortcut is judged on their processors alone"
    )
    image_tokens: ImageTokens = Field(
        description="the per-image token value each kind of screenshot is drawn and priced at"
    )
    base_url: Annotated[str, AfterValidator(_endpoint)] = Field(
        description="the endpoint the local backend dials and the bundled server binds"
    )
    thinking_markers: (
        Annotated[list[Word], Field(min_length=2, max_length=2)] | None
    ) = Field(None, description="the model's [start, end] thinking tokens")
    chat_template_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="options to the model's chat template, sent as the request's chat_template_kwargs",
    )

    @field_validator("model")
    @classmethod
    def _resolved(cls, model: str) -> str:
        return local_model(model)

    @property
    def output_ceiling(self) -> int:
        return self.max_tokens

    @property
    def bind(self) -> tuple[str, int]:
        """The host and port of base_url: where analysis dials the local server and where the server listens."""
        parsed = urlparse(self.base_url)
        return parsed.hostname, parsed.port

    @model_validator(mode="after")
    def _room_to_answer(self):
        if self.thinking_budget >= self.max_tokens:
            raise ValueError(
                f"thinking_budget {self.thinking_budget} leaves no room for an answer under "
                f"max_tokens {self.max_tokens}, which caps thinking and answer together"
            )
        return self


class GeminiCard(_Card):
    """A card for Gemini's own API."""

    conversation: Literal["gemini"]
    max_output_tokens: Tokens = Field(
        description="the combined thinking and output ceiling of one request"
    )
    thinking_levels: Annotated[list[Word], Field(min_length=1)] = Field(
        description="the reasoning levels its model accepts, lowest first, from the model page"
    )
    thinking_level: Word | None = Field(
        None, description="the reasoning level it runs at, one of thinking_levels"
    )
    media_resolution: MediaResolution = Field(
        default_factory=dict,
        description="the tier each kind of screenshot rides",
    )
    pricing: Pricing = Field(
        description=f"{_PRICES} — a Gemini call always bills, and spend cannot be accounted without them"
    )

    @property
    def output_ceiling(self) -> int:
        return self.max_output_tokens

    @model_validator(mode="after")
    def _level_among_levels(self):
        if (
            self.thinking_level is not None
            and self.thinking_level not in self.thinking_levels
        ):
            raise ValueError(
                f"thinking_level {self.thinking_level!r} is not among its thinking_levels {self.thinking_levels}"
            )
        return self


Card = LocalCard | GeminiCard
_CARD = TypeAdapter(Annotated[Card, Field(discriminator="conversation")])


def cards_dir() -> Path:
    """The deployment's card roster: config/cards/ under the deployment root, one TOML file per card, the file's stem the card's name. Resolved fresh so an edit takes effect on the next lookup."""
    from locus.evidence.deployment import CONFIG_DIR, deployment_root

    return deployment_root() / CONFIG_DIR / CARDS_DIR


def local_model(model: str) -> str:
    """The model an openai-compatible card names, as every reader takes it — the server loads it, the count reads it, the wire and the record carry it: a Hub repo id, or a local directory. A relative path is the deployment's, so it resolves against the deployment root the roster lives in (the roster's own, so a card and the directory it names always come from one deployment), whatever the working directory; the test is upstream's own (utils.get_model_path) — a path that exists is local, anything else is a repo id."""
    root = cards_dir().parent.parent
    path = Path(model)
    if not path.is_absolute() and (root / path).exists():
        return str(root / path)
    return model


def card_file(name: str) -> Path:
    """The file that declares the card `name`."""
    return cards_dir() / f"{name}.toml"


def _fault(error: dict) -> str:
    """One validation error as a line of the refusal: the field, what is wrong, what was declared, and what the field is."""
    loc = list(error["loc"])
    message = error["msg"].removeprefix("Value error, ")
    types = {
        get_args(card_type.model_fields["conversation"].annotation)[0]: card_type
        for card_type in get_args(Card)
    }
    if not loc:
        declared = (
            error["input"].get("conversation")
            if isinstance(error["input"], dict)
            else None
        )
        return (
            f"conversation: {'not declared' if declared is None else f'declares {declared!r}'}"
            f" — every card names the client that speaks to it, one of {sorted(types)}"
        )
    card_type = types[loc.pop(0)]
    if not loc:
        return f"the card: {message}"
    line = f"{'.'.join(str(part) for part in loc)}: {message}"
    if error["type"] != "missing":
        line += f" (declared {error['input']!r})"
    info = card_type.model_fields.get(str(loc[0]))
    if info is not None and info.description:
        line += f" — {info.description}"
    return line


def card_from(name: str, declared: dict) -> Card:
    """The card `name` from what its file declares, or a refusal naming the file and every fault in it."""
    try:
        return _CARD.validate_python(declared, context={"name": name})
    except ValidationError as invalid:
        faults = "\n".join(f"  {_fault(error)}" for error in invalid.errors())
        raise Refused(
            f"card {name!r} in {card_file(name)} is not a valid card:\n{faults}"
        ) from None


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as unreadable:
        raise Refused(
            f"{path} does not parse as TOML ({unreadable}) — fix the file"
        ) from None


def _cards() -> dict[str, Card]:
    """Every card the roster declares, read fresh: the files are the truth, so an edit takes effect on the next lookup. Every file becomes its card type here (card_from). The cross-card invariants hold here too: no two cards declare the same model, at most one is marked `default`, and every openai-compatible card names the same host and port (LocalCard.bind)."""
    directory = cards_dir()
    if not directory.is_dir():
        raise Refused(
            f"no {directory}: the card roster ships with the repo, one "
            f"<card>.toml per model — restore it"
        )
    cards = {
        path.stem: card_from(path.stem, _read(path))
        for path in sorted(directory.glob("*.toml"))
    }
    by_model: dict[str, list[str]] = {}
    for name, card in cards.items():
        by_model.setdefault(card.model, []).append(name)
    duplicated = {m: names for m, names in by_model.items() if len(names) > 1}
    if duplicated:
        raise Refused(
            f"two cards declare the same model in {directory} — a card is 1:1 "
            f"with its model; keep one card per model: {duplicated}"
        )
    marked = sorted(name for name, card in cards.items() if card.default)
    if len(marked) > 1:
        raise Refused(
            f"{len(marked)} cards declare `default = true` in {directory} "
            f"({marked}) — exactly one card may be the default; unmark the rest"
        )
    binds = {
        name: f"{card.bind[0]}:{card.bind[1]}"
        for name, card in cards.items()
        if isinstance(card, LocalCard)
    }
    if len(set(binds.values())) > 1:
        raise Refused(
            f"the openai-compatible cards in {directory} name different hosts or ports "
            f"in their base_url ({binds}) — a machine runs one local server, holding one "
            f"model at a time, so every local card names the one address it listens on; "
            f"give them all the same host and port"
        )
    return cards


def declared_models() -> list[str]:
    """Every model the deployment declares — the full roster, every client."""
    return sorted(_cards())


def cards_of(card_type: type[Card]) -> list[str]:
    """The declared cards of one card type — LocalCard or GeminiCard — in declaration order."""
    return [name for name, card in _cards().items() if isinstance(card, card_type)]


def default_card() -> str:
    """The card an invocation runs on when it names none: the roster card marked `default = true`.
    Which card that is lives on the card itself and nowhere else — presence in the roster never picks one, more than one marked card already refused at load, and a roster with none marked refuses here, at the moment something actually asks for the default."""
    cards = _cards()
    marked = [name for name, card in cards.items() if card.default]
    if not marked:
        raise Refused(
            f"no card declares `default = true` in {cards_dir()} — mark "
            f"exactly one of {sorted(cards)} as the default, or name a model "
            f"per analysis (`--model`, or price's `model`)"
        )
    return marked[0]


def declared_card(name: str) -> Card:
    """The card `name`, either client — the one lookup an undeclared model fails through, loud and naming the roster."""
    cards = _cards()
    if name not in cards:
        raise Refused(
            f"no card declares model {name!r} — a model is named by its card's name, one <name>.toml per model in {cards_dir()}; declared models: {sorted(cards)}"
        )
    return cards[name]


def model_id(name: str) -> str:
    """The `model` a card declares — the id its client speaks to the backend: the repo an openai-compatible server loads, the model a Gemini call addresses. The card's name is the deployment's label for it and never rides the wire."""
    return declared_card(name).model


def declared_pricing(name: str) -> Pricing | None:
    """The per-token price block a card declares — USD per million tokens for fresh input, cached input, and output (thinking bills at the output rate) — or None when it declares none, which is the declaration that its calls are free. Every Gemini card declares one."""
    return declared_card(name).pricing


def gemini_card(name: str) -> GeminiCard:
    """The Gemini card `name`."""
    card = declared_card(name)
    if not isinstance(card, GeminiCard):
        raise Refused(
            f"{name!r} is not a Gemini card — it names conversation "
            f"{card.conversation!r}; Gemini cards: {cards_of(GeminiCard)}"
        )
    return card


def local_card(name: str) -> LocalCard:
    """The openai-compatible card `name` — its `name` the deployment's name for the model, which is what a ledger entry and a --model flag speak, where `model` is the repo the server loads."""
    card = declared_card(name)
    if not isinstance(card, LocalCard):
        raise Refused(
            f"{name!r} is not an openai-compatible card — it names "
            f"conversation {card.conversation!r}; openai-compatible cards: "
            f"{cards_of(LocalCard)}"
        )
    return card
