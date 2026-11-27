"""Live integration: the running server, real inference, images that must be apprehended — not merely received.

Three levels of proof: reception (prompt_tokens reflect vision tokens), tokenization (accounting stays stable across cache hits), and semantics (the model states visual facts — counts, colors, positions — that exist only in pixels).

Requires the server (uv run locus-mlx-serve <card name>) on the card's endpoint; every test skips when it isn't there. Fixtures are drawn with PIL at test time — nothing binary is committed.

Contract notes for the upstream server: thinking arrives as `reasoning` (not `reasoning_content`); rich per-request stats live in `timings`, not usage extensions; images travel as plain absolute paths (upstream does not parse file:// for images); structured output is llguidance via response_format json_schema.
"""

import json
from pathlib import Path

import pytest
import requests
from locus.analysis.mlx.chat import loaded_model
from locus.analysis.mlx.serve import sole_bind
from PIL import Image, ImageDraw

_host, _port = sole_bind()
SERVER = f"http://{_host}:{_port}"
CHAT = f"{SERVER}/v1/chat/completions"
TIMEOUT = 900

COLORS = {
    "red": (220, 30, 30),
    "green": (30, 160, 60),
    "blue": (40, 70, 220),
    "yellow": (230, 210, 40),
    "purple": (140, 60, 180),
    "orange": (240, 140, 30),
}

# What an image renders as in the prompt the server records, by card family: the chat template's
# own placeholder, which the processor expands to the image's tokens.
IMAGE_IN_PROMPT = {
    "qwen3": "<|vision_start|><|image_pad|><|vision_end|>",
    "gemma4": "<|image|>",
}


def family(card: str) -> str:
    from locus.analysis.model.cards import local_card

    return local_card(card).family


def chat(
    messages,
    *,
    schema=None,
    enable_thinking=True,
    max_tokens=4096,
    stream=False,
):
    body = {
        "model": loaded_model(SERVER),
        "messages": messages,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema},
        }
    response = requests.post(CHAT, json=body, timeout=TIMEOUT, stream=stream)
    response.raise_for_status()
    return response


def last_rendered_prompt() -> str:
    """The rendering the server recorded for the last request it took — read from this clone, where the server under test was booted. The record is the latest request's, so a test reading it is marked reads_rendering, which keeps the suite's other requests out until it is done (conftest); a request from outside the suite in between still overwrites it."""
    from contextlib import chdir

    from locus.analysis.mlx.paths import rendered_prompt

    with chdir(Path(__file__).resolve().parents[2]):
        return rendered_prompt().read_text()


def image_part(path):
    return {"type": "image_url", "image_url": {"url": str(path)}}


def smiley_image(tmp_path, count=4, color="red"):
    img = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(img)
    for i in range(count):
        x = 30 + i * 95
        draw.ellipse([x, 60, x + 70, 130], fill=COLORS[color])
        draw.ellipse([x + 18, 80, x + 28, 90], fill="black")
        draw.ellipse([x + 42, 80, x + 52, 90], fill="black")
        draw.arc([x + 15, 90, x + 55, 120], 20, 160, fill="black", width=4)
    path = tmp_path / "smileys.png"
    img.save(path)
    return path


def color_card(tmp_path, index, color):
    img = Image.new("RGB", (320, 240), COLORS[color])
    path = tmp_path / f"card_{index}.png"
    img.save(path)
    return path


def test_text_only_thinking_split():
    response = chat(
        [
            {"role": "user", "content": "What is 17 * 23? Answer with the number."},
        ]
    ).json()
    message = response["choices"][0]["message"]
    assert "391" in message["content"]
    assert message.get("reasoning"), "thinking enabled but no reasoning returned"
    usage = response["usage"]
    assert usage["completion_tokens"] > 0
    assert usage["prompt_tokens"] > 0


def test_image_counting_and_color_via_schema(tmp_path):
    from locus.analysis.mlx.count import image_tokens

    path = smiley_image(tmp_path, count=4, color="red")
    schema = {
        "type": "object",
        "properties": {
            "object_count": {"type": "integer"},
            "object_color": {"type": "string", "enum": list(COLORS)},
        },
        "required": ["object_count", "object_color"],
    }
    question = {
        "type": "text",
        "text": "How many smiley faces are in this image and what color are they? Respond with JSON.",
    }
    text_only_tokens = chat(
        [{"role": "user", "content": [question]}], schema=schema, max_tokens=1
    ).json()["usage"]["prompt_tokens"]
    response = chat(
        [{"role": "user", "content": [image_part(path), question]}],
        schema=schema,
    ).json()

    message = response["choices"][0]["message"]
    parsed = json.loads(message["content"])
    assert parsed["object_count"] == 4, f"model saw {parsed['object_count']} smileys"
    assert parsed["object_color"] == "red"
    assert response["usage"]["prompt_tokens"] - text_only_tokens == image_tokens(
        loaded_model(SERVER), 400, 200
    ), "prompt_tokens do not reflect the image's tokens — image not received"


@pytest.mark.reads_rendering
def test_interleaved_order_survives_many_images(tmp_path, served_card):
    """12 solid-color cards interleaved with their index labels, and the model must report the color at one specific position. Passes only if interleaving and order preserve image identity through the vision tower."""
    sequence = [
        "red",
        "green",
        "blue",
        "yellow",
        "purple",
        "orange",
        "blue",
        "red",
        "yellow",
        "green",
        "purple",
        "red",
    ]
    parts = []
    for i, color in enumerate(sequence, start=1):
        parts.append({"type": "text", "text": f"Image {i}:"})
        parts.append(image_part(color_card(tmp_path, i, color)))
    parts.append(
        {
            "type": "text",
            "text": "Each image above is a solid color card and is "
            "preceded by its number. What is the color of "
            "Image 5? Respond with JSON.",
        }
    )
    schema = {
        "type": "object",
        "properties": {"color": {"type": "string", "enum": list(COLORS)}},
        "required": ["color"],
    }
    response = chat([{"role": "user", "content": parts}], schema=schema).json()

    parsed = json.loads(response["choices"][0]["message"]["content"])
    assert parsed["color"] == sequence[4], (
        f"asked for image 5 ({sequence[4]}), model said {parsed['color']} — interleaving scrambled image identity"
    )

    # The wire half, mechanical: the server records each request's rendered prompt
    # (serve.py install_prompt_recording), and this request's labels must sit exactly where the
    # message put them — each "Image N:" immediately before its own vision block, the question
    # after the last. The semantic assert above cannot prove placement (ordinal matching answers
    # it even from a collapsed rendering); this reads the rendering itself.
    rendered = last_rendered_prompt()
    segments = rendered.split(IMAGE_IN_PROMPT[family(served_card)])
    assert len(segments) == len(sequence) + 1, (
        f"expected {len(sequence)} vision blocks in the rendered prompt, found {len(segments) - 1}"
    )
    assert segments[0].endswith("Image 1:"), segments[0][-40:]
    for i in range(2, len(sequence) + 1):
        assert segments[i - 1] == f"Image {i}:", (
            f"between vision blocks {i - 1} and {i} the rendering carries "
            f"{segments[i - 1]!r}, not the label the message put there"
        )
    assert segments[-1].startswith("Each image above"), segments[-1][:40]


def test_followup_turn_uses_prior_answer(tmp_path):
    """A follow-up referencing the prior answer works."""
    path = smiley_image(tmp_path, count=3, color="blue")
    first = chat(
        [
            {
                "role": "user",
                "content": [
                    image_part(path),
                    {"type": "text", "text": "How many smiley faces? Just the number."},
                ],
            },
        ]
    ).json()["choices"][0]["message"]
    assert "3" in first["content"]

    second = chat(
        [
            {
                "role": "user",
                "content": [
                    image_part(path),
                    {"type": "text", "text": "How many smiley faces? Just the number."},
                ],
            },
            {
                "role": "assistant",
                "content": first["content"],
                "reasoning": first.get("reasoning"),
            },
            {
                "role": "user",
                "content": "Now double that count and answer with just the number.",
            },
        ]
    ).json()["choices"][0]["message"]
    assert "6" in second["content"]


def test_streaming_emits_reasoning_then_content_then_usage():
    deltas = {"reasoning": "", "content": ""}
    usage = None
    with chat(
        [{"role": "user", "content": "Name three primary colors, comma-separated."}],
        stream=True,
    ) as response:
        for line in response.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            payload = line[len(b"data: ") :]
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning"):
                    deltas["reasoning"] += delta["reasoning"]
                if delta.get("content"):
                    deltas["content"] += delta["content"]
    assert deltas["reasoning"], "no reasoning deltas streamed"
    assert "red" in deltas["content"].lower()
    assert usage is not None and usage["prompt_tokens"] > 0


def test_prompt_token_accounting_is_stable_across_cache_hits(tmp_path):
    """A repeat of an image request is served from the kept image features (mlx/image_features.py) — reported prompt_tokens must describe the request, not what the server skipped computing for it."""
    path = smiley_image(tmp_path, count=2, color="green")
    messages = [
        {
            "role": "user",
            "content": [
                image_part(path),
                {"type": "text", "text": "Describe this image in one sentence."},
            ],
        }
    ]
    first = chat(messages, max_tokens=256).json()["usage"]
    second = chat(messages, max_tokens=256).json()["usage"]
    assert first["prompt_tokens"] > 0
    assert second["prompt_tokens"] == first["prompt_tokens"], (
        f"prompt_tokens drifted across identical requests: "
        f"{first['prompt_tokens']} → {second['prompt_tokens']} — cache trim "
        f"leaked into accounting"
    )


def test_reads_ui_scale_text_from_screenshot(tmp_path):
    """Images pass the preprocessor at native resolution; this asserts the property that actually matters downstream — UI-scale text in a screenshot-sized image is legible to the model, not just received by it."""
    from PIL import ImageFont

    img = Image.new("RGB", (1280, 800), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=16)
    draw.text(
        (48, 40), "Meridian Coffee", fill="black", font=ImageFont.load_default(size=28)
    )
    draw.text((48, 120), "Huila, Colombia — washed process", fill="black", font=font)
    draw.text((48, 150), "Price: $23 / 250g", fill="black", font=font)
    draw.text((48, 180), "Order code: KX-740", fill="black", font=font)
    path = tmp_path / "screenshot.png"
    img.save(path)

    schema = {
        "type": "object",
        "properties": {
            "price_dollars": {"type": "integer"},
            "order_code": {"type": "string"},
        },
        "required": ["price_dollars", "order_code"],
    }
    response = chat(
        [
            {
                "role": "user",
                "content": [
                    image_part(path),
                    {
                        "type": "text",
                        "text": "Read the price in dollars and the order code from this page. Respond with JSON.",
                    },
                ],
            },
        ],
        schema=schema,
    ).json()
    parsed = json.loads(response["choices"][0]["message"]["content"])
    assert parsed["price_dollars"] == 23, f"misread price: {parsed}"
    assert parsed["order_code"].strip().upper() == "KX-740", f"misread code: {parsed}"


def test_generation_speed_floor():
    """The floor is on the server's own decode rate for this request (timings.predicted_per_second), never on client wall clock: the server is shared, so wall time includes unbounded admission-queue and prefill-serialization wait, and a healthy server queued behind a large window would read as crawling. The server admits one request at a time, so nothing shares this request's decode, and a reading below the floor is pathology (compression thrash), not load."""
    response = chat(
        [{"role": "user", "content": "Write one sentence about coffee."}],
        enable_thinking=False,
        max_tokens=128,
    ).json()
    timings = response["timings"]
    assert timings, "the server stopped reporting timings — the stats contract moved"
    assert timings["predicted_per_second"] > 3, (
        f"{timings['predicted_n']} tokens decoded at "
        f"{timings['predicted_per_second']:.1f} tok/s — generation is crawling"
    )


def test_the_in_process_count_is_the_servers_count(tmp_path):
    """Pricing and the pre-send check count with the server's own code in the client's process (mlx/count.py). Over every shape an analysis sends — a system prompt, text interleaved with images of assorted sizes, the tool declaration, an assistant tool call answered by a tool reply carrying a screenshot, an answer and a repair, every turn's thinking replayed under preserve_thinking — the count is the prompt_tokens the server reports."""
    from locus.analysis.mlx.count import prompt_tokens
    from locus.analysis.prompts import request_screenshots_tool

    paths = []
    for i, (size, color) in enumerate(
        [((1280, 800), "red"), ((390, 663), "green"), ((733, 2100), "blue")]
    ):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", size, COLORS[color]).save(path)
        paths.append(path)
    call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "request_screenshots",
            "arguments": json.dumps({"screenshots": [{"timestamp": "00:01.000"}]}),
        },
    }
    body = {
        "model": loaded_model(SERVER),
        "messages": [
            {"role": "system", "content": "You read screenshots."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first:"},
                    image_part(paths[0]),
                    {"type": "text", "text": "second:"},
                    image_part(paths[1]),
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I should look closer.",
                "tool_calls": [call],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {
                        "type": "text",
                        "text": "Rendered 1 screenshot(s).\nscreenshot at 00:01.000:\n",
                    },
                    image_part(paths[2]),
                    {"type": "text", "text": "\nWhat happened?"},
                ],
            },
            {
                "role": "assistant",
                "content": '{"answer": "blue"}',
                "reasoning_content": "The pulled screenshot is blue.",
            },
            {"role": "user", "content": "Repair the citation."},
        ],
        "tools": [{"type": "function", "function": request_screenshots_tool()}],
        "max_tokens": 16,
        "enable_thinking": True,
        "chat_template_kwargs": {"preserve_thinking": True},
    }
    served = requests.post(CHAT, json=body, timeout=TIMEOUT)
    served.raise_for_status()
    assert prompt_tokens(body) == served.json()["usage"]["prompt_tokens"]


def pull_conversation(tmp_path) -> dict:
    """A conversation with a pull in it: a tool-call turn with its thinking, a tool reply carrying a screenshot, an answer with its thinking, and a later user message, under preserve_thinking."""
    path = tmp_path / "pull.png"
    Image.new("RGB", (480, 925), COLORS["blue"]).save(path)
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "request_screenshots", "arguments": "{}"},
    }
    return {
        "model": loaded_model(SERVER),
        "messages": [
            {"role": "system", "content": "You read screenshots."},
            {"role": "user", "content": "What color is the screen?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "REASONING-BEFORE-THE-PULL",
                "tool_calls": [call],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "screenshot at 00:01.000:"},
                    image_part(path),
                    {"type": "text", "text": "What color is the screen?"},
                ],
            },
            {
                "role": "assistant",
                "content": "blue",
                "reasoning_content": "REASONING-OF-THE-ANSWER",
            },
            {"role": "user", "content": "In one word, again?"},
        ],
        "max_tokens": 16,
        "enable_thinking": True,
        "chat_template_kwargs": {"preserve_thinking": True},
    }


def assert_an_unread_option_is_refused(body):
    refused = requests.post(
        CHAT,
        json={**body, "chat_template_kwargs": {"preserve_thinkng": True}},
        timeout=TIMEOUT,
    )
    assert refused.status_code == 400
    assert "never reads" in refused.text


@pytest.mark.family("qwen3")
@pytest.mark.reads_rendering
def test_every_turn_reaches_the_template_as_it_was_sent(tmp_path):
    """The handler's half of chat_turns.py, read off the rendering the server records: a tool reply's screenshot renders inside the reply, every assistant turn's reasoning renders under preserve_thinking, and a template option the template never reads is refused."""
    body = pull_conversation(tmp_path)
    requests.post(CHAT, json=body, timeout=TIMEOUT).raise_for_status()
    rendered = last_rendered_prompt()
    reply = rendered.split("<tool_response>\n", 1)[1].split("\n</tool_response>", 1)[0]
    assert reply == (
        "screenshot at 00:01.000:<|vision_start|><|image_pad|><|vision_end|>"
        "What color is the screen?"
    )
    assert "<think>\nREASONING-BEFORE-THE-PULL\n</think>" in rendered
    assert "<think>\nREASONING-OF-THE-ANSWER\n</think>" in rendered
    assert_an_unread_option_is_refused(body)


@pytest.mark.family("gemma4")
@pytest.mark.reads_rendering
def test_every_turn_reaches_gemmas_template_as_it_was_sent(tmp_path):
    """The handler's half of chat_turns.py under the template gemma4.py serves, read off the rendering the server records: a tool reply's screenshot renders inside the reply block's quoted string where it was sent, and nowhere else; the tool-call turn's thinking renders past the later user message under preserve_thinking, closed right after its last character (gemma4.py's repair); the answer's thinking, a turn before that message without a tool call, is dropped; and a template option the template never reads is refused."""
    body = pull_conversation(tmp_path)
    requests.post(CHAT, json=body, timeout=TIMEOUT).raise_for_status()
    rendered = last_rendered_prompt()
    assert (
        '<|tool_response>response:request_screenshots{value:<|"|>screenshot at '
        '00:01.000:<|image|>What color is the screen?<|"|>}<tool_response|>'
    ) in rendered
    assert rendered.count("<|image|>") == 1
    assert "<|channel>thought\nREASONING-BEFORE-THE-PULL<channel|>" in rendered
    assert "REASONING-OF-THE-ANSWER" not in rendered
    assert_an_unread_option_is_refused(body)


def test_a_conversation_is_served_as_composed_and_never_compacted(served_card):
    """Compaction would serve a conversation the client never composed — its head summarized, its max_tokens clamped to the context left — so a request that asks for it is refused, and one over the context limit is refused rather than compacted to fit."""
    from locus.analysis.model.cards import local_card

    body = {
        "model": loaded_model(SERVER),
        "messages": [{"role": "user", "content": "Say hi."}],
        "max_tokens": 16,
        "enable_thinking": False,
    }
    asked = requests.post(
        CHAT,
        json={
            **body,
            "context_management": [{"type": "compaction", "compact_threshold": 1}],
        },
        timeout=TIMEOUT,
    )
    assert asked.status_code == 400
    assert "never compacts" in asked.text

    over = requests.post(
        CHAT,
        json={
            **body,
            "max_tokens": local_card(served_card).context_tokens,
        },
        timeout=TIMEOUT,
    )
    assert over.status_code == 400
    assert "MAX_KV_SIZE" in over.text

    requests.post(CHAT, json=body, timeout=TIMEOUT).raise_for_status()


def test_the_clients_pre_send_count_is_what_the_server_reports(tmp_path, served_card):
    """The client counts each request as it will send it (OpenAICompatConversation.wire_request), its own replay of the model's reply and thinking included, so before every call the count it refuses by and context_remaining reads is the number the server then reports."""
    from _analysis_support import revised
    from locus.analysis.mlx.count import prompt_tokens
    from locus.analysis.model.cards import local_card
    from locus.analysis.model.openai_compat import OpenAICompatConversation
    from locus.analysis.prompts import request_screenshots_tool

    card = revised(local_card(served_card), max_tokens=256, thinking_budget=128)
    conversation = OpenAICompatConversation(
        "You read screenshots.", card=card, record_dir=tmp_path / "record"
    )
    tools = [request_screenshots_tool()]
    big = tmp_path / "big.png"
    Image.new("RGB", (2560, 1323), COLORS["purple"]).save(big)
    conversation.add_user_text("What color is this?")
    conversation.add_user_image(str(smiley_image(tmp_path, count=1, color="red")))
    conversation.add_user_image(str(big), pushed=True)
    for follow_up in (None, "And in one word, its shape?"):
        if follow_up:
            conversation.add_user_text(follow_up)
        counted = prompt_tokens(conversation.wire_request(tools))
        response = conversation.get_response(label="answer", tools=tools)
        assert counted == response.usage_metadata["prompt_tokens"]
        for call in response.tool_calls:
            conversation.add_tool_result(call.id, "no screenshots in this test")
        assert (
            conversation.context_remaining()
            == card.context_tokens
            - card.max_tokens
            - prompt_tokens(conversation.wire_request(tools))
        )
