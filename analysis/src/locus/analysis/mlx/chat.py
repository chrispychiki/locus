"""One-shot probe of the local MLX server: send a prompt, print the reply.

The hand check that a model loads and answers, that an image lands, that a schema comes back — one request, one exit. It starts the server when it is not up, as an analysis does (lifecycle.up), and leaves it up, saying so as it exits. It has the model's files on this machine before it sends, downloading what is missing itself, the way the server's load would, so a first download holds neither the server nor anyone waiting on it. It is not how analysis calls the server: it sends no sampling, so every omitted field falls to upstream's own defaults (the checkpoint's generation config, then upstream's schema), which makes it a view of raw upstream behavior. Image paths anywhere in the prompt are sent as images (client and server share a filesystem).

Usage:
    locus-mlx-chat --model <card> --prompt "what is in /abs/path/image.png?"
    locus-mlx-chat --model <card> --prompt "count the vowels in banana" --json-schema '{"type":"object","properties":{"vowels":{"type":"integer"}}}'
    locus-mlx-chat --model <card> --prompt "say hello" --no-think --verbose
"""

import argparse
import json
import os

from locus.evidence.refusal import Refused

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".heif"}


def image_paths(text: str) -> list[str]:
    return [
        word
        for word in text.split()
        if os.path.splitext(word)[1].lower() in IMAGE_EXTENSIONS
        and os.path.isfile(word)
    ]


def _load_schema(arg: str) -> dict:
    if os.path.isfile(arg):
        with open(arg) as f:
            return json.load(f)
    return json.loads(arg)


def main() -> None:
    """The probe's entry point: a refusal from anywhere below ends it with its message as the exit message."""
    try:
        _probe()
    except Refused as refusal:
        raise SystemExit(str(refusal)) from None


def _probe() -> None:
    import openai
    from locus.evidence.speak import say

    from ..model.cards import local_card
    from ..model.openai_compat import openai_client
    from . import lifecycle, require_extra, serve
    from .count import _local_files

    parser = argparse.ArgumentParser(
        description="Send one prompt to the local MLX server (OpenAI /v1/chat/completions) and print the reply."
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="The local card whose model answers.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        required=True,
        help="The prompt. Image paths in it are sent as images.",
    )
    parser.add_argument(
        "--system", default="You are a helpful assistant.", help="System prompt"
    )
    parser.add_argument(
        "--no-think", "-n", action="store_true", help="Disable thinking mode"
    )
    parser.add_argument(
        "--json-schema",
        default=None,
        help="Inline JSON schema string OR path to a .json file; sets response_format=json_schema",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print the whole response body (usage, timings) instead of the reply",
    )
    args = parser.parse_args()
    card = local_card(args.model)
    lifecycle.remind_at_exit()
    try:
        _local_files(card.model)
    except Refused:
        say(f"{card.model} is not on this machine yet: downloading it")
    require_extra("mlx_vlm")
    from mlx_vlm.utils import get_model_path

    # Every file the server's load reads, by the server's own fetch: what an interrupted download
    # left out too.
    get_model_path(card.model)
    lifecycle.up()

    content: list = [
        {"type": "image_url", "image_url": {"url": os.path.abspath(path)}}
        for path in image_paths(args.prompt)
    ]
    content.append({"type": "text", "text": args.prompt})
    params: dict = {
        "model": card.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": content},
        ],
        "stream": False,
        "extra_body": {"enable_thinking": not args.no_think},
        "extra_headers": serve.carried(card),
    }
    if args.json_schema:
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"schema": _load_schema(args.json_schema)},
        }

    client = openai_client(timeout=21600)
    try:
        raw = client.chat.completions.with_raw_response.create(**params)
    except openai.APIStatusError as refused:
        raise Refused(
            f"the server answered {refused.status_code}: {refused.response.text}"
        ) from None
    if args.verbose:
        print(json.dumps(raw.http_response.json(), indent=2))
        return
    message = raw.parse().choices[0].message
    reasoning = getattr(message, "reasoning", None)
    if reasoning:
        print(f"[reasoning] {reasoning}\n")
    print(message.content or "")


if __name__ == "__main__":
    main()
