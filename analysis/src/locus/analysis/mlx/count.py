"""The bundled server's own prompt count, run in this process without the server.

A chat-completions request's prompt_tokens is decided on the CPU before the GPU sees anything: upstream renders the model's chat template over the request and runs the model's processor over it and its images (server/openai.py chat_completions_endpoint into server/generation.py _cpu_preprocess). prompt_tokens() runs those same steps through upstream's own functions, as the server patches them (chat_turns.py, and gemma4.py for a Gemma 4 card), on the model's processor and config loaded without its weights, under the environment the server serves the model under (serve.serving_env), so a local card's count is the server's count by construction — offline, nothing booted, no copy of the template, the tokenizer or the image arithmetic kept here. Where the server preprocesses a request's images all at once, the count takes each distinct image size once (prompt_tokens says why that is the same number), so what it holds does not grow with the number of images.

The steps follow upstream's chat handler, load and preprocessing, and the shortcut and the sizing (grid, processed_size, the cell budget) rest on the model's processor, so all are pinned to their source like every upstream-keyed patch (patching.py): a changed source refuses until the steps are re-checked against it.
"""

import functools
import os
import threading
from contextlib import contextmanager

from locus.evidence.refusal import Refused

from . import require_extra
from .patching import expect_source, refuse

# utils.get_model_path's own file patterns for a model, without the weights: everything its
# processor and config are read from. A copy, so get_model_path is pinned below.
MODEL_FILES = ["*.json", "*.jsonl", "*.py", "*.model", "*.tiktoken", "*.txt", "*.jinja"]

EXPECTED_CHAT_HANDLER_SHA256 = (
    "408470fe9d3bb8a5df013941a9eaa673d70051c5bd35c2f2983ec66235367c8f"
)
EXPECTED_CPU_PREPROCESS_SHA256 = (
    "987ac63286683d76cab4e84a32cf74a8da572ac2dbe63674092fbe7780e8781b"
)
EXPECTED_LOAD_SHA256 = (
    "892d9353eb1acd0129c0b718ce79498635f4490acea46c5d9c3eaf4263873431"
)
EXPECTED_LOAD_MODEL_SHA256 = (
    "03b6b3a70a499184527034a27152359dacab4b43ac76800a52eb1e871813a9a9"
)
EXPECTED_LOAD_MODEL_RESOURCES_SHA256 = (
    "d8ba15d09c4897538b352fb8462c989755886f0bb6c7ecc5261494e6138408ab"
)
EXPECTED_GET_MODEL_PATH_SHA256 = (
    "d9f63cd47b42cb81a2878b99d906b26c7399ab79fb0a82816b2d08e5b44647f9"
)
EXPECTED_PREPARE_INPUTS_SHA256 = (
    "57bf93881e26c67152f5834141443491866d1f58c0456a117fdb8bd8df87032f"
)
EXPECTED_GEN_ARGS_SHA256 = (
    "83194fd3d231d2f1682b18ba2107e8a91529b32c8d141d7c2b4bbb6605964dc3"
)
EXPECTED_APP_GEN_ARGS_SHA256 = (
    "7860eff939ba38b903bf9573d6d5c8d6d9d62bb59f141a6934648d52680c20b9"
)
EXPECTED_LOAD_IMAGE_SHA256 = (
    "292442f163ac4d5001824a7905735e8024a2a2f42460794d7ba656c708f1411c"
)
# Every environment variable the count's upstream steps read that can change a count, by the
# reader it reaches upstream through: the image pixel limits (also in the runtime config), the
# thinking defaults the chat template receives, and the processor-load arguments. A server and a
# count must read the same values for these, so both take them from the serving env alone
# (serve.serving_env) and clear any other that is set (set_serving_env).
COUNT_ENV = {
    "MLX_VLM_MIN_PIXELS": "get_server_min_pixels",
    "MLX_VLM_MAX_PIXELS": "get_server_max_pixels",
    "MLX_VLM_ENABLE_THINKING": "get_server_enable_thinking",
    "MLX_VLM_THINKING_BUDGET": "get_server_thinking_budget",
    "MLX_VLM_THINKING_START_TOKEN": "get_server_thinking_start_token",
    "MLX_VLM_THINKING_END_TOKEN": "get_server_thinking_end_token",
    "EXPERT_CACHE_GB": "get_expert_cache_gb",
    "MAX_KV_SIZE": "get_configured_context_limit",
    "MLX_TRUST_REMOTE_CODE": "get_trust_remote_code",
}
EXPECTED_ENV_READER_SHA256 = {
    "get_server_min_pixels": "c28b0479fc1a61b031c6162563e9134adceee7ea370cd477ca69ba8fd8e47b30",
    "get_server_max_pixels": "bbaa31f9af2a4a95ca488ee6ba9017c2742e822721daa8088cf48e40f237ee89",
    "get_server_enable_thinking": "a8519eba3dbb93551c647fd17f5777893cf4c076f4fd9d68e8dc56dc6eb53bfe",
    "get_server_thinking_budget": "8fa8946bed520457a842ce253591e2b7eb3a6f3b1b15e7a2846ce7b16ccac299",
    "get_server_thinking_start_token": "2e57cc45a0dbcd11388545bc24644463a83650ce48d7a5608b1072e977bfd2a3",
    "get_server_thinking_end_token": "c0cda98a9cc96003477ab2331f56a8f4ab8fcf1f70d2e9575fcf6d68899745c2",
    "get_expert_cache_gb": "c59a23d84daef3de94821f2889a29dc921d23d636667948710a8d5e3277562ab",
    "get_configured_context_limit": "e57421c0797ca38297d2687426afd8c0b19f9fc60ca912d058fe02b0b3951cf3",
    "get_trust_remote_code": "b9148f9102cd4a18cb7b3c6e4c298b99d14a6ac87e1137130d225ad9082516bf",
}
EXPECTED_RUNTIME_FROM_ENV_SHA256 = (
    "0430ce203574f3ac8b3ddd1fee315a6f4991752d280b0afeef837671c0f87421"
)

# The processor module the per-image shortcut and the sizing have been judged on for each card
# family, with its judged source: each expands an image's placeholder from that image's own size
# alone. Qwen3-VL's sizes every image by its image processor's _resolved_size onto cells of
# patch_size x merge_size; Gemma 4's, as the server patches it (gemma4.py), at
# gemma4.encoded_size onto cells of patch_size x pooling_kernel_size.
JUDGED_PROCESSORS = {
    "qwen3": (
        "mlx_vlm.models.qwen3_vl.processing_qwen3_vl",
        "733f967daeb6da6d2ea0b9612301b6c3118759d1622ef93451783890561b5a6f",
    ),
    "gemma4": (
        "mlx_vlm.models.gemma4.processing_gemma4",
        "d91ed3d9340abf7db7a790330f6851052004b9dbb684d3d058fe827229c6bf58",
    ),
}

OWES = "Re-check prompt_tokens' steps and the image processor's sizing that grid, processed_size and the cell budget read against the new source and re-pin (analysis/src/locus/analysis/mlx/count.py)."


def _verify_upstream() -> None:
    import importlib

    from mlx_vlm import utils
    from mlx_vlm.server import generation, openai, request_normalization, runtime_config

    # The package re-exports the app object under the module's own name.
    app = importlib.import_module("mlx_vlm.server.app")
    for what, fn, sha in (
        (
            "server/app.py _build_gen_args",
            app._build_gen_args,
            EXPECTED_APP_GEN_ARGS_SHA256,
        ),
        (
            "server/request_normalization.py _build_gen_args",
            request_normalization._build_gen_args,
            EXPECTED_GEN_ARGS_SHA256,
        ),
        (
            "server/openai.py chat_completions_endpoint",
            openai.chat_completions_endpoint,
            EXPECTED_CHAT_HANDLER_SHA256,
        ),
        (
            "server/generation.py ResponseGenerator._cpu_preprocess",
            generation.ResponseGenerator._cpu_preprocess,
            EXPECTED_CPU_PREPROCESS_SHA256,
        ),
        (
            "server/generation.py load_model_resources",
            generation.load_model_resources,
            EXPECTED_LOAD_MODEL_RESOURCES_SHA256,
        ),
        ("utils.py load", utils.load, EXPECTED_LOAD_SHA256),
        ("utils.py load_model", utils.load_model, EXPECTED_LOAD_MODEL_SHA256),
        (
            "utils.py get_model_path",
            utils.get_model_path,
            EXPECTED_GET_MODEL_PATH_SHA256,
        ),
        (
            "utils.py prepare_inputs",
            utils.prepare_inputs,
            EXPECTED_PREPARE_INPUTS_SHA256,
        ),
        ("utils.py load_image", utils.load_image, EXPECTED_LOAD_IMAGE_SHA256),
        (
            "server/runtime_config.py RuntimeConfig.from_env",
            runtime_config.RuntimeConfig.from_env,
            EXPECTED_RUNTIME_FROM_ENV_SHA256,
        ),
        *(
            (f"server/generation.py {name}", getattr(generation, name), sha)
            for name, sha in EXPECTED_ENV_READER_SHA256.items()
        ),
    ):
        expect_source("count", what, fn, sha, OWES)


def _verify_processor(processor, family: str) -> None:
    """Refuse unless both the processor, whose expansion the shortcut rests on, and its image processor, whose sizing grid, processed_size and the cell budget read, are classes of the module judged for the card's family, at its judged source."""
    import importlib

    judged, sha = JUDGED_PROCESSORS[family]
    for held in (processor, processor.image_processor):
        module = type(held).__module__
        if module != judged:
            refuse(
                "count",
                f"the {type(held).__name__}",
                f"(module {module}) is not {judged}, the one the per-image shortcut and the "
                f"sizing were judged on for family {family}",
                OWES,
            )
        expect_source("count", module, importlib.import_module(module), sha, OWES)


@functools.cache
def _family(model: str) -> str:
    """The family of the card naming `model`, which decides the patches the server serves it under (serve.FAMILY_PATCHES) and so how the count sizes and renders."""
    from ..model.cards import local_card

    return local_card(_slug(model)).family


def _slug(model: str) -> str:
    from ..model.cards import LocalCard, cards_of, model_id

    for name in cards_of(LocalCard):
        if model_id(name) == model:
            return name
    raise ValueError(
        f"no openai-compatible card declares model {model!r} — the count runs under "
        f"the serving env of the card that names it"
    )


def set_serving_env(env: dict[str, str]) -> None:
    """Put upstream under the serving env `env` (serve.serving_env), as the server does when it loads a model and the count does while it runs: every setting upstream reads from the environment, its runtime config included. A count-affecting variable the serving env leaves out is cleared (COUNT_ENV), whether this process inherited it or another card's serving env set it."""
    from mlx_vlm.server import runtime_config
    from mlx_vlm.server.runtime import runtime

    for key in COUNT_ENV:
        if key not in env:
            os.environ.pop(key, None)
    os.environ.update(env)
    runtime.config = runtime_config.RuntimeConfig.from_env()


_one_count = threading.RLock()


def steady_environ() -> dict[str, str]:
    """This process's own environment, with no serving env a count has put in it for the moment."""
    with _one_count:
        return dict(os.environ)


@contextmanager
def _serving(model: str):
    """Upstream run under the environment the bundled server serves `model` under (set_serving_env), and this process's own back after. The environment and the runtime config are the whole process's, so analyses counting at once on several threads count one at a time."""
    from mlx_vlm.server.runtime import runtime

    from ..model.cards import local_card
    from .serve import serving_env

    env = serving_env(local_card(_slug(model)))
    with _one_count:
        before = {key: os.environ.get(key) for key in [*env, *COUNT_ENV]}
        config = runtime.config
        set_serving_env(env)
        try:
            yield
        finally:
            runtime.config = config
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _local_files(model: str):
    """Where the model's processor and config files are, read from this machine alone — counting makes no network call. A local directory is itself; a Hub repo is the snapshot the server loads, from the Hugging Face cache (upstream's get_model_path, without the fetch)."""
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    path = Path(model)
    if path.exists():
        return path
    try:
        return Path(
            snapshot_download(
                repo_id=model, allow_patterns=MODEL_FILES, local_files_only=True
            )
        )
    except LocalEntryNotFoundError:
        raise Refused(
            f"{model} is not in this machine's Hugging Face cache, and counting "
            f"reads only what is already here — send it a prompt once (`uv run "
            f"locus-mlx-chat --model <its card> --prompt hi`), which downloads it, "
            f"then count again"
        ) from None


@functools.cache
def _resources(model: str):
    """The processor and config the server would hold for `model`, built by upstream's load steps minus the weights, with the arguments load_model_resources passes: the model's module is resolved first (it registers the model's own processor classes), then the config the way load_model builds it, then the processor with the model's own image processor in place. Called under _serving."""
    from pathlib import Path

    from mlx_vlm.server.generation import (
        get_configured_context_limit,
        get_expert_cache_gb,
        get_trust_remote_code,
    )
    from mlx_vlm.utils import (
        apply_generation_config_defaults,
        get_model_and_args,
        load_config,
        load_image_processor,
        load_processor,
        update_module_configs,
    )

    from .chat_turns import install_chat_turns
    from .serve import install_heif_decode

    _verify_upstream()
    # The server decodes HEIF images, renders every turn as chat_turns.py has it, and serving a
    # Gemma 4 card loads its processor as gemma4.py has it, so the count reads, renders and sizes
    # what the server does.
    install_heif_decode()
    install_chat_turns()
    if _family(model) == "gemma4":
        from .gemma4 import install_processor_contract

        install_processor_contract()
    kwargs = {
        "trust_remote_code": get_trust_remote_code(),
        "expert_cache_gb": get_expert_cache_gb(),
        "max_kv_size": get_configured_context_limit(),
    }
    path = _local_files(model)
    config = load_config(path, **kwargs)
    model_class, _ = get_model_and_args(
        config=config,
        model_path=path,
        trust_remote_code=kwargs["trust_remote_code"],
    )
    config.setdefault("text_config", config.pop("llm_config", {}))
    config.setdefault("vision_config", {})
    config.setdefault("audio_config", {})
    ple_storage = config["text_config"].get("ple_storage")
    manifest = ple_storage.get("manifest") if ple_storage else None
    if manifest and not Path(manifest).is_absolute():
        ple_storage["manifest"] = str(path / manifest)
    model_config = model_class.ModelConfig.from_dict(config)
    model_config = update_module_configs(
        model_config,
        model_class,
        config,
        ["text", "vision", "perceiver", "projector", "audio"],
    )
    model_config = apply_generation_config_defaults(model_config, config)
    if hasattr(model_config, "model_path"):
        model_config.model_path = str(path)
    image_processor = load_image_processor(path, **kwargs)
    processor = load_processor(
        path,
        True,
        eos_token_ids=getattr(model_config, "eos_token_id", None),
        **kwargs,
    )
    if image_processor is not None:
        processor.image_processor = image_processor
    _verify_processor(processor, _family(model))
    return processor, model_config


def _render(request: dict):
    """The request as the chat handler turns it into a prompt: (model, rendered prompt, the image urls in order, the request's preprocessing options as a hashable key). Called under _serving."""
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.server.openai import _ensure_effective_input
    from mlx_vlm.server.request_normalization import (
        _build_gen_args,
        _chat_message_to_prompt,
        _normalize_instruction_messages,
    )
    from mlx_vlm.server.schemas import ChatRequest
    from mlx_vlm.tools.policy import _prepare_chat_tool_choice

    from .chat_turns import CARRIER, IMAGE_ROLES, request_options

    body = {key: value for key, value in request.items() if key != "extra_body"}
    body.update(request.get("extra_body", {}))
    chat = ChatRequest(**body)
    processor, config = _resources(chat.model)

    sent, messages = [], []
    for message in chat.messages:
        if isinstance(message.content, list) and message.role in IMAGE_ROLES:
            for item in message.content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    sent.append(item["image_url"]["url"])
        messages.append(_chat_message_to_prompt(message.model_dump(exclude_none=True)))
    _normalize_instruction_messages(messages)
    _ensure_effective_input(messages, images=sent, audio=[])
    messages, tools, tool_choice = _prepare_chat_tool_choice(
        messages, chat.tools, chat.tool_choice
    )
    # The structured-output grammar a request's response_format builds only steers sampling,
    # so the count skips building it.
    gen_args = _build_gen_args(
        chat,
        processor,
        structured_logits_processor_builder=lambda request, processor: None,
    )
    template_kwargs = gen_args.to_template_kwargs()
    template_kwargs[CARRIER] = request_options(chat)
    if tool_choice is not None:
        template_kwargs["tool_choice"] = tool_choice
    prompt = apply_chat_template(
        processor,
        config,
        messages,
        num_images=len(sent),
        num_audios=0,
        video=None,
        tools=tools,
        **template_kwargs,
    )
    options = tuple(
        sorted(
            (key, tuple(value) if isinstance(value, list) else value)
            for key, value in gen_args.preprocessing_kwargs().items()
        )
    )
    return chat.model, prompt, sent, options


def _tokens(model: str, prompt: str, images: list | None, options: tuple) -> int:
    """Upstream's own preprocessing of the prompt (ResponseGenerator._cpu_preprocess, run on the processor and config it would hold), counted. On the CPU: it is CPU work on the server too, and here nothing contends with a resident model for the GPU."""
    from types import SimpleNamespace

    import mlx.core as mx
    from mlx_vlm.server.generation import ResponseGenerator

    processor, config = _resources(model)
    holder = SimpleNamespace(processor=processor, model=SimpleNamespace(config=config))
    with mx.stream(mx.cpu):
        ids = ResponseGenerator._cpu_preprocess(
            holder, prompt, images, **dict(options)
        )["input_ids"]
        return ids.size if hasattr(ids, "size") else len(ids)


@functools.cache
def _expansion(model: str, width: int, height: int, options: tuple) -> int:
    """What the processor turns one image's placeholder into, less the placeholder: a one-image prompt preprocessed with an image of this size, less the same prompt tokenized without it. The image is blank — the expansion reads its size, never its pixels — and is gone when this returns."""
    from PIL import Image

    with _serving(model):
        _, prompt, _, _ = _render(_one_image_request(model))
        with_image = _tokens(
            model, prompt, [Image.new("RGB", (width, height))], options
        )
        return with_image - _tokens(model, prompt, None, options)


def _one_image_request(model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "x"},
                    {"type": "image_url", "image_url": {"url": "image"}},
                ],
            }
        ],
    }


def _count(model: str, prompt: str, sizes: list, options: tuple) -> int:
    return _tokens(model, prompt, None, options) + sum(
        _expansion(model, width, height, options) for width, height in sizes
    )


def prompt_tokens(request: dict) -> int:
    """The prompt_tokens the server would report for this chat-completions request body (the client's own request: model, messages, tools, and the extra_body fields merged in).

    The server preprocesses every image of a request together; this count gets the same number while holding at most one image at a time. The processor expands each image's placeholder by that image alone — from the grid its size and the request's preprocessing options decide, nothing else in the request (the processors judged for each family, JUDGED_PROCESSORS) — so the prompt is tokenized once with its placeholders unexpanded, and each image adds its expansion, taken once per distinct size and kept. Each image is read by upstream's own loader, as the server reads it, for its size alone."""
    require_extra("mlx.core", "mlx_vlm")
    from mlx_vlm.utils import load_image

    with _serving(request["model"]):
        model, prompt, sent, options = _render(request)
        sizes = [load_image(url).size for url in sent]
        return _count(model, prompt, sizes, options)


@functools.cache
def grid(model: str) -> int:
    """The side, in pixels, of the cell the model's processor sizes every image in: it encodes an image at a multiple of this on each side (the judged processors' patch size times their merge or pooling size)."""
    require_extra("mlx.core", "mlx_vlm")
    _check_image_tokens(model)
    return _grid(model)


@functools.cache
def processed_size(model: str, width: int, height: int) -> tuple[int, int]:
    """The (width, height) the server's processor encodes an image of this size at, under the pixel limits a request is served with: the processor's own sizing (Qwen3-VL's _resolved_size, Gemma 4's encoded_size as the server patches it), as the server's preprocessing calls it."""
    require_extra("mlx.core", "mlx_vlm")
    _check_image_tokens(model)
    return _processed_size(model, width, height)


@functools.cache
def image_tokens(model: str, width: int, height: int) -> int:
    """What one image of this size costs in the server's count, everything the template wraps around it included: the count of a one-image request less the same request without it."""
    require_extra("mlx.core", "mlx_vlm")
    _check_image_tokens(model)
    return _image_tokens(model, width, height)


@functools.cache
def _check_image_tokens(model: str) -> None:
    """Refuse the card whose image_tokens holds a value outside what the model's processor encodes: below the cost of the smallest image it encodes, or above the cost of the largest. Run once, the first time the model's processor sizes or costs an image (grid, processed_size, image_tokens), so every reader of the card's image_tokens has it checked before using it."""
    from ..model.cards import card_file, local_card

    name = _slug(model)
    smallest, largest = _image_token_range(model)
    outside = {
        kind: value
        for kind, value in local_card(name).image_tokens.items()
        if not smallest <= value <= largest
    }
    if outside:
        raise Refused(
            f"card {name!r} image_tokens {outside} is outside what {model}'s processor "
            f"encodes: its smallest image costs {smallest} tokens and its largest "
            f"{largest}, start and end markers included — set each value within that range "
            f"in {card_file(name)}"
        )


def _image_token_range(model: str) -> tuple[int, int]:
    """The cost, in the server's count, of the smallest and the largest image the model's processor encodes: what it makes of a one-cell image, and _largest_image."""
    cell = _grid(model)
    smallest = _image_tokens(model, *_processed_size(model, cell, cell))
    return smallest, _image_tokens(model, *_largest_image(model))


@functools.cache
def _grid(model: str) -> int:
    with _serving(model):
        processor, _ = _resources(model)
        images = processor.image_processor
        if _family(model) == "gemma4":
            return images.patch_size * images.pooling_kernel_size
        return images.patch_size * images.merge_size


@functools.cache
def _processed_size(model: str, width: int, height: int) -> tuple[int, int]:
    with _serving(model):
        _, _, _, options = _render(_one_image_request(model))
        options = dict(options)
        processor, _ = _resources(model)
        images = processor.image_processor
        if _family(model) == "gemma4":
            from .gemma4 import encoded_size

            sized_height, sized_width = encoded_size(
                height, width, images.patch_size, images.pooling_kernel_size
            )
            return sized_width, sized_height
        sized_height, sized_width = images._resolved_size(
            height,
            width,
            factor=images.patch_size * images.merge_size,
            min_pixels=options.get("min_pixels"),
            max_pixels=options.get("max_pixels"),
        )
        return sized_width, sized_height


@functools.cache
def _cell_budget(model: str) -> int:
    """How many grid cells the model's processor encodes one image in at most, under the serving env: Qwen3-VL's max_pixels in whole cells, Gemma 4's largest trained budget as the server patches it."""
    cell = _grid(model)
    with _serving(model):
        _, _, _, options = _render(_one_image_request(model))
        processor, _ = _resources(model)
        images = processor.image_processor
        if _family(model) == "gemma4":
            from .gemma4 import MAX_SOFT_TOKENS

            return MAX_SOFT_TOKENS
        limit = dict(options).get("max_pixels")
        if limit is None:
            limit = images.max_pixels
    if limit < cell**2:
        raise ValueError(
            f"{model}'s processor pixel limit {limit} is under one {cell}x{cell} cell of its "
            f"grid, so no image encodes under it — check the serving env's MLX_VLM_MAX_PIXELS"
        )
    return limit // cell**2


@functools.cache
def _largest_image(model: str) -> tuple[int, int]:
    """The (width, height) of the on-grid image with the most cells within the processor's cell budget that the processor encodes as sent: the largest image it encodes."""
    import math

    cell, budget = _grid(model), _cell_budget(model)
    best = None
    for across in range(math.isqrt(budget), 0, -1):
        down = budget // across
        if best is not None and across * down <= best[0] * best[1] // cell**2:
            continue
        size = (across * cell, down * cell)
        if _processed_size(model, *size) == size:
            best = size
    if best is None:
        raise ValueError(
            f"{model}'s processor encodes no on-grid image within its budget of {budget} "
            f"cells as sent — re-check the sizing grid and processed_size read "
            f"(analysis/src/locus/analysis/mlx/count.py)"
        )
    return best


@functools.cache
def _image_tokens(model: str, width: int, height: int) -> int:
    with_image = _one_image_request(model)
    without = {
        "model": model,
        "messages": [
            {"role": "user", "content": with_image["messages"][0]["content"][:1]}
        ],
    }
    with _serving(model):
        _, prompt, _, options = _render(with_image)
        _, bare, _, _ = _render(without)
        return _count(model, prompt, [(width, height)], options) - _count(
            model, bare, [], options
        )
