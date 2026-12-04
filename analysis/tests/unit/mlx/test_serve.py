"""Unit tests for the thin layer — no model, no server, no GPU."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import ClassVar

import pytest
from _analysis_support import relocating
from _support import own_deployment
from locus.analysis.mlx import serve
from locus.analysis.mlx.serve import (
    Admission,
    AdmissionMiddleware,
    HealthMemoryMiddleware,
    TelemetryMiddleware,
)
from locus.evidence.refusal import Refused

# A generating route — what the middlewares gate.
CHAT = {"type": "http", "path": "/v1/chat/completions"}

SERVED = "mlx-community/Served-Model"
SETTINGS = {"family": "qwen3", "env": {**serve.SERVER_ENV, "MAX_KV_SIZE": "1000"}}


def carrying(settings):
    """The headers of a chat request that carries `settings`."""
    return [(serve.SETTINGS_HEADER.encode(), json.dumps(settings).encode())]


def run_asgi(middleware, scope, messages):
    """Drive an ASGI app with canned receive messages; returns sent events."""
    sent = []
    queue = list(messages)

    async def receive():
        if queue:
            return queue.pop(0)
        return {"type": "http.disconnect", "sentinel": True}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def http_scope(method="POST", path="/v1/chat/completions", headers=None):
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": carrying(SETTINGS) if headers is None else headers,
    }


class FakeTelemetry:
    instances: ClassVar[list] = []

    def __init__(self, request_id):
        self.request_id = request_id
        self.ended = False
        FakeTelemetry.instances.append(self)

    def end(self):
        self.ended = True
        return {"max_system_wired_gib": 1.0, "end": {}}


class TestTelemetryMiddleware:
    @pytest.fixture(autouse=True)
    def patch_telemetry(self, monkeypatch):
        FakeTelemetry.instances = []
        import locus.analysis.mlx.telemetry

        monkeypatch.setattr(
            locus.analysis.mlx.telemetry, "MemoryTelemetry", FakeTelemetry
        )

    def test_brackets_chat_request(self):
        order = []

        async def inner(scope, receive, send):
            order.append("inner")

        run_asgi(TelemetryMiddleware(inner), http_scope(), [])
        (telemetry,) = FakeTelemetry.instances
        assert order == ["inner"]
        assert telemetry.ended

    def test_the_requests_line_carries_its_own_embed_step(self, monkeypatch, caplog):
        import logging

        from locus.analysis.mlx import serve

        monkeypatch.setattr(
            serve, "embed_step", {"images": 9, "encoded": 9, "seconds": 1.0}
        )

        def request(images, encoded, seconds):
            async def app(scope, receive, send):
                assert serve.embed_step == {}, "an earlier request's step is still set"
                serve.embed_step.update(images=images, encoded=encoded, seconds=seconds)

            return app

        async def never_embedded(scope, receive, send):
            pass

        with caplog.at_level(logging.INFO, logger="locus.analysis.mlx.serve"):
            run_asgi(TelemetryMiddleware(request(27, 27, 53.26)), http_scope(), [])
            run_asgi(TelemetryMiddleware(request(31, 4, 9.1)), http_scope(), [])
            run_asgi(TelemetryMiddleware(request(1, 0, 2.0)), http_scope(), [])
            run_asgi(TelemetryMiddleware(never_embedded), http_scope(), [])
        lines = [r.getMessage() for r in caplog.records if "done in" in r.message]
        assert (
            ", embed step 53.3s, 27 images in the request, 27 encoded: wired max"
            in lines[0]
        )
        assert (
            ", embed step 9.1s, 31 images in the request, 4 encoded: wired max"
            in lines[1]
        )
        assert (
            ", embed step 2.0s, 1 image in the request, 0 encoded: wired max"
            in lines[2]
        )
        assert "embed step" not in lines[3]

    def test_ends_even_when_inner_app_raises(self):
        async def inner(scope, receive, send):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            run_asgi(TelemetryMiddleware(inner), http_scope(), [])
        (telemetry,) = FakeTelemetry.instances
        assert telemetry.ended

    def test_non_chat_traffic_skipped(self):
        async def inner(scope, receive, send):
            pass

        run_asgi(TelemetryMiddleware(inner), http_scope(path="/health"), [])
        assert FakeTelemetry.instances == []

    def test_cache_cleared_after_the_end_snapshot(self, monkeypatch):
        """The allocator's buffer cache is memory the process would otherwise go on holding between requests, so every generating request must end with a clear — taken after the end snapshot, so the telemetry still records what the request held."""
        import mlx.core as mx

        order = []
        monkeypatch.setattr(mx, "clear_cache", lambda: order.append("clear"))
        original_end = FakeTelemetry.end

        def spying_end(self):
            order.append("end")
            return original_end(self)

        monkeypatch.setattr(FakeTelemetry, "end", spying_end)

        async def inner(scope, receive, send):
            pass

        run_asgi(TelemetryMiddleware(inner), http_scope(), [])
        assert order == ["end", "clear"]

    def test_the_peak_is_reset_before_the_bracket_opens(self, monkeypatch):
        """Every reader of a request's peak — its start snapshot, the serve-log line, upstream's timings — reads mlx's peak since this reset, so the peak is the request's own."""
        import mlx.core as mx

        order = []
        monkeypatch.setattr(mx, "reset_peak_memory", lambda: order.append("reset"))
        original_init = FakeTelemetry.__init__

        def spying_init(self, request_id):
            order.append("start")
            original_init(self, request_id)

        monkeypatch.setattr(FakeTelemetry, "__init__", spying_init)

        async def inner(scope, receive, send):
            order.append("inner")

        run_asgi(TelemetryMiddleware(inner), http_scope(), [])
        assert order == ["reset", "start", "inner"]

    def test_response_carries_the_telemetry_request_id(self):
        async def inner(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": b"{}"})

        sent = run_asgi(TelemetryMiddleware(inner), http_scope(), [])
        (telemetry,) = FakeTelemetry.instances
        start = next(m for m in sent if m["type"] == "http.response.start")
        headers = dict(start["headers"])
        assert headers[b"x-locus-request"] == telemetry.request_id.encode()


class TestHealthMemoryMiddleware:
    @pytest.fixture(autouse=True)
    def patch_snapshot(self, monkeypatch):
        import locus.analysis.mlx.telemetry

        monkeypatch.setattr(
            locus.analysis.mlx.telemetry,
            "memory_snapshot",
            lambda: {"mlx_active_gib": 27.0},
        )

    def test_merges_memory_into_health(self):
        async def inner(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", b"1"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b'{"status": "healthy"}'})

        sent = run_asgi(
            HealthMemoryMiddleware(inner), http_scope(method="GET", path="/health"), []
        )
        import json

        body = next(m for m in sent if m["type"] == "http.response.body")["body"]
        payload = json.loads(body)
        assert payload["status"] == "healthy"
        assert payload["memory"] == {"mlx_active_gib": 27.0}
        start = next(m for m in sent if m["type"] == "http.response.start")
        assert dict(start["headers"])[b"content-length"] == str(len(body)).encode()

    def test_memory_read_failure_degrades_without_failing_health(self, monkeypatch):
        import locus.analysis.mlx.telemetry

        def boom():
            raise RuntimeError("vm_stat unavailable")

        monkeypatch.setattr(locus.analysis.mlx.telemetry, "memory_snapshot", boom)

        async def inner(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": b'{"status": "healthy"}'})

        sent = run_asgi(
            HealthMemoryMiddleware(inner), http_scope(method="GET", path="/health"), []
        )
        import json

        start = next(m for m in sent if m["type"] == "http.response.start")
        assert start["status"] == 200
        payload = json.loads(
            next(m for m in sent if m["type"] == "http.response.body")["body"]
        )
        assert payload["status"] == "healthy"
        assert "vm_stat unavailable" in payload["memory"]["error"]

    @pytest.mark.parametrize(
        ("body", "carried"),
        [
            (b"  Internal Server Error\n", "Internal Server Error"),
            (b'["not", "an object"]', '["not", "an object"]'),
        ],
    )
    def test_an_upstream_body_that_is_not_a_json_object_is_carried_under_its_status(
        self, body, carried
    ):
        async def inner(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [(b"content-type", b"text/plain")],
                }
            )
            await send({"type": "http.response.body", "body": body})

        sent = run_asgi(
            HealthMemoryMiddleware(inner, admission=Admission()),
            http_scope(method="GET", path="/health"),
            [],
        )
        status, payload = response_of(sent)
        assert status == 500
        assert payload["upstream_error"] == carried
        assert payload["memory"] == {"mlx_active_gib": 27.0}
        assert payload["admission"] == {"running": 0, "waiting": 0}

    def test_non_health_passes_through_untouched(self):
        seen = []

        async def inner(scope, receive, send):
            seen.append("inner")
            await send({"type": "http.response.body", "body": b"raw"})

        sent = run_asgi(
            HealthMemoryMiddleware(inner),
            http_scope(method="POST", path="/v1/chat/completions"),
            [],
        )
        assert seen == ["inner"]
        assert sent == [{"type": "http.response.body", "body": b"raw"}]


class TestWiredCap:
    """The sysctl half of the boot guard: iogpu.wired_limit_mb is the operator's dial and the only memory ceiling the boot accepts — a failed or unset read must abort, never read as a zero the boot would take for a limit."""

    def fake_sysctl(self, monkeypatch, returncode=0, stdout="", stderr=""):
        result = subprocess.CompletedProcess(
            [], returncode, stdout=stdout, stderr=stderr
        )
        monkeypatch.setattr(serve.subprocess, "run", lambda *a, **kw: result)

    def test_reads_the_dial_in_bytes(self, monkeypatch):
        self.fake_sysctl(monkeypatch, stdout="24576\n")
        assert serve._wired_cap_bytes() == 24576 * 2**20

    def test_failed_read_aborts_the_boot(self, monkeypatch):
        self.fake_sysctl(monkeypatch, returncode=1, stderr="unknown oid")
        with pytest.raises(SystemExit, match="iogpu.wired_limit_mb"):
            serve._wired_cap_bytes()

    @pytest.mark.parametrize("stdout", ["0\n", "", "-1\n"])
    def test_unset_dial_aborts_the_boot(self, monkeypatch, stdout):
        self.fake_sysctl(monkeypatch, stdout=stdout)
        with pytest.raises(SystemExit, match="operator's dial"):
            serve._wired_cap_bytes()


class TestGeneratingRoutes:
    """Admission covers chat completions, the one served route that reaches upstream's generator, and leaves the reads beside it free: a /health that queued behind a prefill could not tell a caller in line where it stands."""

    @pytest.mark.parametrize(
        "path", ["/v1/chat/completions", "/chat/completions", "/v1/chat/completions/"]
    )
    def test_chat_completions_gated(self, path):
        assert serve.generating(http_scope(path=path))

    def test_health_is_free(self):
        assert not serve.generating(http_scope(path="/health"))

    def test_lifespan_scope_is_not_a_request(self):
        assert not serve.generating({"type": "lifespan"})


def json_response(status, payload):
    """An inner app answering with one JSON body, the way upstream's handlers do."""
    import json

    async def inner(scope, receive, send):
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return inner


def response_of(sent):
    import json

    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    assert dict(start["headers"])[b"content-length"] == str(len(body)).encode()
    return start["status"], json.loads(body)


def chat_body(**fields):
    import json

    return json.dumps({"model": SERVED, "messages": [], **fields}).encode()


class TestServedOnly:
    """Upstream serves whatever model a request names, on its own settings, and routes nothing here calls, so the server answers only Locus's own clients, on the routes they use and the settings they carry."""

    def refusal(self, scope, **fields) -> str:
        """Why a chat request was refused, before it reached upstream."""
        reached = []

        async def inner(scope, receive, send):
            reached.append(True)

        sent = run_asgi(
            serve.ServedOnlyMiddleware(inner),
            scope,
            [{"type": "http.request", "body": chat_body(**fields)}],
        )
        status, payload = response_of(sent)
        assert (reached, status) == ([], 400)
        return payload["detail"]

    @pytest.mark.parametrize(
        "path",
        [
            "/v1/models",
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/embeddings",
            "/v1/rerank",
            "/metrics",
            "/v1/cache/reset",
            "/v1/settings",
            "/unload",
            "/v1/images/defaults",
            "/a/route/upstream/adds/later",
            "/",
            "/v1/health",
            "/v1/v1/chat/completions",
            "/v1/chat/completions/extra",
        ],
    )
    def test_every_other_route_is_refused_naming_what_is_served(self, path):
        reached = []

        async def inner(scope, receive, send):
            reached.append(scope["path"])

        sent = run_asgi(serve.ServedOnlyMiddleware(inner), http_scope(path=path), [])
        status, payload = response_of(sent)
        assert reached == []
        assert status == 404
        assert path in payload["detail"]
        assert "/v1/chat/completions" in payload["detail"]

    def test_a_websocket_is_refused(self):
        reached = []

        async def inner(scope, receive, send):
            reached.append(scope)

        sent = run_asgi(
            serve.ServedOnlyMiddleware(inner),
            {"type": "websocket", "path": "/v1/realtime"},
            [],
        )
        assert reached == []
        ((close),) = sent
        assert close["type"] == "websocket.close"
        assert "/v1/realtime is not served" in close["reason"]

    def test_lifespan_passes(self):
        reached = []

        async def inner(scope, receive, send):
            reached.append(scope["type"])

        run_asgi(serve.ServedOnlyMiddleware(inner), {"type": "lifespan"}, [])
        assert reached == ["lifespan"]

    @pytest.mark.parametrize("path", ["/health", "/v1/chat/completions"])
    def test_served_routes_reach_upstream(self, path):
        sent = run_asgi(
            serve.ServedOnlyMiddleware(json_response(200, {"ok": True})),
            http_scope(path=path),
            [{"type": "http.request", "body": chat_body()}],
        )
        assert response_of(sent) == (200, {"ok": True})

    def test_a_chat_request_reaches_upstream_whole_and_still_hears_a_disconnect(self):
        """The body is read whole to check it, then handed on as one message; what follows on the socket — the disconnect admission watches for — still reaches the app."""
        heard = []

        async def inner(scope, receive, send):
            heard.append(await receive())
            heard.append(await receive())

        body = chat_body(max_tokens=4)
        run_asgi(
            serve.ServedOnlyMiddleware(inner),
            http_scope(),
            [
                {"type": "http.request", "body": body[:10], "more_body": True},
                {"type": "http.request", "body": body[10:], "more_body": False},
                {"type": "http.disconnect"},
            ],
        )
        assert heard == [
            {"type": "http.request", "body": body, "more_body": False},
            {"type": "http.disconnect"},
        ]

    @pytest.mark.parametrize("model", [None, "", 5])
    def test_a_request_that_names_no_model_is_refused(self, model):
        assert repr(model) in self.refusal(http_scope(), model=model)

    @pytest.mark.parametrize(
        "settings",
        [
            None,
            [],
            {},
            {"family": "qwen3"},
            {**SETTINGS, "family": "llama"},
            {**SETTINGS, "family": ["qwen3"]},
            {**SETTINGS, "more": 1},
            {**SETTINGS, "env": "MAX_KV_SIZE"},
            {**SETTINGS, "env": serve.SERVER_ENV},
            {**SETTINGS, "env": {"MAX_KV_SIZE": "1000"}},
            *(
                {**SETTINGS, "env": {**SETTINGS["env"], **change}}
                for change in (
                    {"APC_ENABLED": "1"},
                    {"MLX_TRUST_REMOTE_CODE": "true"},
                    {"MAX_KV_SIZE": 1000},
                    {"MAX_KV_SIZE": "0"},
                    {"MAX_KV_SIZE": "-1"},
                    {"MAX_KV_SIZE": "many"},
                    {"MAX_KV_SIZE": "9" * 5000},
                    {"MLX_VLM_THINKING_START_TOKEN": "<\0>"},
                    {"MLX_VLM_THINKING_END_TOKEN": "\ud800"},
                    {"MLX_VLM_THINKING_END_TOKEN": None},
                )
            ),
        ],
    )
    def test_settings_this_server_does_not_serve_under_are_refused(self, settings):
        """Only a family it patches, a context and thinking markers are a request's to choose; the server's own settings are the ones its patches are for."""
        said = self.refusal(http_scope(headers=carrying(settings)))
        assert serve.SETTINGS_HEADER in said and "locus-mlx-chat" in said

    @pytest.mark.parametrize(
        "headers", [[], [(serve.SETTINGS_HEADER.encode(), b"not json \xff")]]
    )
    def test_a_request_that_carries_no_settings_is_refused(self, headers):
        assert serve.SETTINGS_HEADER in self.refusal(http_scope(headers=headers))

    def test_an_adapter_is_refused(self):
        assert "/tmp/lora" in self.refusal(http_scope(), adapter_path="/tmp/lora")

    def test_a_request_counted_on_another_runtime_is_told_to_restart_before_its_settings_are_read(
        self,
    ):
        """After an update its settings can differ from the server's for that reason alone, so what it is told is the restart that serves it, and not that its settings are wrong."""
        reached = []

        async def inner(scope, receive, send):
            reached.append(True)

        headers = [
            *carrying({"family": "another"}),
            (serve.RUNTIME_HEADER.encode(), b"updated"),
        ]
        sent = run_asgi(
            serve.ServedOnlyMiddleware(inner, started_on="started"),
            http_scope(headers=headers),
            [{"type": "http.request", "body": chat_body()}],
        )
        status, payload = response_of(sent)
        assert (reached, status) == ([], 409)
        assert payload["detail"].endswith(serve.RESTART)

    def test_a_request_that_carries_no_runtime_is_refused(self):
        reached = []

        async def inner(scope, receive, send):
            reached.append(True)

        sent = run_asgi(
            serve.ServedOnlyMiddleware(inner, started_on="started"),
            http_scope(),
            [{"type": "http.request", "body": chat_body()}],
        )
        status, payload = response_of(sent)
        assert (reached, status) == ([], 400)
        assert serve.RUNTIME_HEADER in payload["detail"]

    def test_a_request_counted_on_the_servers_runtime_is_served(self):
        headers = [*carrying(SETTINGS), (serve.RUNTIME_HEADER.encode(), b"started")]
        sent = run_asgi(
            serve.ServedOnlyMiddleware(
                json_response(200, {"ok": True}), started_on="started"
            ),
            http_scope(headers=headers),
            [{"type": "http.request", "body": chat_body()}],
        )
        assert response_of(sent) == (200, {"ok": True})

    def test_an_explicit_null_adapter_is_the_served_model(self):
        sent = run_asgi(
            serve.ServedOnlyMiddleware(json_response(200, {"ok": True})),
            http_scope(),
            [{"type": "http.request", "body": chat_body(adapter_path=None)}],
        )
        assert response_of(sent) == (200, {"ok": True})

    @pytest.mark.parametrize(
        "field, value",
        [
            ("resumable", True),
            ("continuation", {"id": "c", "token": "t"}),
            ("continue_final_message", True),
            ("transient_context", "the clock reads noon"),
            ("tool_result_context", {"entries": [], "max_bytes": 1024}),
        ],
    )
    def test_a_request_setting_a_refused_field_is_refused(self, field, value):
        assert field in self.refusal(http_scope(), **{field: value})

    @pytest.mark.parametrize("field", sorted(serve.REFUSED_FIELDS))
    @pytest.mark.parametrize("unset", [None, False, ""])
    def test_a_refused_field_left_unset_is_served(self, field, unset):
        sent = run_asgi(
            serve.ServedOnlyMiddleware(json_response(200, {"ok": True})),
            http_scope(),
            [{"type": "http.request", "body": chat_body(**{field: unset})}],
        )
        assert response_of(sent) == (200, {"ok": True})

    def test_a_body_that_is_not_a_json_object_is_upstreams_to_answer(self):
        heard = []

        async def inner(scope, receive, send):
            heard.append((await receive())["body"])

        run_asgi(
            serve.ServedOnlyMiddleware(inner),
            http_scope(),
            [{"type": "http.request", "body": b"not json"}],
        )
        assert heard == [b"not json"]

    def test_a_caller_gone_before_its_body_arrived_reaches_nothing(self):
        reached = []

        async def inner(scope, receive, send):
            reached.append(True)

        sent = run_asgi(
            serve.ServedOnlyMiddleware(inner),
            http_scope(),
            [
                {"type": "http.request", "body": b'{"mod', "more_body": True},
                {"type": "http.disconnect"},
            ],
        )
        assert reached == [] and sent == []

    @pytest.mark.parametrize("name", ["qwen3.6-35b-a3b-6bit", "gemma-4-26b-a4b-6bit"])
    def test_a_request_is_served_on_what_its_clients_card_says(self, name):
        """What a client sends for a card (carried) is what admission is handed, the thinking markers included."""
        from locus.analysis.model.cards import local_card

        card, scopes = local_card(name), []

        async def inner(scope, receive, send):
            scopes.append(scope)

        sent = [(k.encode(), v.encode()) for k, v in serve.carried(card).items()]
        run_asgi(
            serve.ServedOnlyMiddleware(inner),
            http_scope(headers=sent),
            [{"type": "http.request", "body": chat_body(model=card.model)}],
        )
        assert scopes[0][serve.MODEL] == (card.model, serve.settings(card))


async def _stays():
    """A caller's receive that never speaks: the body is in and the socket stays open."""
    await asyncio.Event().wait()


class TestAdmission:
    def test_one_request_at_a_time_in_arrival_order_and_nothing_refused(self):
        """Six requests at once: each runs alone, from admission to the end of its response, in the order it arrived; none is refused."""
        events = []

        async def inner_app(scope, receive, send):
            events.append((scope["name"], "enter"))
            await send({"type": "http.response.start", "status": 200})
            await send(
                {"type": "http.response.body", "body": b"tok", "more_body": True}
            )
            await asyncio.sleep(0.01)
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            events.append((scope["name"], "exit"))

        middleware = AdmissionMiddleware(inner_app, Admission(), None)

        async def noop_send(message):
            pass

        async def storm():
            await asyncio.gather(
                *(
                    middleware({**CHAT, "name": f"r{i}"}, _stays, noop_send)
                    for i in range(6)
                )
            )

        asyncio.run(storm())
        assert events == [
            (f"r{i}", step) for i in range(6) for step in ("enter", "exit")
        ], "one resident request, first come first served"
        assert middleware.admission.state() == {"running": 0, "waiting": 0}

    def test_the_state_counts_the_one_served_and_the_line_behind_it(self):
        gate = asyncio.Event()

        async def inner_app(scope, receive, send):
            await send(
                {"type": "http.response.body", "body": b"tok", "more_body": True}
            )
            await gate.wait()

        middleware = AdmissionMiddleware(inner_app, Admission(), None)

        async def noop_send(message):
            pass

        async def storm():
            tasks = [
                asyncio.create_task(
                    middleware({**CHAT, "name": str(i)}, _stays, noop_send)
                )
                for i in range(3)
            ]
            await asyncio.sleep(0.05)
            assert middleware.admission.state() == {"running": 1, "waiting": 2}
            gate.set()
            await asyncio.gather(*tasks)

        asyncio.run(storm())
        assert middleware.admission.state() == {"running": 0, "waiting": 0}

    def test_the_slot_is_released_when_a_request_dies(self):
        ran = []

        async def inner(scope, receive, send):
            if scope["name"] == "a":
                raise RuntimeError("died in prefill")
            ran.append(scope["name"])

        middleware = AdmissionMiddleware(inner, Admission(), None)

        async def noop_send(message):
            pass

        async def storm():
            results = await asyncio.gather(
                middleware({**CHAT, "name": "a"}, _stays, noop_send),
                middleware({**CHAT, "name": "b"}, _stays, noop_send),
                return_exceptions=True,
            )
            assert isinstance(results[0], RuntimeError)

        asyncio.run(storm())
        assert ran == ["b"]
        assert middleware.admission.state() == {"running": 0, "waiting": 0}

    def test_a_caller_that_disconnects_while_waiting_leaves_the_line(self):
        """A waiter whose socket closes is never admitted: the line shortens at once, the app never runs for it, and the next caller is served in its place — a prefill for a dead socket is minutes the line behind it would pay for."""
        gate = asyncio.Event()
        ran = []

        async def inner(scope, receive, send):
            ran.append(scope["name"])
            body = await receive()
            ran.append(body["body"])
            await gate.wait()

        middleware = AdmissionMiddleware(inner, Admission(), None)

        async def noop_send(message):
            pass

        def receiving(*messages):
            queue = list(messages)

            async def receive():
                if queue:
                    return queue.pop(0)
                await asyncio.Event().wait()

            return receive

        async def storm():
            first = asyncio.create_task(
                middleware(
                    {**CHAT, "name": "first"},
                    receiving({"type": "http.request", "body": b"one"}),
                    noop_send,
                )
            )
            await asyncio.sleep(0.01)
            leaver = asyncio.create_task(
                middleware(
                    {**CHAT, "name": "leaver"},
                    receiving(
                        {"type": "http.request", "body": b"two"},
                        {"type": "http.disconnect"},
                    ),
                    noop_send,
                )
            )
            stayer = asyncio.create_task(
                middleware(
                    {**CHAT, "name": "stayer"},
                    receiving({"type": "http.request", "body": b"three"}),
                    noop_send,
                )
            )
            await asyncio.sleep(0.05)
            assert leaver.done(), "the leaver is gone from the line at once"
            assert middleware.admission.state() == {"running": 1, "waiting": 1}
            gate.set()
            await asyncio.gather(first, stayer)

        asyncio.run(storm())
        assert ran == ["first", b"one", "stayer", b"three"], (
            "the app never ran for the leaver, and each admitted caller's body was replayed whole"
        )
        assert middleware.admission.state() == {"running": 0, "waiting": 0}

    def test_a_waiter_cancelled_by_its_server_leaves_admission_as_it_found_it(self):
        """The server cancelling a waiting request's task (its own shutdown) must not orphan the acquire: an orphan would take the slot later with nobody to release it, and admission would read idle on /health while every request hung. After the cancel the line is shorter by one, and the next caller is admitted once the holder finishes."""
        gate = asyncio.Event()
        ran = []

        async def inner(scope, receive, send):
            ran.append(scope["name"])
            await gate.wait()

        middleware = AdmissionMiddleware(inner, Admission(), None)

        async def noop_send(message):
            pass

        async def storm():
            first = asyncio.create_task(
                middleware({**CHAT, "name": "first"}, _stays, noop_send)
            )
            await asyncio.sleep(0.01)
            waiter = asyncio.create_task(
                middleware({**CHAT, "name": "waiter"}, _stays, noop_send)
            )
            await asyncio.sleep(0.01)
            assert middleware.admission.state() == {"running": 1, "waiting": 1}
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert middleware.admission.state() == {"running": 1, "waiting": 0}
            gate.set()
            await first
            assert not middleware.admission.serving, (
                "the cancelled waiter's acquire never took the slot"
            )
            later = asyncio.create_task(
                middleware({**CHAT, "name": "later"}, _stays, noop_send)
            )
            await asyncio.sleep(0.01)
            await later

        asyncio.run(storm())
        assert ran == ["first", "later"]
        assert middleware.admission.state() == {"running": 0, "waiting": 0}

    def test_non_chat_traffic_passes_admission_untouched(self):
        in_flight = {"n": 0, "max": 0}

        async def inner_app(scope, receive, send):
            in_flight["n"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["n"])
            await asyncio.sleep(0.02)
            in_flight["n"] -= 1

        middleware = AdmissionMiddleware(inner_app, Admission(), None)
        health = http_scope(method="GET", path="/health")

        async def storm():
            await asyncio.gather(*(middleware(health, None, None) for _ in range(6)))

        asyncio.run(storm())
        assert in_flight["max"] > 2


class TestHealthAdmission:
    @pytest.fixture(autouse=True)
    def patch_snapshot(self, monkeypatch):
        import locus.analysis.mlx.telemetry

        monkeypatch.setattr(locus.analysis.mlx.telemetry, "memory_snapshot", dict)

    def test_health_carries_the_admission_state(self):
        admission = Admission()

        async def line():
            for _ in range(5):
                admission.join(None)

        asyncio.run(line())

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b'{"status": "ok"}'})

        sent = run_asgi(
            HealthMemoryMiddleware(inner, admission=admission),
            http_scope(method="GET", path="/health"),
            [],
        )
        import json

        payload = json.loads(
            next(m for m in sent if m["type"] == "http.response.body")["body"]
        )
        assert payload["admission"] == {"running": 1, "waiting": 4}


class TestModelLoadedOnceAdmitted:
    """A request has its model loaded once the slot is its own, so a swap never meets a request being served."""

    def drive(self, load, scopes, receive=_stays):
        ran, sent = [], {}

        async def app(scope, receive, send):
            ran.append(scope["name"])
            await asyncio.sleep(0.02)

        class Loaded:
            def load(self, model, settings):
                assert (model, settings) == (SERVED, SETTINGS)
                load(ran)

        middleware = AdmissionMiddleware(app, Admission(), Loaded())

        async def run():
            async def one(name):
                async def send(message):
                    sent.setdefault(name, []).append(message)

                scope = {**CHAT, "name": name, serve.MODEL: (SERVED, SETTINGS)}
                await middleware(scope, receive, send)

            await asyncio.gather(*(one(name) for name in scopes))
            assert middleware.admission.state() == {"running": 0, "waiting": 0}

        asyncio.run(run())
        return ran, sent

    def test_each_request_loads_once_the_one_before_it_is_done(self):
        seen = []
        ran, _ = self.drive(lambda ran: seen.append(list(ran)), ["a", "b"])
        assert ran == ["a", "b"]
        assert seen == [[], ["a"]]

    def test_a_load_that_fails_answers_its_request_and_frees_the_slot(self):
        loads = []

        def load(ran):
            loads.append(1)
            if len(loads) == 1:
                raise Refused("the model did not load: no such repo")

        ran, sent = self.drive(load, ["a", "b"])
        assert ran == ["b"]
        assert response_of(sent["a"]) == (
            503,
            {"detail": "the model did not load: no such repo"},
        )

    def test_a_caller_gone_while_its_model_loaded_is_not_served(self):
        import time

        calls = []

        async def receive():
            calls.append(1)
            if len(calls) == 1:
                return {"type": "http.request", "body": b"{}"}
            await asyncio.sleep(0.02)
            return {"type": "http.disconnect"}

        ran, sent = self.drive(lambda ran: time.sleep(0.1), ["a"], receive)
        assert (ran, sent) == ([], {})

    @pytest.mark.parametrize("cancels", [1, 3])
    def test_however_often_a_request_is_cancelled_its_load_keeps_the_slot(
        self, cancels
    ):
        loading, go = threading.Event(), threading.Event()
        events = []

        class Loaded:
            def load(self, model, settings):
                events.append(f"load {model}")
                if model == "a":
                    loading.set()
                    go.wait(5)
                    events.append("a loaded")

        async def app(scope, receive, send):
            events.append(f"serve {scope['name']}")

        async def noop(message):
            pass

        async def run():
            middleware = AdmissionMiddleware(app, Admission(), Loaded())
            a, b = (
                asyncio.create_task(
                    middleware(
                        {**CHAT, "name": name, serve.MODEL: (name, {})}, _stays, noop
                    )
                )
                for name in ("a", "b")
            )
            await asyncio.to_thread(loading.wait, 5)
            for _ in range(cancels):
                a.cancel()
                await asyncio.sleep(0.02)
            assert a.cancelled(), "only its load is still going"
            assert middleware.admission.state() == {"running": 1, "waiting": 1}
            go.set()
            await b

        asyncio.run(run())
        assert events == ["load a", "a loaded", "load b", "serve b"]


class TestLoadedModel:
    """One model at a time, and nothing of the last one left for the next."""

    @pytest.fixture(autouse=True)
    def upstream(self, monkeypatch):
        import importlib

        import mlx.core as mx
        from locus.analysis.mlx import count, held_turns
        from locus.analysis.mlx.image_features import KeptFeatures
        from mlx_vlm import structured

        self.events = []
        self.gib = 1.0
        self.model_gib = 0.0
        self.leaked = 0.0
        self.fails = None
        app = importlib.import_module("mlx_vlm.server.app")

        def unload(group):
            assert group == "text_generation"
            if self.model_gib:
                self.events.append("unload")
                self.gib += self.leaked - self.model_gib
                self.model_gib = 0.0

        def load(model, adapter, model_kind):
            assert (adapter, model_kind) == (None, "text_generation")
            assert not self.model_gib, "a second model beside the first"
            assert structured._llg_tokenizer_cache == {}
            assert self.kept.tokens == 0
            self.events.append(f"load {model}")
            if self.fails:
                raise self.fails
            self.model_gib = 20.0
            self.gib += self.model_gib
            structured._llg_tokenizer_cache[1] = model
            self.kept.tokens = 5

        monkeypatch.setattr(structured, "_llg_tokenizer_cache", {})
        monkeypatch.setattr(app, "_unload_model_cache_group", unload)
        monkeypatch.setattr(app, "get_cached_model", load)
        monkeypatch.setattr(serve, "footprint", lambda: int(self.gib * 2**30))
        monkeypatch.setattr(
            mx, "get_active_memory", lambda: int(self.model_gib * 2**30)
        )
        monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
        monkeypatch.setattr(serve, "UNLOAD_S", 0.2)
        monkeypatch.setattr(
            count, "set_serving_env", lambda env: self.events.append(env["NAME"])
        )
        monkeypatch.setattr(
            held_turns, "reset", lambda min_suffix: self.events.append("drop held")
        )
        self.kept = KeptFeatures(0)
        self.loaded = serve.LoadedModel(self.kept)

    def settings(self, name, context=100):
        return {"family": "qwen3", "env": {"MAX_KV_SIZE": str(context), "NAME": name}}

    def test_a_swap_unloads_and_clears_before_it_loads(self):
        self.loaded.load("a", self.settings("env a"))
        self.loaded.load("a", self.settings("env a"))
        self.loaded.load("b", self.settings("env b", context=200))
        assert self.events == [
            *("env a", "drop held", "load a"),
            *("unload", "env b", "drop held", "load b"),
        ]
        assert self.kept.bound == 200

    def test_the_same_model_on_other_settings_loads_again(self):
        self.loaded.load("a", self.settings("env a"))
        self.loaded.load("a", self.settings("edited"))
        assert self.events[3:] == ["unload", "edited", "drop held", "load a"]

    def test_memory_that_does_not_come_back_refuses_every_load_until_it_does(self):
        self.loaded.load("a", self.settings("env"))
        self.leaked = 15.0
        for _ in range(2):
            with pytest.raises(Refused, match=r"15\.0 GiB of it is still held"):
                self.loaded.load("b", self.settings("env"))
        assert "load b" not in self.events
        self.gib -= 15.0
        self.leaked = 0.0
        self.loaded.load("b", self.settings("env"))
        assert self.events[-1] == "load b"

    def test_memory_a_failed_load_left_refuses_the_next(self):
        self.fails = ValueError("no such repo")
        with pytest.raises(Refused, match="a did not load: ValueError: no such repo"):
            self.loaded.load("a", self.settings("env"))
        self.fails = None
        self.gib += 9.0
        with pytest.raises(Refused, match=r"9\.0 GiB of it is still held"):
            self.loaded.load("a", self.settings("env"))
        self.gib -= 9.0
        self.loaded.load("a", self.settings("env"))
        assert self.loaded.loaded == ("a", self.settings("env"))

    def test_a_failed_load_keeps_none_of_what_had_loaded(self):
        import gc
        import weakref

        class Weights:
            pass

        refs = []

        def failing():
            weights = Weights()
            refs.append(weakref.ref(weights))
            raise ValueError("cut short")

        try:
            failing()
        except ValueError as error:
            self.fails = error
        with pytest.raises(Refused) as refused:
            self.loaded.load("a", self.settings("env"))
        self.fails = None
        gc.collect()
        assert refs[0]() is None
        assert refused.value.__context__ is None


def test_the_footprint_counts_what_this_process_holds():
    """Memory mapped for the test alone: what Python allocates can be memory this process already holds."""
    import mmap

    before = serve.footprint()
    with mmap.mmap(-1, 256 * 2**20) as held:
        for _ in range(256):
            held.write(os.urandom(2**20))
        assert serve.footprint() - before > 200 * 2**20


def test_what_a_swap_rests_on_is_the_pinned_source():
    serve.LoadedModel.verify_upstream()


class TestReservation:
    """After a leased turn that left the server holding its conversation, the slot waits for that lease's next turn: for the reservation's seconds, until a release, and never after a response that did not reach its end."""

    @pytest.fixture(autouse=True)
    def held(self, monkeypatch):
        from locus.analysis.mlx import held_turns

        self.seconds = {}
        self.released = []
        monkeypatch.setattr(
            held_turns,
            "reservation",
            lambda turn: 0.0 if turn is None else self.seconds.get(turn.lease, 0.0),
        )
        monkeypatch.setattr(
            held_turns, "release", lambda lease: self.released.append(lease) or True
        )

    def drive(self, body):
        events, gates = [], {}

        async def app(scope, receive, send):
            name = scope["name"]
            events.append(f"{name}+")
            await gates.setdefault(name, asyncio.Event()).wait()
            await send({"type": "http.response.body", "body": b"x", "more_body": True})
            if not scope.get("left"):
                await send({"type": "http.response.body", "body": b""})
            events.append(f"{name}-")

        middleware = AdmissionMiddleware(app, Admission(), None)

        async def noop(message):
            pass

        def start(name, lease=None, left=False):
            headers = [(b"x-locus-lease", lease.encode())] if lease else []
            scope = {**CHAT, "name": name, "headers": headers, "left": left}
            return asyncio.create_task(middleware(scope, _stays, noop))

        def finish(name):
            gates.setdefault(name, asyncio.Event()).set()

        async def run():
            await body(middleware, start, finish)

        asyncio.run(run())
        return events

    def test_the_leases_next_turn_goes_ahead_of_the_line(self):
        self.seconds["A"] = 30.0

        async def body(middleware, start, finish):
            a1 = start("a1", "A")
            await asyncio.sleep(0.01)
            b = start("b")
            finish("a1")
            await a1
            await asyncio.sleep(0.05)
            assert middleware.admission.state()["reserved"]["lease"] == "A"
            a2 = start("a2", "A")
            finish("a2")
            await a2
            self.seconds.clear()
            await asyncio.sleep(0.01)
            finish("b")
            await b

        assert self.drive(body) == ["a1+", "a1-", "a2+", "a2-", "b+", "b-"]

    def test_the_line_moves_on_when_the_reservation_lapses(self):
        self.seconds["A"] = 0.05

        async def body(middleware, start, finish):
            a1 = start("a1", "A")
            await asyncio.sleep(0.01)
            b = start("b")
            finish("a1")
            finish("b")
            await asyncio.gather(a1, b)

        assert self.drive(body) == ["a1+", "a1-", "b+", "b-"]

    def test_a_release_ends_the_reservation(self):
        self.seconds["A"] = 30.0

        async def body(middleware, start, finish):
            a1 = start("a1", "A")
            await asyncio.sleep(0.01)
            b = start("b")
            finish("a1")
            await a1
            await asyncio.sleep(0.02)
            assert not middleware.admission.serving
            assert middleware.admission.end_lease("A")
            finish("b")
            await asyncio.wait_for(b, 1)

        assert self.drive(body) == ["a1+", "a1-", "b+", "b-"]
        assert self.released == ["A"]

    def test_a_response_that_did_not_reach_its_end_reserves_nothing(self):
        self.seconds["A"] = 30.0

        async def body(middleware, start, finish):
            a1 = start("a1", "A", left=True)
            await asyncio.sleep(0.01)
            b = start("b")
            finish("a1")
            finish("b")
            await asyncio.wait_for(asyncio.gather(a1, b), 1)
            assert "reserved" not in middleware.admission.state()

        assert self.drive(body) == ["a1+", "a1-", "b+", "b-"]


class TestPreprocessSerializer:
    def test_concurrent_preprocess_is_serialized(self, monkeypatch):
        """Upstream runs _cpu_preprocess on each request's own thread against
        one shared processor; the HF tokenizers Rust core forbids concurrent
        use. The boot-time serializer must reduce caller-thread concurrency
        to 1.
        """
        import time
        from threading import Thread

        from locus.analysis.mlx.serve import install_preprocess_serializer
        from mlx_vlm.server import generation

        in_flight = {"n": 0, "max": 0}

        def slow_preprocess(self, *args, **kwargs):
            in_flight["n"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["n"])
            time.sleep(0.02)
            in_flight["n"] -= 1
            return {"input_ids": [1]}

        monkeypatch.setattr(
            generation.ResponseGenerator, "_cpu_preprocess", slow_preprocess
        )
        dummy = object.__new__(generation.ResponseGenerator)

        def storm():
            threads = [
                Thread(
                    target=generation.ResponseGenerator._cpu_preprocess, args=(dummy,)
                )
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        storm()
        assert in_flight["max"] > 1, "test harness failed to produce overlap"

        in_flight["max"] = 0
        install_preprocess_serializer()
        storm()
        assert in_flight["max"] == 1


class TestEmbedStep:
    def _install(self, monkeypatch, seen):
        import mlx.core as mx
        from locus.analysis.mlx import patching
        from locus.analysis.mlx.serve import install_embed_step
        from mlx_vlm.server import generation, openai

        def encode(self, raw_inputs, images=None, apc_semantic_hash=None):
            from locus.analysis.mlx import image_features

            seen["pixels_at_encode"] = "pixel_values" in raw_inputs
            seen["upstream_cache"] = self.vision_cache
            # What the served family's per-image encode reports as it runs inside the step.
            image_features.last_encode.update(seen.get("encodes", {}))
            return raw_inputs["input_ids"], {"inputs_embeds": mx.zeros((1, 2, 4))}

        # The stand-in encode has its own source, so the pin is lifted for it; the pin
        # itself is the drift test's subject.
        monkeypatch.setattr(patching, "expect_source", lambda *a, **k: None)
        monkeypatch.setattr(generation.ResponseGenerator, "_gpu_embed", encode)
        monkeypatch.setattr(openai, "_chat_usage_chunk", openai._chat_usage_chunk)
        install_embed_step()
        return generation.ResponseGenerator

    def test_pixel_arrays_leave_the_inputs_once_encoded(self, monkeypatch):
        import mlx.core as mx

        seen = {}
        generator = self._install(monkeypatch, seen)
        raw_inputs = {
            "input_ids": mx.array([[1, 2]]),
            "pixel_values": mx.zeros((8, 4)),
            "pixel_values_videos": mx.zeros((8, 4)),
            "image_grid_thw": mx.array([[1, 2, 2]]),
        }
        dummy = object.__new__(generator)
        _, gen_kwargs = generator._gpu_embed(dummy, raw_inputs, None)

        assert seen["pixels_at_encode"]
        assert set(raw_inputs) == {"input_ids", "image_grid_thw"}
        assert "inputs_embeds" in gen_kwargs

    def test_the_step_is_timed_with_its_image_count(self, monkeypatch):
        import mlx.core as mx
        from locus.analysis.mlx import serve

        monkeypatch.setattr(serve, "embed_step", {})
        generator = self._install(monkeypatch, {})
        dummy = object.__new__(generator)
        generator._gpu_embed(dummy, {"input_ids": mx.array([[1, 2]])}, None)
        assert serve.embed_step["images"] == 0

        generator._gpu_embed(
            dummy,
            {"input_ids": mx.array([[1, 2]]), "pixel_values": mx.zeros((8, 4))},
            ["a.png", "b.png"],
        )
        assert serve.embed_step["images"] == 2
        assert serve.embed_step["seconds"] >= 0

    def test_the_step_says_how_many_images_it_encoded(self, monkeypatch):
        import mlx.core as mx
        from locus.analysis.mlx import image_features, serve

        monkeypatch.setattr(serve, "embed_step", {})
        monkeypatch.setattr(image_features, "last_encode", {"images": 9, "encoded": 9})
        seen = {}
        generator = self._install(monkeypatch, seen)
        dummy = object.__new__(generator)
        generator._gpu_embed(dummy, {"input_ids": mx.array([[1, 2]])}, None)
        assert serve.embed_step["encoded"] == 0, (
            "an earlier request's count is not this one's"
        )

        seen["encodes"] = {"images": 31, "encoded": 4}
        generator._gpu_embed(
            dummy,
            {"input_ids": mx.array([[1, 2]]), "pixel_values": mx.zeros((8, 4))},
            ["a.png"] * 31,
        )
        assert serve.embed_step["images"] == 31
        assert serve.embed_step["encoded"] == 4

    def test_upstreams_feature_cache_is_out_of_the_step(self, monkeypatch):
        import mlx.core as mx

        seen = {}
        generator = self._install(monkeypatch, seen)
        dummy = object.__new__(generator)
        dummy.vision_cache = object()
        generator._gpu_embed(
            dummy,
            {"input_ids": mx.array([[1, 2]]), "pixel_values": mx.zeros((8, 4))},
            ["a.png"],
        )
        assert seen["upstream_cache"] is None

    def test_the_usage_chunk_carries_the_steps_time_in_its_timings(self, monkeypatch):
        import json
        from types import SimpleNamespace

        from locus.analysis.mlx import serve
        from mlx_vlm.server import openai

        monkeypatch.setattr(serve, "embed_step", {})
        self._install(monkeypatch, {})
        metrics = SimpleNamespace(
            rate=20.0,
            generation_tps=20.0,
            token_times=[],
            cached_tokens=0,
            prompt_tps=500.0,
            peak_memory=1.5,
        )

        def timings():
            chunk = openai._chat_usage_chunk("id", "model", metrics, 1000, 40)
            return json.loads(chunk.model_dump_json())["timings"]

        assert "embed_ms" not in timings(), "no request has embedded"
        serve.embed_step.update(seconds=53.26, images=27)
        sent = timings()
        assert sent["embed_ms"] == pytest.approx(53260.0)
        assert sent["prompt_ms"] == pytest.approx(2000.0)
        assert sent["predicted_ms"] == pytest.approx(2000.0)

    def test_refuses_boot_on_upstream_source_drift(self, monkeypatch):
        from locus.analysis.mlx import serve
        from mlx_vlm.server import generation

        monkeypatch.setattr(serve, "EXPECTED_GPU_EMBED_SHA256", "0" * 64)
        before = generation.ResponseGenerator._gpu_embed
        with pytest.raises(Refused, match="upstream drift"):
            serve.install_embed_step()
        assert generation.ResponseGenerator._gpu_embed is before


class TestGpuTracking:
    @pytest.fixture(autouse=True)
    def restore_upstream(self):
        from mlx_vlm.server import generation, openai

        request_class = generation.QueuedGenerationRequest
        generate = generation.ResponseGenerator.generate
        run = generation.ResponseGenerator._run_impl
        get = openai.get_cached_model
        yield
        generation.QueuedGenerationRequest = request_class
        generation.ResponseGenerator.generate = generate
        generation.ResponseGenerator._run_impl = run
        openai.get_cached_model = get
        serve.PLACE.set(None)

    @staticmethod
    def _install(monkeypatch, admission, generate):
        """Track a stand-in for upstream's generate, for a request that holds the slot: it has its own source, so the pin is lifted for it; the pin itself is the drift test's subject."""
        from locus.analysis.mlx import patching
        from mlx_vlm.server import generation

        monkeypatch.setattr(patching, "expect_source", lambda *a, **k: None)
        monkeypatch.setattr(generation.ResponseGenerator, "generate", generate)
        serve.install_gpu_tracking(admission)
        admission._holder = object()
        serve.PLACE.set(admission._holder)
        return object.__new__(generation.ResponseGenerator)

    def test_a_request_counts_from_generate_to_its_first_terminal_message(
        self, monkeypatch
    ):
        from queue import Queue

        from mlx_vlm.server import generation

        admission = Admission()
        seen = {}

        def generate(self, prompt):
            seen["while_preprocessing"] = admission._working
            rqueue = Queue()
            seen["request"] = generation.QueuedGenerationRequest(
                rqueue=rqueue, raw_inputs={}, prompt_tokens=1, args=None
            )
            return rqueue

        worker = self._install(monkeypatch, admission, generate)
        rqueue = generation.ResponseGenerator.generate(worker, "prompt")
        assert seen["while_preprocessing"] == 1, (
            "counted from the start of generate, before any request is built"
        )
        assert admission._working == 1, "still counted once generate has queued it"

        request = seen["request"]
        request.rqueue.put(generation.GenerationContext(uid=0, prompt_tokens=1))
        request.rqueue.put("a token")
        assert admission._working == 1, "context and tokens are not the end"

        request.rqueue.put(None)
        assert admission._working == 0
        request.rqueue.put(None)
        assert admission._working == 0, "a second terminal message is not a second drop"
        assert [rqueue.get_nowait() for _ in range(4)][-2:] == [None, None], (
            "every message still reaches the caller"
        )

    def test_generate_raising_before_it_builds_a_request_counts_nothing(
        self, monkeypatch
    ):
        admission = Admission()

        def generate(self, prompt):
            raise ValueError("prompt too long")

        worker = self._install(monkeypatch, admission, generate)
        from mlx_vlm.server import generation

        with pytest.raises(ValueError, match="prompt too long"):
            generation.ResponseGenerator.generate(worker, "prompt")
        assert admission._working == 0

    def test_a_failure_the_loop_reports_drops_the_request_once(self, monkeypatch):
        """The loop's insert failure puts the exception on the rqueue, and generate re-raises it to the caller: the request leaves the count once, by its terminal message."""
        from queue import Queue

        from mlx_vlm.server import generation

        admission = Admission()

        def generate(self, prompt):
            rqueue = Queue()
            request = generation.QueuedGenerationRequest(
                rqueue=rqueue, raw_inputs={}, prompt_tokens=1, args=None
            )
            request.rqueue.put(RuntimeError("insert failed"))
            raise rqueue.get_nowait()

        worker = self._install(monkeypatch, admission, generate)
        with pytest.raises(RuntimeError, match="insert failed"):
            generation.ResponseGenerator.generate(worker, "prompt")
        assert admission._working == 0

    def test_the_loops_error_path_drops_the_request_once(self, monkeypatch):
        from queue import Queue

        from mlx_vlm.server import generation

        admission = Admission()
        built = []

        def generate(self, prompt):
            built.append(
                generation.QueuedGenerationRequest(
                    rqueue=Queue(), raw_inputs={}, prompt_tokens=1, args=None
                )
            )

        worker = self._install(monkeypatch, admission, generate)
        generation.ResponseGenerator.generate(worker, "a")
        generation.ResponseGenerator.generate(worker, "b")
        assert admission._working == 2

        first, second = built
        first.rqueue.put(RuntimeError("step failed"))
        first.rqueue.put(None)
        assert admission._working == 1, "the error path sends the exception, then None"
        second.rqueue.put(None)
        assert admission._working == 0

    def test_refuses_boot_on_upstream_source_drift(self, monkeypatch):
        from mlx_vlm.server import generation

        monkeypatch.setitem(
            serve.EXPECTED_GPU_LIFECYCLE_SHA256, "ResponseGenerator._step", "0" * 64
        )
        before = generation.QueuedGenerationRequest
        with pytest.raises(Refused, match="upstream drift"):
            serve.install_gpu_tracking(Admission())
        assert generation.QueuedGenerationRequest is before

    def test_upstream_work_of_a_request_that_is_over_never_starts(self, monkeypatch):
        """A thread that only now begins its part of a request whose slot has gone to another: it neither looks its model up, which would swap it in, nor generates."""
        from mlx_vlm.server import generation, openai

        admission, ran = Admission(), []
        monkeypatch.setattr(
            openai, "get_cached_model", lambda *args: ran.append("model")
        )
        worker = self._install(
            monkeypatch, admission, lambda self, prompt: ran.append("generate")
        )
        openai.get_cached_model("m", None)
        assert ran == ["model"] and admission._working == 0

        admission._holder = object()
        with pytest.raises(RuntimeError, match="no longer holds the slot"):
            openai.get_cached_model("m", None)
        with pytest.raises(RuntimeError, match="no longer holds the slot"):
            generation.ResponseGenerator.generate(worker, "prompt")
        assert ran == ["model"] and admission._working == 0

    @pytest.mark.parametrize("dies_of", ["RuntimeError", "KeyboardInterrupt"])
    def test_the_server_ends_when_its_gpu_thread_dies(self, dies_of):
        """In a process of its own, on a thread running upstream's own _run. A loop that returns, as a stopped one does, leaves the server up."""
        code = f"""
import threading, time
from locus.analysis.mlx import patching, serve
from mlx_vlm.server.generation import ResponseGenerator as Generator

died = False
def loop(self):
    if died:
        raise {dies_of}("the driver")

patching.expect_source = lambda *a, **k: None
Generator._run_impl = loop
serve.install_log_handler()
serve.install_gpu_tracking(serve.Admission())
for died in (False, True):
    generator = object.__new__(Generator)
    thread = threading.Thread(target=generator._run)
    thread.start()
    thread.join()
    print("still up", flush=True)
"""
        done = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert (done.returncode, done.stdout) == (1, "still up\n")
        assert "the GPU thread died" in done.stderr
        assert f"{dies_of}: the driver" in done.stderr

    def test_the_slot_waits_out_a_request_the_gpu_still_holds(self):
        """The response ends — a caller disconnected — while the GPU loop still works on the request: the next request is admitted only when the loop drops it, signalled from the loop's own thread."""
        admission = Admission()
        events = []

        async def inner(scope, receive, send):
            events.append((scope["name"], "enter"))
            if scope["name"] == "dead":
                admission.start_work()

        middleware = AdmissionMiddleware(inner, admission, None)

        async def noop_send(message):
            pass

        async def storm():
            dead = asyncio.create_task(
                middleware({**CHAT, "name": "dead"}, _stays, noop_send)
            )
            await asyncio.sleep(0.01)
            nxt = asyncio.create_task(
                middleware({**CHAT, "name": "next"}, _stays, noop_send)
            )
            await asyncio.sleep(0.05)
            assert events == [("dead", "enter")], "the next request is not admitted"
            assert dead.done(), "nothing of the request's is left to be cancelled"
            assert admission.state() == {"running": 1, "waiting": 1}
            gpu = threading.Thread(target=admission.end_work)
            gpu.start()
            gpu.join()
            await asyncio.gather(dead, nxt)

        asyncio.run(storm())
        assert events == [("dead", "enter"), ("next", "enter")]
        assert admission.state() == {"running": 0, "waiting": 0}

    def test_the_slot_frees_at_once_when_the_gpu_holds_nothing(self):
        admission = Admission()
        middleware = AdmissionMiddleware(
            lambda s, r, x: asyncio.sleep(0), admission, None
        )

        async def noop_send(message):
            pass

        async def run():
            await asyncio.wait_for(middleware(CHAT, _stays, noop_send), 1)

        asyncio.run(run())
        assert not middleware.admission.serving

    @pytest.mark.parametrize("ending", ["cancelled", "returns"])
    def test_a_thread_that_starts_late_does_nothing_during_the_next_request(
        self, ending
    ):
        """The thread was handed its request's context before the request ended, and begins its work only once another request holds the slot."""
        admission = Admission()
        late, begin, refused = [], threading.Event(), []

        async def inner(scope, receive, send):
            if scope["name"] == "gone":

                def work():
                    begin.wait(5)
                    try:
                        admission.start_work()
                    except RuntimeError as why:
                        refused.append(str(why))

                late.append(asyncio.create_task(asyncio.to_thread(work)))
                if ending == "cancelled":
                    await asyncio.Event().wait()
                return
            assert admission.serving
            begin.set()
            await late[0]
            assert admission._working == 0

        middleware = AdmissionMiddleware(inner, admission, None)

        async def noop_send(message):
            pass

        async def run():
            gone = asyncio.create_task(
                middleware({**CHAT, "name": "gone"}, _stays, noop_send)
            )
            await asyncio.sleep(0.05)
            gone.cancel()
            await asyncio.wait({gone})
            await middleware({**CHAT, "name": "next"}, _stays, noop_send)

        asyncio.run(run())
        assert len(refused) == 1 and "no longer holds the slot" in refused[0]
        assert admission.state() == {"running": 0, "waiting": 0}


class TestUpstreamSamplerTripwire:
    def test_batched_sampler_draws_from_exactly_the_claimed_fields(self):
        """The cards may claim top_k and not min_p because upstream's batched sampler is built from temperature/top_p/top_k/seed, beside three filters of its own that no card claims. When this fails, re-verify Sampling (cards.py) against the new sampler."""
        import inspect

        from mlx_vlm.server.generation import _PositionedTargetSampler

        params = set(
            inspect.signature(_PositionedTargetSampler.__init__).parameters
        ) - {"self"}
        assert params == {
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "top_n_sigma",
            "p_less",
            "typical_p",
        }


class TestThinkingBudgetDecodePipeline:
    """A thinking budget must not cost the decode-ahead pipeline. mlx-vlm 0.6.4 through 0.6.14 materialized the just-dispatched forward on every token whenever a budget was armed — an unconditional per-token mx.eval that collapsed decode to lockstep, ~3ms/token at every context depth — and the pinned release handles the forced `\\n</think>` close lazily (mx.where + async_eval) instead. Every analysis request arms a budget, so a regression here is a silent decode slowdown; these tests pin the property on upstream's own GenerationBatch.next so it surfaces at upgrade time."""

    class FakeTokenizer:
        VOCAB: ClassVar[dict] = {"\n": [10], "</think>": [99], "<think>": [98]}

        def encode(self, text, add_special_tokens=False):
            return self.VOCAB[text]

    @staticmethod
    def make_batch(planned):
        import mlx.core as mx
        from mlx_vlm.generate.ar import GenerationBatch
        from mlx_vlm.utils import ThinkingBudgetCriteria

        batch = object.__new__(GenerationBatch)
        batch.uids = [0]
        batch._num_tokens = [0]
        batch.max_tokens = [10_000]
        batch.stop_criteria = lambda tok: False
        batch.thinking_budget_criteria = [
            ThinkingBudgetCriteria(
                tokenizer=TestThinkingBudgetDecodePipeline.FakeTokenizer(),
                thinking_budget=2,
                thinking_start_token="<think>",
                thinking_end_token="</think>",
                enable_thinking=True,
            )
        ]
        batch._next_tokens = mx.array([planned[0]], dtype=mx.int32)
        feed = iter(planned[1:] + [0])

        def step():
            tokens = batch._next_tokens.tolist()
            batch._next_tokens = mx.array([next(feed)], dtype=mx.int32)
            return tokens, None, None, None

        batch._step = step
        batch.filter = lambda keep: None
        return batch

    def test_never_syncs_and_the_forced_close_lands(self, monkeypatch):
        """One walk of the whole budget lifecycle: `<think>` opens thinking, the budget is spent, and the forced `\\n</think>` close must overwrite the next two sampled tokens — with mx.eval never called at any step, forced close included."""
        import mlx.core as mx
        from mlx_vlm.generate.ar import GenerationBatch

        evals = []
        real_eval = mx.eval

        def spying_eval(*args, **kwargs):
            evals.append(args)
            return real_eval(*args, **kwargs)

        monkeypatch.setattr(mx, "eval", spying_eval)
        # Budget 2: 98 opens thinking, 5 and 6 spend the budget, 7 exceeds it,
        # and the forced 10, 99 close must overwrite the sampled 41 and 42.
        batch = self.make_batch([98, 5, 6, 7, 41, 42, 43])
        seen = [GenerationBatch.next(batch)[0].token for _ in range(7)]
        assert seen == [98, 5, 6, 7, 10, 99, 43]
        assert evals == [], (
            "upstream GenerationBatch.next synced the decode-ahead pipeline while a "
            "thinking budget was armed — the per-token lockstep stall is back; "
            "re-validate before shipping this mlx-vlm version"
        )


def test_a_full_serve_log_rolls_under_the_running_server(tmp_path):
    """In a process that says everything into the log its starter opened, as the server does: past Python's streams too, what it says next is in a new file, the full one kept beside it."""
    code = (
        relocating(tmp_path, tmp_path / "lock")
        + """
import os, sys
from locus.analysis.mlx import paths, serve

paths.LOG_MAX_BYTES = 100
for said in ("a" * 99, "b", "c"):
    os.write(1, said.encode())
    serve.roll_own_log()
sys.stderr.write("d")
"""
    )
    log = tmp_path / "data" / "mlx" / "serve.log"
    log.parent.mkdir(parents=True)
    with open(log, "ab") as said:
        subprocess.run(
            [sys.executable, "-c", code], check=True, stdout=said, stderr=said
        )
    assert log.read_text() == "cd"
    assert log.with_name("serve.log.1").read_text() == "a" * 99 + "b"


@pytest.mark.parametrize("log_rolls", [True, False])
def test_a_requests_memory_is_let_go_and_its_error_kept_whatever_its_logs_do(
    monkeypatch, caplog, log_rolls
):
    """The buffer cache is cleared when the request's own record of its memory fails, and when the serve log cannot roll, which is said and changes nothing of how the request ended."""
    import mlx.core as mx
    from locus.analysis.mlx import paths, telemetry

    class Telemetry:
        request_id = "r"

        def __init__(self, request_id):
            pass

        def end(self):
            if log_rolls:
                raise OSError("no memory log")
            return {"max_system_wired_gib": 1, "end": {}}

    def unrolled(log):
        raise OSError("no room")

    async def inner(scope, receive, send):
        if not log_rolls:
            raise RuntimeError("the request's own")

    cleared = []
    monkeypatch.setattr(telemetry, "MemoryTelemetry", Telemetry)
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: None)
    if not log_rolls:
        monkeypatch.setattr(paths, "LOG_MAX_BYTES", 0)
        monkeypatch.setattr(paths, "roll_if_full", unrolled)
    ends = (OSError, "no memory log") if log_rolls else (RuntimeError, "the request")
    with pytest.raises(ends[0], match=ends[1]):
        run_asgi(serve.TelemetryMiddleware(inner), CHAT, [])
    assert cleared == [True]
    assert ("the serve log did not roll" in caplog.text) is not log_rolls


class TestHeifDecode:
    def test_pil_opens_heic_after_install(self, tmp_path):
        """The server is handed bare file paths and loads them with PIL, which cannot open
        HEIC/HEIF on its own; install_heif_decode registers the codec process-wide, so a
        round-trip through a real .heic file proves the wiring."""
        from locus.analysis.mlx.serve import install_heif_decode
        from PIL import Image

        install_heif_decode()
        import pillow_heif

        heic = tmp_path / "image.heic"
        pillow_heif.from_pillow(Image.new("RGB", (32, 24), "red")).save(heic)
        with Image.open(heic) as image:
            assert image.size == (32, 24)


def test_a_client_sends_the_runtime_it_loaded_though_its_disk_changes(monkeypatch):
    """Its code is what it imported, which an update on disk after its first request does not change; the server's own check reads the disk afresh."""
    serve.loaded_runtime.cache_clear()
    monkeypatch.setattr(serve, "runtime", lambda: "loaded")
    assert serve.loaded_runtime() == "loaded"
    monkeypatch.setattr(serve, "runtime", lambda: "updated")
    assert serve.loaded_runtime() == "loaded"
    admission = serve.AdmissionMiddleware(None, None, None, started_on="loaded")
    assert admission.unlike().endswith(serve.RESTART)
    serve.loaded_runtime.cache_clear()


class TestCardDerivation:
    def test_gemmas_card_states_its_channel_markers(self):
        from locus.analysis.mlx.serve import serving_env
        from locus.analysis.model.cards import local_card

        env = serving_env(local_card("gemma-4-26b-a4b-6bit"))
        assert env["MLX_VLM_THINKING_START_TOKEN"] == "<|channel>"
        assert env["MLX_VLM_THINKING_END_TOKEN"] == "<channel|>"
        qwen = serving_env(local_card("qwen3.6-35b-a3b-6bit"))
        assert "MLX_VLM_THINKING_START_TOKEN" not in qwen


BOOT_UNTIL_SERVING = """
from pathlib import Path
import mlx.core as mx
import uvicorn
from locus.analysis.mlx import lifecycle, serve
from locus.evidence import root

# The deployment its cards are read from is the test's own, at its cwd (own_deployment, in this
# process).
root.SOURCE = Path.cwd().resolve()

serve.install_log_handler = lambda: None
serve._wired_cap_bytes = lambda: 2**30
mx.set_wired_limit = lambda cap: None
mx.set_memory_limit = lambda cap: None
lifecycle.claim = lambda: None
uvicorn.run = lambda app, uds: print("serving")
serve.main()

from locus.analysis.mlx import count, shared_kv_attention
from locus.analysis.model.cards import local_card

# Its check runs on the GPU; test_shared_kv_attention proves it.
shared_kv_attention.differs_from_mlx = lambda context_tokens, gpu: None
for name in ("gemma-4-26b-a4b-6bit", "qwen3.6-35b-a3b-6bit", "gemma-4-26b-a4b-6bit"):
    card = local_card(name)
    count.set_serving_env(serve.serving_env(card))
    if card.family == "gemma4":
        serve.prepare_gemma4(card.model, serve.settings(card))
print("prepared")
"""


def test_the_boot_and_each_load_install_every_patch_for_real(tmp_path, monkeypatch):
    """The boot in a process of its own with every family's patches, then what each load adds, one after another, the models' files (and Gemma 4's canonical template) from this machine's Hugging Face cache; only the GPU's limits and its check, the lifecycle and serving are stubbed. A patch whose own source check finds another patch already applied refuses. It boots in a deployment of its own holding the shipped declarations, so it never reads or writes a real deployment's, wherever the suite runs."""
    repo = Path(__file__).resolve().parents[4]
    own_deployment(tmp_path, monkeypatch)
    shutil.copytree(repo / "config", tmp_path / "config")
    # The deployment it boots in is the test's own, the lock too.
    boot = relocating(tmp_path, tmp_path / "lock") + BOOT_UNTIL_SERVING
    done = subprocess.run(
        [sys.executable, "-c", boot],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        cwd=tmp_path,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split()[-2:] == ["serving", "prepared"]


def test_every_supported_family_has_its_patches():
    from typing import get_args

    from locus.analysis.model.cards import Family

    assert set(serve.FAMILY_PATCHES) == set(get_args(Family))


def test_the_boot_installs_every_patch_before_it_serves(monkeypatch):
    """Each patch is proven where it lives; this proves the boot runs every one, every family's among them, before the server takes a request, so a dropped install call cannot pass the suite. The account's one server is claimed before anything else, the imports included; every family keeps its image features in the one set a load resets; and the server listens on its socket and nowhere else."""
    import mlx.core as mx
    import uvicorn
    from locus.analysis.mlx import (
        chat_turns,
        fused_attention,
        gemma4,
        held_turns,
        image_features,
        lifecycle,
        paths,
        presence_penalty,
        tool_calls,
    )
    from mlx_vlm.server import app as server_app

    installed, kept = [], []

    def recording(name):
        def record(*args, **kwargs):
            installed.append(name)
            if name.endswith("install_image_features"):
                kept.extend(args)

        return record

    ours = [(lifecycle, "claim"), (serve, "require_extra")]
    patches = [
        (held_turns, "verify_upstream"),
        (serve.LoadedModel, "verify_upstream"),
        (serve, "install_heif_decode"),
        (serve, "install_preprocess_serializer"),
        (serve, "install_embed_step"),
        (serve, "install_prompt_recording"),
        (presence_penalty, "install_presence_penalty"),
        (chat_turns, "install_chat_turns"),
        (tool_calls, "install_tool_calls"),
        (image_features, "install_image_features"),
        (fused_attention, "install_fused_attention"),
        (gemma4, "install_reasoning_markers"),
        (gemma4, "install_image_features"),
        (gemma4, "install_image_scatter"),
        (gemma4, "install_image_aligned_prefill"),
        (serve, "install_gpu_tracking"),
        (held_turns, "install_held_turns"),
    ]
    names = [f"{owner.__name__}.{name}" for owner, name in [*ours, *patches]]
    for (owner, name), full in zip([*ours, *patches], names, strict=True):
        monkeypatch.setattr(owner, name, recording(full))
    monkeypatch.setattr(serve, "install_log_handler", lambda: None)
    monkeypatch.setattr(serve, "_wired_cap_bytes", lambda: 2**30)
    monkeypatch.setattr(mx, "set_wired_limit", lambda cap: None)
    monkeypatch.setattr(mx, "set_memory_limit", lambda cap: None)
    added = {}
    monkeypatch.setattr(
        server_app,
        "add_middleware",
        lambda kind, **kwargs: added.update({kind: kwargs}),
    )
    monkeypatch.setattr(
        uvicorn, "run", lambda app, **listens: installed.append(listens)
    )

    serve.main()

    assert installed == [*names, {"uds": str(paths.socket_path())}]
    shared = added[AdmissionMiddleware]["loaded"].kept
    assert kept == [shared, shared] and kept[0] is kept[1] is shared


@pytest.fixture
def prepared(monkeypatch):
    """prepare_gemma4 with what it installs replaced by fakes: the calls they get, and the difference the shared-KV check reports."""
    from locus.analysis.mlx import gemma4, held_turns, shared_kv_attention

    calls, difference = {}, []
    monkeypatch.setenv("PREFILL_STEP_SIZE", "2048")
    monkeypatch.setattr(
        gemma4, "install_processor_contract", lambda: calls.update(processor=True)
    )
    monkeypatch.setattr(gemma4, "prefill_step", lambda model, default: 2 * default)
    monkeypatch.setattr(
        held_turns, "reset", lambda min_suffix: calls.update(min_suffix=min_suffix)
    )

    def checked(context_tokens):
        calls["context"] = context_tokens
        return difference[0] if difference else None

    monkeypatch.setattr(shared_kv_attention, "install_shared_kv_attention", checked)
    settings = {
        "family": "gemma4",
        "env": {"PREFILL_STEP_SIZE": "2048", "MAX_KV_SIZE": "1000"},
    }
    return calls, difference, lambda: serve.prepare_gemma4("m", settings)


def test_a_gemma_load_sets_its_own_step_and_checks_its_own_context(prepared):
    calls, _, prepare = prepared
    prepare()
    assert os.environ["PREFILL_STEP_SIZE"] == "4096"
    assert calls == {"processor": True, "min_suffix": 4096, "context": 1000}


def test_a_shared_kv_difference_is_served_on_mlx_and_logged(prepared, caplog):
    """Where the shared-KV kernels do not give mlx's bits, the load goes on, serving through mlx's own kernel, and the log names the difference."""
    _, difference, prepare = prepared
    difference.append("7 of 8192 output values differ")
    with caplog.at_level("INFO", logger=serve.logger.name):
        prepare()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "not installed" in warnings[0] and "7 of 8192" in warnings[0]
    assert "mlx's own kernel" in warnings[0]
