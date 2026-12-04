# Locus analysis

The model layer: the evidence read into grounded, cited findings. An analysis composes an evidence window over a named slice set, drives a vision model over the event stream and screenshots, and lands a timestamp-cited answer whose citations open the replay. The `locus` CLI lives here.

`locus --help` lists the commands and `locus <command> --help` documents each one's flags — the CLI is the only authoritative account of what exists. A command hands back one line, the address of the log it says everything into, then the log's own body when the whole of it is small — a log ends with its run's result, so the tail of a long log is the answer, and a log that stops short of one is a run that died; the exceptions are `browse`, whose replies are a page being looked at, and an analysis run, which hands back its directory and says everything into the `analysis.log` inside, echoed the same way when small.

## Install

`./install.sh` from the deployment root: it syncs the workspace, installs the distillation's bun dependencies, links `locus` onto PATH pointing at the workspace env, and installs the Chromium that `browse` and the screenshot renderer drive (the Python dependency does not fetch the binary). Both run it with Chromium's sandbox on, which on Linux takes a user that is not root and unprivileged user namespaces; a container commonly lacks one, and the renderer refuses there, naming what the sandbox needs. Idempotent — re-run it after a dependency change and the linked CLI picks it up. `bun` must be on PATH: the CLI runs bun scripts.

The bucket is read through the `locus` commands, which self-serve their credentials from `store/.env` — nothing exported, nothing configured. For the rare job none of them covers, generic S3 tooling (aws, rclone) can reach the same bucket: `install.sh` writes an `~/.aws` `[profile locus]` with the same credentials, opt-in per invocation via `--profile locus`, never a default. `.venv/bin/locus-r2-credentials --help` carries the profile text; `uninstall.sh` removes the profile.

## The analysis and its record

An analysis directory in `analyses/` beside the db is one analysis run — `locus analyze --run`, or `run` from code (Analyses as code, below): named by the UTC moment it ran, to the microsecond (first, so the family sorts chronologically), then what it analyzed. Two analyses over the same subject are different artifacts by design. An analysis is written once: created fresh, failing loud rather than overwriting — its contents are the evidence for a finding, so a rerun makes a new one.

```
analyses/{utc-stamp}_{visitor}-{disambiguator}[_plusN]/  one analysis: occasion, then subject — and the
                                                     address the run hands back
    analysis.log                                     everything the run said as it went
    window.json                                      the machine manifest — question, clock anchor, slice table
    N_answer_input.txt  N_answer_response.txt  N_answer_meta.json
    N_answer_thoughts.txt                            when the backend exposed the call's thoughts
    screenshots/{label}_{activity|pulled}_screenshot_{ms}.png
```

The answer is the record itself: the final `N_answer_response.txt` — the cited answer and, when the model wrote one, the meta section addressed to whoever tunes the system, exactly as the wire returned them. Thoughts the backend exposed go in that call's `N_answer_thoughts.txt`. `window.json` carries everything a reader wants beside the answer: the question, the absolute clock the cited offsets anchor to, and the slice table.

Every model call leaves its files in the analysis dir: `N_<label>_input.txt` (the entire interpolated input as sent, roles delimited, each tool's declaration and the response schema as the backend's wire carries them, images as markdown links resolving from where the file sits, each earlier assistant turn's thoughts as a link to that call's thoughts file), `N_<label>_response.txt` (the reply: its text and the tool calls it made), `N_<label>_thoughts.txt` when the backend exposed thoughts, `N_<label>_meta.json` (config, usage, wall-clock elapsed, error). A failed call leaves its input and its meta, with the error.

## Analyses as code

Work over several analyses is a Python script over `locus.analysis.analyses`; its docstring is the reference.

## Model backends

Each model has a card, one file in `config/cards/` under the deployment root, and the card's `conversation` picks its backend: `gemini`, or `openai-compatible`. `model/cards.py` says what a valid card of each is. On both, the model's context is the only limit on how many screenshots a call can carry. To add a backend, read `model/factory.py`, which says what one must be and what adding one takes.

- **Gemini-direct** — Google's [Interactions API](https://ai.google.dev/gemini-api/docs/interactions), which holds the conversation on Google's side. Screenshots upload through the [Files API](https://ai.google.dev/gemini-api/docs/files). Spends money on every call, inside the deployment's spend walls (Counting and pricing, below).
- **local** — an OpenAI-compatible server sharing a filesystem: images travel as file paths, nothing is re-encoded. A call to the bundled mlx server (The local server, below) spends nothing.

## Counting and pricing

- **Counts are exact, and computed fresh each time.** A price counts the model-payload a run would send. A local card is counted on this machine without its server running, but from the model's files, so it can be priced only once they are on this machine: `locus-mlx-chat` downloads them (Run, below). A Gemini card's text is counted by Gemini's own free `countTokens`, and each screenshot at the flat cost of its tier; the count leaves out only the request's tool declaration (about 100 tokens).
- **Never budget against bytes or characters.** Noise collapse makes byte size anti-correlated with event-stream size: a slice many times larger on disk can project to a small fraction of the tokens.
- **An analysis is priced against turn 1** — the only turn that exists before anything runs. What the model will think, write, or ask to see cannot be counted before they have been asked, so it is not counted: an analysis fits when its turn-1 model-payload comes in under `headroom` × the model's context, and the rest of the context is left for the later turns (`headroom` declared on each card beside `context_tokens`, because the room the later turns need differs by card).
  Every turn after the first is measured exactly, at the wire, against the context genuinely left — when the model pulls screenshots mid-call, the engine serves what fits and tells them plainly what did not. On every card, what is left counts the next reply's output ceiling as spent, so a turn that fills the rest still leaves its answer room.
  The local backend counts each request before it is sent, and refuses loud when it would not fit the card's context.
- **An oversized model-payload is refused with its price.** The bare `locus analyze` invocation is the price report — exact tokens, context percentage, per-slice standalone prices — and a run whose model-payload out-prices the budget is refused with that report attached.
  When one slice alone out-prices the budget, the report enumerates the slice's route-boundary pieces, each priced and addressable as `<slice>#<k>`, so the agent picks a coherent piece by structure, never by milliseconds.
- **Screenshot spend has two owners.** The activity-screenshot interval — a flag on `locus analyze` — thins the pushed screenshots on either backend.
  What each screenshot costs on the wire is the model card's (its file in `config/cards/`), which declares one value for activity-screenshots and one for pulled screenshots; a pull can show any moment, pushed or not.
  A local card's `image_tokens` is the token count of one screenshot of each kind, at any viewport: the renderer draws each screenshot at the largest size whose cost fits that value, and the file on disk is what is sent. A value outside what the model's processor encodes, from its smallest image to its largest, is refused the first time the processor sizes an image.
  A Gemini card's `media_resolution` names a flat-priced resolution tier per kind. Gemini sizes each screenshot to its tier itself, so the screenshot is rendered at the viewport's own pixels.
- **Selection is the agent's; composition is the engine's.** Which slices deserve the model's read, and how to whittle an over-priced analysis, is judgment informed by the price report; `analyze` composes the chosen set into one evidence window.
- **A window is any slice set on one shared clock.** Each named slice is labeled S1..Sn in time order — the label a window-local abbreviation of the slice id — and slices may overlap in time — a second tab, concurrent visitors — their offsets genuinely overlapping on the one clock rather than being serialized apart.
  Any subset is a legal window: a seam between named slices gets a mechanical gap statement in the evidence, like the window's edges.
  A single-slice window cites bare offsets (`[MM:SS.mmm]`); a multi-slice window's evidence and citations carry the slice label (`[S2 04:31.220]`).
  `window.json` carries the slice table (label → visitor, slice, bounds), so resolving a citation to a replay is a table lookup: the label names the recorder slice, window_start_ts + offset is the absolute moment a replay page's `#t=` fragment takes. Wall-clock is never an address — the agent keeps addressing by slice ids.
- **Billed spend is walled and ledgered.** A card that declares a `pricing` block (in its file in `config/cards/`, USD per million tokens; thinking bills at the output rate) has every generation call governed: before the request goes to the wire, the deployment's declared caps — `config/spend.toml`, USD caps over UTC calendar periods, the shipped file's own comment naming the keys — are checked against the ledger, and a reached cap refuses loud, naming the cap, the recorded spend, and the declaration to edit; after the call, the spend lands in `spend.jsonl` beside the db, computed from the call's persisted usage × the declared prices.
  The declaration ships with the repo carrying a default weekly cap, so a fresh clone is walled from its first paid call; the file is the only truth — what it declares is the walls, and an operator who wants no walls deletes the caps.
  The check is check-then-spend: one in-flight call can carry spend past a cap, and the next paid call refuses.
  Every Gemini card declares prices; the shipped local cards declare none and spend nothing.
  The spend block of `locus status` reports each period's spend against its cap, and on a priced model the price report states the turn-1 input dollars — to budget a multi-analysis investigation, do the arithmetic yourself over those two surfaces.
- **Declared prices are the record; the registry is the check.** Enforcement reads only the card's declared prices.
  They are verified best-effort against LiteLLM's public price registry wherever a price is stated (the price report, the first billed call of a process, `locus doctor`) — fetched at most once per UTC day per deployment, loud on a mismatch with both numbers, and honestly `unverified` when the model is unlisted or the registry unreachable.

## Grounding

The oracle (`oracle.py` over `ground/`) is a parked proof of concept: nothing invokes it, and it is not expected to be used as shipped, standalone or otherwise. It scores a finished analysis — the answer decomposed into typed claims, each judged against the screenshots and events in the span it cites — running offline against what the analysis left behind.

## The local server (mlx)

A thin layer over the upstream [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) OpenAI-compatible server, at `src/locus/analysis/mlx/`.
Each local card (`config/cards/qwen3.6-35b-a3b-6bit.toml`, `config/cards/gemma-4-26b-a4b-6bit.toml`) owns which repo and context the server loads. One server serves them all, with one model loaded at a time, and swaps to whichever the next request names.
Images travel as plain absolute paths on the shared filesystem, so request size never bounds visual context, and nothing leaves the machine.

Apple Silicon only (MLX), installed as the `mlx` extra: `uv sync --extra mlx` at the deployment root.

### Run

```sh
sudo sysctl iogpu.wired_limit_mb=<mb>   # the operator's dial — set from what the machine tolerates
uv run locus-mlx-chat --model qwen3.6-35b-a3b-6bit --prompt "say hello"   # once per model: it downloads the model first
```

There is nothing to start. The first process that needs the server starts it: a run on a local card, or `locus-mlx-chat`. It stays up, the last model it served in memory, until you stop it, so the next run on that model doesn't load it again, or encode again any screenshot the server has kept. The `locus analyze --run` result, and a script or `locus-mlx-chat` as it exits, say that it's still up.

`scripts/stop-server.sh` kills the user account's server, whichever deployment's it is, with whatever it is serving, and returns once it is dead. A run still going starts another when it next sends a request.

A user account runs one server at a time: two resident models is a state a machine does not recover from. The server is its deployment's: it runs that deployment's code and Python environment, serves only its runs, each on what its own card says, and refuses a run with other server settings (`SERVER_ENV`). A run from another deployment in the account is refused while it is up, with how to stop it. The server reads some of its code only as it needs it, such as a model's code at its first load, so once the deployment's code, packages or Python change under it, it refuses every request and says to stop it: stop it before you update. The server does not start with the sysctl unset. A run whose server cannot start is refused with the end of what it logged.

The sysctl is the ceiling on the memory MLX wires. MLX wires what it allocates up to it, so it is a cap and never a reservation; the OS cannot reclaim the wired portion while the GPU works, and gets it back once the GPU idles.

The server listens on a Unix socket, `data/mlx/socket` under the deployment root. That directory, which only its owner can open, also holds the server's logs. The lock that keeps an account to one server is `.cache/locus/mlx-server.lock` in the account's home folder. Don't delete either, or anything in the directory, while a server runs. A run is refused when the socket's path is longer than macOS allows (103 bytes). The server answers only Locus's own requests, at `/v1/chat/completions`, `/health` and `/locus/release`. Each chat request carries its card's settings in a header, `x-locus-settings`, and is served on them. Any other route is refused, and so is a chat request without its settings or setting an option the server doesn't support; the refusal says why.

Liveness and footprint come from `GET /health`, which carries the live memory snapshot — never from `ps`: a resident model's memory is wired and compressed out of the process's resident set, so RSS reads a fraction of the true size.

```sh
curl --unix-socket data/mlx/socket http://locus/health
```

`locus analyze` runs against this server whenever its model is a local card — the deployment's default when the roster card marked `default = true` is local (the change-deployment skill carries the choice), or a local card an invocation names with `--model`.

To probe a model directly — check it loads and answers, try a prompt, watch a schema come back:

```sh
uv run locus-mlx-chat --model <card name> --prompt "what is in /abs/path/image.png?"
uv run locus-mlx-chat --model <card name> --prompt "count the vowels in banana" \
    --json-schema '{"type":"object","properties":{"vowels":{"type":"integer"}}}'
uv run locus-mlx-chat --model <card name> --prompt "say hello" --verbose   # the whole body: usage, timings
```

One prompt, one reply, exit. An image path anywhere in the prompt is sent as an image. It sends no sampling values, so what comes back is raw upstream behavior, not what the cards ask for.

**Out of memory fails the request.** When a request's forward pass needs more than the dial, Metal fails its command buffer. The analysis fails with Metal's error (`[METAL] Command buffer execution failed: Insufficient Memory`), and the server goes on to the next request.
Nothing on the server or in `locus analyze` predicts it (§ Throughput, caching, concurrency).
Cut what was sent — fewer slices, a wider `--screenshot-interval`, a route-boundary piece — or lower the headroom in the card's file so the context the card admits is one this dial serves. A window that still fails after the cuts an operator's question can bear is a model that does not fit this machine.

**An error mlx-vlm doesn't catch ends the server**, and every request it has fails with a connection error; `data/mlx/serve.log` says `the GPU thread died`, and why. The next run or request starts another server.

**Thermals are the operator's, like the dial.** A heavy window is minutes of saturated GPU, and a long unattended run is many back to back. This layer ships no fan or thermal management. If you run unattended, put your own GPU-temp-driven fan control in front of these runs (restored to auto on exit); throttling shows up in the per-request telemetry.

### Throughput, caching, concurrency

**Where the time goes.** A call to the server is an embed step, which builds the prompt's embeddings and encodes its images, then the prefill, then the decode. The call's `meta.json` carries each one's milliseconds in its usage, under `timings` (`embed_ms`, `prompt_ms`, `predicted_ms`), with the prefill's and the decode's token rates. Budget heavy windows from your own deployment's timings: the prefill slows as context grows, and the embed step grows with the screenshots it has to encode.

**What a later turn costs.** The server keeps each image it encodes, up to one context of image tokens, and holds one analysis's conversation between its turns, so a pull or repair turn usually encodes and prefills only what it adds. If another request was served in between, that turn prefills the whole conversation again, and if another model was, it encodes every image again too. `prompt_tokens_details.cached_tokens` in the call's usage says how much was reused. A held conversation stays in memory until its analysis ends or another request is served.

**One request at a time.** Send requests freely, for any of the local models: the server serves one at a time, first come, first served, with no cap on the line, and swaps models whenever the next request names another. Every swap reads a whole model from disk, so run one model's analyses before another's; `data/mlx/serve.log` gives each load's seconds. After a turn that leaves its conversation held, it keeps the GPU for that analysis's next turn, for at most as long as its prefills took, or until the analysis ends. Analyses running at once therefore usually run one after another, and one that never sends its next turn holds up the line for at most that long. When a caller disconnects, the next request still waits until the GPU has let go of theirs. Serving two requests at once would cost more than it returns. While an analysis waits it holds no browser, only the model's processor and tokenizer, which analyses run from one script share.

**Memory.** Whether a request fits is never checked. Its peak can't be projected from its tokens, from any config, or from other requests' peaks. The only gates are on context: pricing before the send, and the server's own check. `timings.peak_memory` (in 10⁹ bytes) is that request's own peak, counting only what mlx has live: the weights, the conversation's cache, the kept images and the request's working memory. It leaves out mlx's buffer cache and the machine's wired memory, which `data/mlx/memory.jsonl` records through every request.

**What to read when something is slow or wrong:**

- The analysis's `analysis.log` says which phase it's in (waiting for admission, prefilling, generating) and the server's id for the request, which its `meta.json` carries as `server_request`.
- `data/mlx/serve.log` has a line per request under that id: its time from admission to the end of its response, its embed step, how many of its images were encoded, and its memory. That time also covers tokenizing the request and loading its images. mlx-vlm's own lines use a different id: its `Prefill completed` and `Decode completed` lines give each one's `elapsed`, but its `Prefill started` line comes before the embed step, so don't time a prefill from it. The log also names each model loaded, each conversation held or reused, and each tool call the server repaired or couldn't read. A call it couldn't read is left out of the reply. As a Gemma 4 model loads, the log warns when it will decode through mlx's own kernel, which is slower at long context.
- `data/mlx/memory.jsonl` has the memory readings through each request, under the same id. It and `serve.log` each roll once full and keep one earlier log beside it, with `.1` added to its name.
- `data/mlx/rendered_prompt.txt` is the latest request's prompt exactly as its template rendered it, so you can see where each part and image landed.
- `GET /health` gives the loaded model, the live memory snapshot and, under `admission`, the request being served, how many are waiting, which analysis the GPU is kept for and for how long, and the conversation it's holding.

### Configuration

Each local card states the model and every sampling value analysis sends. Every request also carries what its card says of how the model is loaded: its family, its context and its thinking markers. The server loads the model on exactly that and reads no card itself, so what it serves is what analysis requested and priced. An edit to a card takes effect at the next run; one already going is served on the card it read. A changed family, context or thinking markers loads the model again. `model` is a Hub repo id or a local directory, a relative one resolved against the deployment root. To serve something else, add a card.

The server's own settings, the same for every model, are `SERVER_ENV` in `src/locus/analysis/mlx/serve.py`. The server and the count both clear any other mlx-vlm setting that changes token counts, so one set in the shell changes neither.

Locus patches mlx-vlm as the server starts and as a Gemma 4 model loads, and pins the mlx-vlm code its patches and its token counts depend on. When an upgrade changes that code, the server refuses to start, a model refuses to load or a local card refuses to be priced, naming what changed and what to check again. `serve.py`'s docstring lists the patches and where each one is explained.

## Tests

`uv run pytest` from `analysis/` runs the hermetic suites, by kind in `tests/unit/`, `tests/integration/` and `tests/functional/`. `tests/unit/mlx/` covers the server layer offline, and is collected only when the `mlx` extra is installed.

The tests that need the model server are in `model_server_tests/`, which the default run leaves out; `uv run pytest model_server_tests --card <card name>` runs them on that local card, **free**, the analysis engine end to end among them, starting the server as any run does. A test of one family's behavior runs only on a card of that family.
