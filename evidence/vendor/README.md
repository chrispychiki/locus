# Vendored replay assets

Vendoring rule: latest published version that (a) clears the 48h supply-chain cooldown and (b) demonstrably works in our harness. Record the npm publish date when updating. The replayer is the same rrweb release as the recorder's `@rrweb/record` and the `@rrweb/types` the constants are generated from, and `distill/mirror.js` transcribes its rebuild, so all of them are upgraded together.

- `rrweb-replay-2.2.1.min.js/.css` — @rrweb/replay 2.2.1 UMD (`dist/replay.umd.min.cjs`, `dist/style.min.css`; published 2026-11-06); local screenshot renderer harness (render.py).
- `rrweb-player-2.2.1.min.js/.css` — rrweb-player 2.2.1 UMD (`dist/rrweb-player.umd.min.cjs`, `dist/style.min.css`; published 2026-11-06); the embeddable replay component (replay.py). On every update, verify the player actually mounts and plays a real slice, not just loads: a broken build can render the player's frame with nothing in it and no error.
