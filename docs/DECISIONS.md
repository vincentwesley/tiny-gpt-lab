# Decisions

- **No ML library; hand-written forward and backward passes.** The page is about seeing how a transformer learns, the bundle stays small (about 99 KB of JS), and every gradient is checked by a finite-difference test.
- **CPU first, WebGPU later.** The tracker said to build the CPU path first. A blocked 4x4 matrix-multiply kernel made training about 2.5 times faster, which was enough for the finish line. WebGPU would need GPU-less test browsers to fall back anyway.
- **Character-level tokens, up to 256 different characters.** Matches the tracker idea and keeps the vocabulary small enough for pasted text. Characters outside the training vocabulary are skipped in prompts.
- **Two sizes: Tiny (2 layers, 48 wide, about 62,000 weights) and Small (3 layers, 64 wide).** Tiny learns visibly within a minute on a phone-class CPU.
- **Learning rate 0.003 with 20 warm-up steps.** 0.006 and 0.01 were tried on Shakespeare and were not better.
- **Held-back loss on a fixed 10% slice, every 50 steps,** shown as squares on the chart so overfitting is visible.
- **Stop at 3,000 steps.** Keeps a forgotten tab from running the fan forever; Start over resets.
- **Training in a Web Worker, in about 100 ms chunks,** so Pause reacts quickly and the page never freezes.
- **Bundled texts are served from the same site** so the strict CSP needs no outside hosts.
- **Cloudflare Pages through its Git integration,** as the tracker asks, so there is no deploy workflow in GitHub Actions. `wrangler.jsonc` from the starter is kept for an optional `npx wrangler deploy`. Pages does not use it (it has no `pages_build_output_dir`), and may print a note saying it skipped the file, which is harmless.
