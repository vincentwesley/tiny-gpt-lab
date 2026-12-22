# Handover

Updated 18 Dec 2026.

## State
The MVP is built and every check in docs/ACCEPTANCE.md passes. It waits on Vin to merge the draft PR and connect the repo to Cloudflare Pages (docs/NEEDS-VIN.md). Once live, the tracker's finish line is met and only real bugs should be fixed.

## How to resume
1. Read CLAUDE.md, this file and docs/next-session.md.
2. `npm ci --ignore-scripts`, then `npm run check && npm run build && npm run check:budgets && npm run test:e2e`.
3. In a cloud container without Playwright's browser download, set `PW_CHROMIUM_PATH` to a local Chromium (playwright.config.ts reads it).

## Known issues
- Training speed depends on the device's CPU. The Small model is about 3 times slower than Tiny.
- Prompts can only use characters that appear in the training text; others are skipped.
- No WebGPU path (a later idea, past the finish line).

## Done and verified
- Character-level GPT with hand-written forward and backward passes; gradients checked against finite differences.
- Training in a Web Worker with pause, resume, start over and a 3,000-step stop.
- Live loss chart with held-back loss and the random-guessing line.
- Automatic samples every 100 steps; writing on demand with a start and a temperature.
- Attention heatmaps for every head of each layer, on any short text.
- Bundled Shakespeare and baby names texts, plus your own pasted text; all credited.
- Dark and light themes, 375 px phone width, axe clean, reduced motion respected.
- README with demo GIF (docs/demo.gif) and attention picture.

## Not done, and why
- Not live yet: deploying to production needs Vin's own Cloudflare account and his yes.
- WebGPU: not needed for the finish line; headless test browsers have no GPU.
- Save and load a trained model: past the finish line.

## Needs Vin
- Merge the draft PR, then connect Cloudflare Pages. Exact steps in docs/NEEDS-VIN.md.
