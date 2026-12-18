# Acceptance checks

All must pass from a fresh clone (`npm ci --ignore-scripts`).

| Check | Command | What it proves |
|---|---|---|
| Types | `npm run typecheck` | No type errors |
| Lint | `npm run lint` | House lint rules |
| Gradients | `npm test` (tests/gradcheck.test.ts) | Every one of the 16 weight tensors' gradients matches finite differences (relative error under 1e-5) |
| Layers | `npm test` (tests/layers.test.ts) | Attention rows sum to 1 and never look ahead; softmax is stable; AdamW and clipping give known answers; sampling respects temperature |
| Trainer | `npm test` (tests/trainer.test.ts) | Learns a repeating pattern and then writes it exactly; same seed gives the same result; rejects text that is too short |
| UI helpers | `npm test` (tests/format.test.ts) | Labels, number formats and chart ticks |
| Build and size | `npm run build && npm run check:budgets` | Builds to dist/; JS under 120 KB, CSS under 80 KB |
| Main flow | `npm run test:e2e` (e2e/app.spec.ts) | On desktop and at 375 px: training on baby names drops loss below 3.0, writes a sample at step 100, shows 4 head maps for each of 2 layers, pause and resume work, a prompt is continued, own text trains, short text is refused, Start over clears |
| House | `npm run test:e2e` (e2e/house.spec.ts, e2e/logo.spec.ts) | Axe clean in both themes, same-origin requests only, no sideways scroll at 375 px, reduced motion respected, logo sign-off works |

Last full run: 18 Dec 2026, all 40 unit tests and all 40 browser tests passed.
