# Tiny GPT Lab

Train a small GPT-style language model in your browser, on a text you pick, and watch it learn.

**Live:** not yet; run it with `npm ci --ignore-scripts && npm run dev` · **Stage:** finished; only real bugs get fixed

![Tiny GPT Lab training on Shakespeare: the loss falls and the samples go from noise to words](docs/demo.gif)

Pick a text (Shakespeare, 32,000 baby names, or paste your own), press **Train**, and a real character-level transformer starts learning in your browser tab. You see:

- **A live loss curve**, with a held-back slice of the text so you can tell learning from memorising.
- **Samples every 100 steps**, so you watch it go from random letters to names, words and play-like lines. You can also give it a start and a temperature and ask it to write.
- **Attention maps for every head**, showing which earlier characters each head looks at when it guesses the next one.

Nothing leaves your device: there is no server, no account and no tracking. Training runs in a Web Worker so the page stays responsive.

![Attention maps for four heads after 600 steps on Shakespeare](docs/attention.png)

## How it works

The model is a small GPT-2 style decoder written from scratch in TypeScript, with an explicit forward and backward pass for each layer, in the style of Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) (MIT).

| | Tiny (default) | Small |
|---|---|---|
| Layers | 2 | 3 |
| Heads | 4 | 4 |
| Embedding width | 48 | 64 |
| Context | 48 characters | 64 characters |
| Batch | 8 | 8 |

- **Tokens:** one token per character found in the text (up to 256).
- **Training:** AdamW (learning rate 0.003 with a 20-step warm-up, weight decay 0.01), gradient clipping at 1.0, a 90/10 split between training and held-back text, up to 3,000 steps.
- **Speed:** a blocked matrix-multiply kernel gives about 12 steps a second for the Tiny model even in a headless test browser on a shared cloud machine. On Shakespeare the loss falls from about 4.2 (random guessing) to about 2.3 in the first minute.
- **Correctness:** every gradient is checked against finite differences in `tests/gradcheck.test.ts`, and the trainer has known-answer tests (it must learn a repeating pattern exactly).

## Run it locally

You need Node.js 24 (see `.nvmrc`).

```bash
npm ci --ignore-scripts
npm run dev            # open the printed local address
```

Checks:

```bash
npm run check          # typecheck + lint + unit tests
npm run build          # outputs dist/
npm run check:budgets  # bundle size limits, after build
npm run test:e2e       # Playwright browser tests (desktop and 375 px phone width)
```

The first browser test run needs `npx playwright install chromium`.

## Deploy

It is a static site. Cloudflare Pages builds it from this repo with build command `npm run build` and output folder `dist`. `public/_headers` ships a strict Content Security Policy with no outside hosts. The one-time setup is in `docs/NEEDS-VIN.md`.

## Secrets and network

None. The app makes no calls to other sites, uses no analytics and stores only your theme choice in `localStorage`. The two bundled texts are served from the same site, and fonts are self-hosted. Text you paste stays in your browser.

## Texts

- **Shakespeare:** the "tiny Shakespeare" collection from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) (repo licence MIT; Shakespeare's plays are public domain).
- **Baby names:** `names.txt` from Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) (MIT), drawn from US Social Security Administration baby name data (public data).

Full details in `THIRD_PARTY_NOTICES.md`.

## Licence

MIT for the code (see `LICENSE`). The credits card art and the Vin's Atelier logo are all rights reserved (see `NOTICE.md`).

Provided as is, without warranty.

## Credits

Designed and built by Vin, Vin's Atelier (https://vwesley.dev). The model code follows the structure of [llm.c](https://github.com/karpathy/llm.c) by Andrej Karpathy (MIT). Logo by @portus_workstation / @wason25_pz (Instagram); the logo is all rights reserved (see NOTICE.md), not covered by the MIT licence.
