# Research

Searched on 18 Dec 2026.

## Similar projects
- Transformer Explainer (Polo Club, Georgia Tech): https://github.com/poloclub/transformer-explainer. Runs a pre-trained GPT-2 in the browser to explain the parts. Inference only, no training. Good reference for explaining attention in plain words.
- homemade-gpt-js (Oleksii Trekhleb): https://github.com/trekhleb/homemade-gpt-js. A small GPT in TensorFlow.js. Trains in the browser, but pulls in a full ML library.
- WebGPT (Will DePue's idea, forks such as https://github.com/josephrocca/WebGPT): GPT inference on WebGPU. Inference only.
- tabgpt: https://github.com/jbingen/tabgpt and microgpt.js (https://huggingface.co/spaces/webml-community/microgpt.js): small GPTs in JavaScript.
- llm.c (Andrej Karpathy): https://github.com/karpathy/llm.c. GPT-2 training in plain C with hand-written backward passes. The clearest reference for a dependency-free trainer, so the layer code here follows its structure (credited in THIRD_PARTY_NOTICES.md).

## What makes this one stand out
Most browser demos either run a pre-trained model (no learning to watch) or hide training inside a big library. Tiny GPT Lab trains from zero with no ML library, shows held-back loss so learning is honest, samples as it goes, and shows every head's attention on text you type.

## Libraries considered
- TensorFlow.js, webgpu-torch (https://www.npmjs.com/package/webgpu-torch), js-pytorch (https://github.com/aiworkspace/js-pytorch): would save code but add hundreds of KB and hide the maths that the page is meant to show. Not used.
- WebGPU: headless test browsers in the cloud have no GPU, and the Tiny model already trains at about 12 steps a second on the CPU. Left for later (see PLAN.md).

## Training texts
- Tiny Shakespeare from https://github.com/karpathy/char-rnn (public domain plays).
- names.txt from https://github.com/karpathy/makemore (MIT; SSA public data).
- Project Gutenberg could not be reached from the build machine, so no Gutenberg texts were added.

## Hosting
- Cloudflare Pages Git integration: https://developers.cloudflare.com/pages/configuration/git-integration/github-integration/ and build settings: https://developers.cloudflare.com/pages/configuration/build-configuration/
- Every file is well under the 25 MiB per-file limit (largest is shakespeare.txt at 1.1 MB).

## Tooling
- Playwright with the house e2e specs (axe accessibility, no overflow at 375 px, reduced motion).
- Worth installing later: nothing needed. The playwright and frontend-design Claude Code plugins would help a future design pass.
