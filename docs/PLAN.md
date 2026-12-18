# Plan

## Goal
A static web page where a small character-level transformer trains in the browser on a chosen text, writes samples and shows attention per head. Finish line (from the tracker): live at a public URL with a README and a demo GIF. Once that is met, only fix real bugs.

## Architecture
- `src/model/` (no DOM, no framework): tokenizer, layers with explicit forward and backward passes, the `GPT` class (one flat Float32Array for weights and one for gradients), AdamW, sampling, and `Trainer`, which owns the data split, training steps, validation loss, generation and attention maps.
- `src/worker/`: a Web Worker that owns the `Trainer`. It trains in chunks of about 100 ms, posts progress, writes a sample every 100 steps and works out held-back loss every 50 steps. `protocol.ts` types every message.
- `src/ui/`: canvas drawing for the loss chart and attention heatmaps, plus small formatting helpers.
- `src/main.ts`: the page controller (pick text, train, pause, start over, write, show attention).
- `public/texts/`: the two bundled texts, served from the same site.

## MVP scope (done)
1. Pick Shakespeare, baby names or your own text; pick Tiny or Small.
2. Train, pause, resume and start over; a live loss chart with held-back loss and the random-guessing line.
3. Automatic samples every 100 steps; write on demand with a start and a temperature.
4. Attention heatmaps for every head of a chosen layer, on any short text.
5. Dark and light themes, phone width, keyboard and screen reader labels, the house credits card.

## Milestones
- M1 (done): model, gradients checked, trainer learns a known pattern.
- M2 (done): worker training, loss chart, samples.
- M3 (done): attention maps, polish, browser tests, README and demo GIF.
- M4 (Vin): connect the repo to Cloudflare Pages (see NEEDS-VIN.md). That meets the finish line.

## Later ideas (only if Vin asks; past the finish line)
- WebGPU kernels for larger models.
- Save and load a trained model in the browser.
- More bundled texts (for example public-domain Singapore or Pokémon-style text with a clear licence).
