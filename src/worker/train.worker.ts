import { MODEL_SIZES, Trainer } from "../model/trainer";
import {
  AUTO_SAMPLE_EVERY,
  AUTO_SAMPLE_ID,
  MAX_STEPS,
  VAL_EVERY,
  type FromWorker,
  type LossPoint,
  type ToWorker,
} from "./protocol";

/** The worker's global scope, typed without pulling the WebWorker lib into the DOM build. */
interface WorkerScope {
  postMessage(message: FromWorker, transfer: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToWorker>) => void) | null;
}
const scope = self as unknown as WorkerScope;

let trainer: Trainer | null = null;
let running = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let autoSeed = 1;

const post = (msg: FromWorker, transfer: Transferable[] = []) => scope.postMessage(msg, transfer);

function fail(err: unknown): void {
  running = false;
  post({ type: "error", message: err instanceof Error ? err.message : String(err) });
}

/** Trains for about a frame's worth of time, reports, then yields so messages get through. */
function loop(): void {
  timer = null;
  if (!trainer || !running) return;
  try {
    const points: LossPoint[] = [];
    let val: LossPoint | null = null;
    const t0 = performance.now();
    let steps = 0;
    while (performance.now() - t0 < 100 && trainer.step < MAX_STEPS) {
      const loss = trainer.trainStep();
      steps++;
      points.push({ step: trainer.step, loss });
      if (trainer.step % VAL_EVERY === 0 && trainer.hasValidation) {
        val = { step: trainer.step, loss: trainer.validationLoss() };
      }
      if (trainer.step % AUTO_SAMPLE_EVERY === 0) {
        const prompt = "\n";
        const text = trainer.generate(prompt, 200, 0.8, autoSeed++);
        post({ type: "sample-result", id: AUTO_SAMPLE_ID, step: trainer.step, text, prompt, skipped: [] });
        break;
      }
    }
    const seconds = (performance.now() - t0) / 1000;
    const done = trainer.step >= MAX_STEPS;
    if (done) running = false;
    post({ type: "progress", points, val, stepsPerSec: seconds > 0 ? steps / seconds : 0, running, done });
    if (running) timer = setTimeout(loop, 0);
  } catch (err) {
    fail(err);
  }
}

scope.onmessage = (e) => {
  const msg = e.data;
  try {
    switch (msg.type) {
      case "setup": {
        running = false;
        const size = MODEL_SIZES.find((s) => s.id === msg.sizeId) ?? MODEL_SIZES[0];
        trainer = new Trainer({ text: msg.text, size, seed: msg.seed });
        const c = trainer.config;
        post({
          type: "ready",
          vocabSize: c.vocabSize,
          params: trainer.model.numParams,
          blockSize: c.blockSize,
          nLayer: c.nLayer,
          nHead: c.nHead,
          hasValidation: trainer.hasValidation,
        });
        break;
      }
      case "start":
        if (!trainer || trainer.step >= MAX_STEPS) return;
        running = true;
        if (timer === null) timer = setTimeout(loop, 0);
        break;
      case "pause":
        running = false;
        if (timer !== null) clearTimeout(timer);
        timer = null;
        if (trainer) post({ type: "progress", points: [], val: null, stepsPerSec: 0, running: false, done: trainer.step >= MAX_STEPS });
        break;
      case "sample": {
        if (!trainer) return;
        const text = trainer.generate(msg.prompt, msg.length, msg.temperature, msg.seed);
        post({ type: "sample-result", id: msg.id, step: trainer.step, text, prompt: msg.prompt, skipped: trainer.tokenizer.unknown(msg.prompt) });
        break;
      }
      case "attention": {
        if (!trainer) return;
        const { chars, maps } = trainer.attention(msg.prompt);
        const transfer = maps.flat().map((m) => m.buffer);
        post({ type: "attention-result", id: msg.id, step: trainer.step, chars, maps }, transfer);
        break;
      }
    }
  } catch (err) {
    fail(err);
  }
};
