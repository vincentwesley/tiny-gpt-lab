/** Messages between the page and the training worker. */

export type ToWorker =
  | { type: "setup"; text: string; sizeId: string; seed: number }
  | { type: "start" }
  | { type: "pause" }
  | { type: "sample"; id: number; prompt: string; length: number; temperature: number; seed: number }
  | { type: "attention"; id: number; prompt: string };

export interface LossPoint {
  step: number;
  loss: number;
}

export type FromWorker =
  | {
      type: "ready";
      vocabSize: number;
      params: number;
      blockSize: number;
      nLayer: number;
      nHead: number;
      hasValidation: boolean;
    }
  | { type: "progress"; points: LossPoint[]; val: LossPoint | null; stepsPerSec: number; running: boolean; done: boolean }
  | { type: "sample-result"; id: number; step: number; text: string; prompt: string; /** Characters of the start the model has never seen: left out of what it read. */ skipped: string[] }
  | { type: "attention-result"; id: number; step: number; chars: string[]; maps: Float32Array[][] }
  | { type: "error"; message: string };

/** Training stops by itself after this many steps, to spare the battery. */
export const MAX_STEPS = 3000;
/** How often (in steps) the worker measures validation loss and writes an automatic sample. */
export const VAL_EVERY = 50;
export const AUTO_SAMPLE_EVERY = 100;
/** id used for samples the worker writes on its own. */
export const AUTO_SAMPLE_ID = -1;
