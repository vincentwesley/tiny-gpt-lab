/**
 * Ties the tokenizer, model, optimizer and data together. No DOM: the Web Worker
 * drives this, and so do the Node tests.
 */
import { AdamW, clipGradNorm } from "./adamw";
import { GPT, type AttentionMaps, type GPTConfig, type Precision } from "./gpt";
import { mulberry32 } from "./rng";
import { sampleToken } from "./sample";
import { MIN_TEXT_CHARS, type ModelSize } from "./sizes";
import { CharTokenizer } from "./tokenizer";

export { MIN_TEXT_CHARS, MODEL_SIZES, type ModelSize } from "./sizes";

export interface TrainerOptions {
  text: string;
  size: ModelSize;
  seed?: number;
  learningRate?: number;
  warmupSteps?: number;
  precision?: Precision;
  /** Share of the text held back to measure validation loss (0 to 0.5). */
  valFraction?: number;
}

export class Trainer {
  readonly tokenizer: CharTokenizer;
  readonly model: GPT;
  readonly config: GPTConfig;
  readonly batchSize: number;
  step = 0;
  private readonly optimizer: AdamW;
  private readonly train: Int32Array;
  private readonly val: Int32Array;
  private readonly rand: () => number;
  private readonly lr: number;
  private readonly warmup: number;
  private readonly inputs: Int32Array;
  private readonly targets: Int32Array;

  constructor(opts: TrainerOptions) {
    const { text, size } = opts;
    const seed = opts.seed ?? 1337;
    this.tokenizer = CharTokenizer.fromText(text);
    const ids = this.tokenizer.encode(text);
    if (ids.length < MIN_TEXT_CHARS) throw new RangeError(`Please use at least ${MIN_TEXT_CHARS} characters of text.`);
    const blockSize = Math.min(size.blockSize, Math.floor(ids.length / 4));
    this.config = {
      vocabSize: this.tokenizer.vocabSize,
      blockSize,
      nLayer: size.nLayer,
      nHead: size.nHead,
      nEmbd: size.nEmbd,
    };
    this.batchSize = size.batchSize;
    const valFraction = Math.min(Math.max(opts.valFraction ?? 0.1, 0), 0.5);
    let split = Math.floor(ids.length * (1 - valFraction));
    if (ids.length - split < blockSize + 1) split = ids.length; // too short to hold some back
    this.train = ids.subarray(0, split);
    this.val = ids.subarray(split);
    this.model = new GPT(this.config, opts.precision ?? "f32");
    this.model.init(seed);
    this.optimizer = new AdamW(this.model.numParams, opts.precision ?? "f32");
    this.rand = mulberry32(seed ^ 0x9e3779b9);
    this.lr = opts.learningRate ?? 3e-3;
    this.warmup = opts.warmupSteps ?? 20;
    this.inputs = new Int32Array(this.batchSize * blockSize);
    this.targets = new Int32Array(this.batchSize * blockSize);
  }

  get hasValidation(): boolean {
    return this.val.length > this.config.blockSize + 1;
  }

  private fillBatch(source: Int32Array, B: number, T: number, rand: () => number): void {
    const maxStart = source.length - T - 1;
    for (let b = 0; b < B; b++) {
      const start = Math.floor(rand() * (maxStart + 1));
      for (let t = 0; t < T; t++) {
        this.inputs[b * T + t] = source[start + t];
        this.targets[b * T + t] = source[start + t + 1];
      }
    }
  }

  learningRateAt(step: number): number {
    return step < this.warmup ? (this.lr * (step + 1)) / this.warmup : this.lr;
  }

  /** One optimisation step. Returns the training loss on this batch. */
  trainStep(): number {
    const B = this.batchSize;
    const T = this.config.blockSize;
    this.fillBatch(this.train, B, T, this.rand);
    const loss = this.model.forward(this.inputs, this.targets, B, T);
    this.model.zeroGrad();
    this.model.backward();
    clipGradNorm(this.model.gradsFlat, 1);
    this.optimizer.step(this.model.paramsFlat, this.model.gradsFlat, this.learningRateAt(this.step));
    this.step++;
    return loss;
  }

  /** Mean loss over a few fixed held-back batches (same batches every call, so the curve is fair). */
  validationLoss(batches = 4): number {
    if (!this.hasValidation) return NaN;
    const B = this.batchSize;
    const T = this.config.blockSize;
    const rand = mulberry32(42);
    let sum = 0;
    for (let i = 0; i < batches; i++) {
      this.fillBatch(this.val, B, T, rand);
      sum += this.model.forward(this.inputs, this.targets, B, T);
    }
    return sum / batches;
  }

  /** Continues `prompt` by `length` characters. */
  generate(prompt: string, length: number, temperature: number, seed: number): string {
    const rand = mulberry32(seed);
    const T = this.config.blockSize;
    let ids = Array.from(this.tokenizer.encode(prompt));
    if (ids.length === 0) ids = [this.startToken()];
    const out: number[] = [];
    for (let i = 0; i < length; i++) {
      const ctx = ids.slice(-T);
      this.model.forward(ctx, null, 1, ctx.length);
      const next = sampleToken(this.model.probsAt(0, ctx.length - 1), temperature, rand);
      ids.push(next);
      out.push(next);
    }
    return this.tokenizer.decode(out);
  }

  /** A newline if the text has one (a natural "start"), else the first character. */
  private startToken(): number {
    const nl = this.tokenizer.encode("\n");
    return nl.length ? nl[0] : 0;
  }

  /** Attention weights for a prompt, cut to the block size. Returns the characters used too. */
  attention(prompt: string): { chars: string[]; maps: AttentionMaps } {
    const ids = Array.from(this.tokenizer.encode(prompt)).slice(0, this.config.blockSize);
    if (ids.length === 0) return { chars: [], maps: [] };
    this.model.forward(ids, null, 1, ids.length);
    return { chars: ids.map((id) => this.tokenizer.chars[id]), maps: this.model.attentionMaps() };
  }
}
