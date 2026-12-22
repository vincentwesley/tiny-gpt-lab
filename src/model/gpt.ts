/**
 * A small GPT (decoder-only transformer) with explicit forward and backward passes.
 * Layout and order of operations follow llm.c's CPU reference (MIT, Andrej Karpathy).
 * Pure TypeScript with no DOM use, so it runs in a Web Worker and in Node tests.
 */
import {
  type Arr,
  type Ids,
  attentionBackward,
  attentionForward,
  crossentropyForward,
  crossentropySoftmaxBackward,
  encoderBackward,
  encoderForward,
  geluBackward,
  geluForward,
  layernormBackward,
  layernormForward,
  matmulBackward,
  matmulForward,
  residualBackward,
  residualForward,
  softmaxForward,
} from "./layers";
import { gaussian, mulberry32 } from "./rng";

export type Precision = "f32" | "f64";

export interface GPTConfig {
  vocabSize: number;
  /** Longest context the model can read (T at most this). */
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
}

export function alloc(precision: Precision, n: number): Arr {
  return precision === "f64" ? new Float64Array(n) : new Float32Array(n);
}

const PARAM_NAMES = [
  "wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "attprojw", "attprojb",
  "ln2w", "ln2b", "fcw", "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb",
] as const;
export type ParamName = (typeof PARAM_NAMES)[number];
export type Params = Record<ParamName, Arr>;

export function paramSizes(c: GPTConfig): Record<ParamName, number> {
  const { vocabSize: V, blockSize: maxT, nLayer: L, nEmbd: C } = c;
  return {
    wte: V * C, wpe: maxT * C,
    ln1w: L * C, ln1b: L * C,
    qkvw: L * 3 * C * C, qkvb: L * 3 * C,
    attprojw: L * C * C, attprojb: L * C,
    ln2w: L * C, ln2b: L * C,
    fcw: L * 4 * C * C, fcb: L * 4 * C,
    fcprojw: L * C * 4 * C, fcprojb: L * C,
    lnfw: C, lnfb: C,
  };
}

export function countParams(c: GPTConfig): number {
  return Object.values(paramSizes(c)).reduce((a, b) => a + b, 0);
}

function viewsOf<K extends string>(buf: Arr, names: readonly K[], sizes: Record<K, number>): Record<K, Arr> {
  const out = {} as Record<K, Arr>;
  let off = 0;
  for (const n of names) {
    out[n] = buf.subarray(off, off + sizes[n]);
    off += sizes[n];
  }
  return out;
}

const ACT_NAMES = [
  "encoded", "ln1", "ln1Mean", "ln1Rstd", "qkv", "atty", "preatt", "att", "attproj", "residual2",
  "ln2", "ln2Mean", "ln2Rstd", "fch", "fchGelu", "fcproj", "residual3",
  "lnf", "lnfMean", "lnfRstd", "logits", "probs", "losses",
] as const;
type ActName = (typeof ACT_NAMES)[number];
type Acts = Record<ActName, Arr>;

function actSizes(c: GPTConfig, B: number, T: number): Record<ActName, number> {
  const { vocabSize: V, nLayer: L, nHead: NH, nEmbd: C } = c;
  const BT = B * T;
  return {
    encoded: BT * C,
    ln1: L * BT * C, ln1Mean: L * BT, ln1Rstd: L * BT,
    qkv: L * BT * 3 * C, atty: L * BT * C,
    preatt: L * B * NH * T * T, att: L * B * NH * T * T,
    attproj: L * BT * C, residual2: L * BT * C,
    ln2: L * BT * C, ln2Mean: L * BT, ln2Rstd: L * BT,
    fch: L * BT * 4 * C, fchGelu: L * BT * 4 * C,
    fcproj: L * BT * C, residual3: L * BT * C,
    lnf: BT * C, lnfMean: BT, lnfRstd: BT,
    logits: BT * V, probs: BT * V, losses: BT,
  };
}

/** Attention weights from one forward pass: maps[layer][head] is a T x T row-major grid. */
export type AttentionMaps = Float32Array[][];

export class GPT {
  readonly config: GPTConfig;
  readonly precision: Precision;
  /** All parameters in one flat array (handy for the optimizer and for tests). */
  readonly paramsFlat: Arr;
  readonly gradsFlat: Arr;
  readonly params: Params;
  readonly grads: Params;
  readonly numParams: number;

  private maxB = 0;
  private maxT = 0;
  private acts!: Acts;
  private gradActs!: Acts;
  private actsFlat!: Arr;
  private gradActsFlat!: Arr;
  private lastB = 0;
  private lastT = 0;
  private lastInputs: Ids | null = null;
  private lastTargets: Ids | null = null;

  constructor(config: GPTConfig, precision: Precision = "f32") {
    if (config.nEmbd % config.nHead !== 0) throw new RangeError("nEmbd must divide evenly into nHead heads");
    this.config = { ...config };
    this.precision = precision;
    const sizes = paramSizes(config);
    this.numParams = countParams(config);
    this.paramsFlat = alloc(precision, this.numParams);
    this.gradsFlat = alloc(precision, this.numParams);
    this.params = viewsOf(this.paramsFlat, PARAM_NAMES, sizes);
    this.grads = viewsOf(this.gradsFlat, PARAM_NAMES, sizes);
  }

  /** GPT-2 style init: normal(0, 0.02), residual projections scaled by 1/sqrt(2L), norms at 1. */
  init(seed: number): void {
    const randn = gaussian(mulberry32(seed));
    const p = this.params;
    const resid = 0.02 / Math.sqrt(2 * this.config.nLayer);
    const fill = (a: Arr, std: number) => {
      for (let i = 0; i < a.length; i++) a[i] = randn() * std;
    };
    fill(p.wte, 0.02);
    fill(p.wpe, 0.02);
    fill(p.qkvw, 0.02);
    fill(p.attprojw, resid);
    fill(p.fcw, 0.02);
    fill(p.fcprojw, resid);
    for (const a of [p.ln1w, p.ln2w, p.lnfw]) a.fill(1);
    for (const a of [p.ln1b, p.ln2b, p.lnfb, p.qkvb, p.attprojb, p.fcb, p.fcprojb]) a.fill(0);
  }

  private ensureActs(B: number, T: number): void {
    if (T > this.config.blockSize) throw new RangeError(`Sequence of ${T} is longer than the block size ${this.config.blockSize}`);
    if (B <= this.maxB && T <= this.maxT) return;
    this.maxB = Math.max(B, this.maxB);
    this.maxT = Math.max(T, this.maxT);
    const sizes = actSizes(this.config, this.maxB, this.maxT);
    const total = Object.values(sizes).reduce((a, b) => a + b, 0);
    this.actsFlat = alloc(this.precision, total);
    this.gradActsFlat = alloc(this.precision, total);
    this.acts = viewsOf(this.actsFlat, ACT_NAMES, sizes);
    this.gradActs = viewsOf(this.gradActsFlat, ACT_NAMES, sizes);
  }

  /**
   * Runs the model on B sequences of T tokens. With targets, returns the mean
   * cross-entropy loss; without, returns NaN. Probabilities stay readable via lastProbs().
   */
  forward(inputs: Ids, targets: Ids | null, B: number, T: number): number {
    const { vocabSize: V, nLayer: L, nHead: NH, nEmbd: C } = this.config;
    this.ensureActs(B, T);
    for (let i = 0; i < B * T; i++) {
      const id = inputs[i];
      if (!(id >= 0 && id < V)) throw new RangeError(`Token id ${id} out of range`);
    }
    const p = this.params;
    const a = this.acts;
    const BTC = B * T * C;
    const BT = B * T;
    const att = B * NH * T * T;
    const sl = (x: Arr, l: number, n: number) => x.subarray(l * n, (l + 1) * n);

    encoderForward(a.encoded, inputs, p.wte, p.wpe, B, T, C);
    for (let l = 0; l < L; l++) {
      const residual = l === 0 ? a.encoded : sl(a.residual3, l - 1, BTC);
      const ln1 = sl(a.ln1, l, BTC);
      const qkv = sl(a.qkv, l, BTC * 3);
      const atty = sl(a.atty, l, BTC);
      const attproj = sl(a.attproj, l, BTC);
      const residual2 = sl(a.residual2, l, BTC);
      const ln2 = sl(a.ln2, l, BTC);
      const fch = sl(a.fch, l, BTC * 4);
      const fchGelu = sl(a.fchGelu, l, BTC * 4);
      const fcproj = sl(a.fcproj, l, BTC);
      const residual3 = sl(a.residual3, l, BTC);
      layernormForward(ln1, sl(a.ln1Mean, l, BT), sl(a.ln1Rstd, l, BT), residual, sl(p.ln1w, l, C), sl(p.ln1b, l, C), B, T, C);
      matmulForward(qkv, ln1, sl(p.qkvw, l, 3 * C * C), sl(p.qkvb, l, 3 * C), B, T, C, 3 * C);
      attentionForward(atty, sl(a.preatt, l, att), sl(a.att, l, att), qkv, B, T, C, NH);
      matmulForward(attproj, atty, sl(p.attprojw, l, C * C), sl(p.attprojb, l, C), B, T, C, C);
      residualForward(residual2, residual, attproj, BTC);
      layernormForward(ln2, sl(a.ln2Mean, l, BT), sl(a.ln2Rstd, l, BT), residual2, sl(p.ln2w, l, C), sl(p.ln2b, l, C), B, T, C);
      matmulForward(fch, ln2, sl(p.fcw, l, 4 * C * C), sl(p.fcb, l, 4 * C), B, T, C, 4 * C);
      geluForward(fchGelu, fch, BTC * 4);
      matmulForward(fcproj, fchGelu, sl(p.fcprojw, l, 4 * C * C), sl(p.fcprojb, l, C), B, T, 4 * C, C);
      residualForward(residual3, residual2, fcproj, BTC);
    }
    const last = sl(a.residual3, L - 1, BTC);
    layernormForward(a.lnf, a.lnfMean, a.lnfRstd, last, p.lnfw, p.lnfb, B, T, C);
    matmulForward(a.logits, a.lnf, p.wte, null, B, T, C, V); // weight tying: the output head reuses wte
    softmaxForward(a.probs, a.logits, B, T, V);

    this.lastB = B;
    this.lastT = T;
    this.lastInputs = inputs;
    this.lastTargets = targets;
    if (!targets) return NaN;
    crossentropyForward(a.losses, a.probs, targets, B, T, V);
    let mean = 0;
    for (let i = 0; i < BT; i++) mean += a.losses[i];
    return mean / BT;
  }

  /** Probabilities for position t of sequence b from the last forward pass. */
  probsAt(b: number, t: number): Arr {
    const V = this.config.vocabSize;
    const off = (b * this.lastT + t) * V;
    return this.acts.probs.subarray(off, off + V);
  }

  /** Copies the attention weights of sequence 0 from the last forward pass. */
  attentionMaps(): AttentionMaps {
    const { nLayer: L, nHead: NH } = this.config;
    const B = this.lastB;
    const T = this.lastT;
    const maps: AttentionMaps = [];
    for (let l = 0; l < L; l++) {
      const layer: Float32Array[] = [];
      for (let h = 0; h < NH; h++) {
        const off = l * B * NH * T * T + h * T * T;
        layer.push(Float32Array.from(this.acts.att.subarray(off, off + T * T)));
      }
      maps.push(layer);
    }
    return maps;
  }

  zeroGrad(): void {
    this.gradsFlat.fill(0);
  }

  /** Backpropagates the mean loss of the last forward pass. Gradients land in this.grads (added). */
  backward(): void {
    const inputs = this.lastInputs;
    const targets = this.lastTargets;
    if (!inputs || !targets) throw new Error("Call forward with targets before backward");
    const { vocabSize: V, nLayer: L, nHead: NH, nEmbd: C } = this.config;
    const B = this.lastB;
    const T = this.lastT;
    const BT = B * T;
    const BTC = BT * C;
    const att = B * NH * T * T;
    const p = this.params;
    const g = this.grads;
    const a = this.acts;
    const d = this.gradActs;
    const sl = (x: Arr, l: number, n: number) => x.subarray(l * n, (l + 1) * n);
    this.gradActsFlat.fill(0);

    d.losses.subarray(0, BT).fill(1 / BT);
    crossentropySoftmaxBackward(d.logits, d.losses, a.probs, targets, B, T, V);
    matmulBackward(d.lnf, g.wte, null, d.logits, a.lnf, p.wte, B, T, C, V);
    const last = sl(a.residual3, L - 1, BTC);
    const dlast = sl(d.residual3, L - 1, BTC);
    layernormBackward(dlast, g.lnfw, g.lnfb, d.lnf, last, p.lnfw, a.lnfMean, a.lnfRstd, B, T, C);

    for (let l = L - 1; l >= 0; l--) {
      const residual = l === 0 ? a.encoded : sl(a.residual3, l - 1, BTC);
      const dresidual = l === 0 ? d.encoded : sl(d.residual3, l - 1, BTC);
      const dl = (name: ActName, n: number) => sl(d[name], l, n);
      const al = (name: ActName, n: number) => sl(a[name], l, n);

      residualBackward(dl("residual2", BTC), dl("fcproj", BTC), dl("residual3", BTC), BTC);
      matmulBackward(dl("fchGelu", BTC * 4), sl(g.fcprojw, l, 4 * C * C), sl(g.fcprojb, l, C), dl("fcproj", BTC),
        al("fchGelu", BTC * 4), sl(p.fcprojw, l, 4 * C * C), B, T, 4 * C, C);
      geluBackward(dl("fch", BTC * 4), al("fch", BTC * 4), dl("fchGelu", BTC * 4), BTC * 4);
      matmulBackward(dl("ln2", BTC), sl(g.fcw, l, 4 * C * C), sl(g.fcb, l, 4 * C), dl("fch", BTC * 4),
        al("ln2", BTC), sl(p.fcw, l, 4 * C * C), B, T, C, 4 * C);
      layernormBackward(dl("residual2", BTC), sl(g.ln2w, l, C), sl(g.ln2b, l, C), dl("ln2", BTC),
        al("residual2", BTC), sl(p.ln2w, l, C), al("ln2Mean", BT), al("ln2Rstd", BT), B, T, C);
      residualBackward(dresidual, dl("attproj", BTC), dl("residual2", BTC), BTC);
      matmulBackward(dl("atty", BTC), sl(g.attprojw, l, C * C), sl(g.attprojb, l, C), dl("attproj", BTC),
        al("atty", BTC), sl(p.attprojw, l, C * C), B, T, C, C);
      attentionBackward(dl("qkv", BTC * 3), dl("preatt", att), dl("att", att), dl("atty", BTC),
        al("qkv", BTC * 3), al("att", att), B, T, C, NH);
      matmulBackward(dl("ln1", BTC), sl(g.qkvw, l, 3 * C * C), sl(g.qkvb, l, 3 * C), dl("qkv", BTC * 3),
        al("ln1", BTC), sl(p.qkvw, l, 3 * C * C), B, T, C, 3 * C);
      layernormBackward(dresidual, sl(g.ln1w, l, C), sl(g.ln1b, l, C), dl("ln1", BTC),
        residual, sl(p.ln1w, l, C), al("ln1Mean", BT), al("ln1Rstd", BT), B, T, C);
    }
    encoderBackward(g.wte, g.wpe, d.encoded, inputs, B, T, C);
  }
}
