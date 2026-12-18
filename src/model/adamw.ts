import type { Arr } from "./layers";
import { alloc, type Precision } from "./gpt";

export interface AdamWOptions {
  beta1?: number;
  beta2?: number;
  eps?: number;
  weightDecay?: number;
}

/** AdamW over one flat parameter array (decoupled weight decay, bias-corrected moments). */
export class AdamW {
  readonly m: Arr;
  readonly v: Arr;
  t = 0;
  private readonly beta1: number;
  private readonly beta2: number;
  private readonly eps: number;
  private readonly weightDecay: number;

  constructor(size: number, precision: Precision, opts: AdamWOptions = {}) {
    this.m = alloc(precision, size);
    this.v = alloc(precision, size);
    this.beta1 = opts.beta1 ?? 0.9;
    this.beta2 = opts.beta2 ?? 0.99;
    this.eps = opts.eps ?? 1e-8;
    this.weightDecay = opts.weightDecay ?? 0.01;
  }

  step(params: Arr, grads: Arr, lr: number): void {
    this.t++;
    const { beta1: b1, beta2: b2, eps, weightDecay: wd } = this;
    const c1 = 1 - Math.pow(b1, this.t);
    const c2 = 1 - Math.pow(b2, this.t);
    const m = this.m;
    const v = this.v;
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      const mhat = m[i] / c1;
      const vhat = v[i] / c2;
      params[i] -= lr * (mhat / (Math.sqrt(vhat) + eps) + wd * params[i]);
    }
  }
}

/** Scales gradients down so their global L2 norm is at most maxNorm. Returns the norm before clipping. */
export function clipGradNorm(grads: Arr, maxNorm: number): number {
  let sq = 0;
  for (let i = 0; i < grads.length; i++) sq += grads[i] * grads[i];
  const norm = Math.sqrt(sq);
  if (norm > maxNorm && norm > 0) {
    const s = maxNorm / norm;
    for (let i = 0; i < grads.length; i++) grads[i] *= s;
  }
  return norm;
}
