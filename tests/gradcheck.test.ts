import { describe, expect, it } from "vitest";
import { GPT, type GPTConfig, type ParamName } from "../src/model/gpt";
import { mulberry32 } from "../src/model/rng";

// Checks every hand-written backward pass against finite differences, in 64-bit floats.
const config: GPTConfig = { vocabSize: 7, blockSize: 6, nLayer: 2, nHead: 2, nEmbd: 8 };
const B = 2;
const T = 5;

function setup() {
  const model = new GPT(config, "f64");
  model.init(7);
  // Non-trivial norms and biases, so their gradients are tested in a general position.
  const rand = mulberry32(99);
  for (const name of ["ln1w", "ln1b", "ln2w", "ln2b", "lnfw", "lnfb", "qkvb", "attprojb", "fcb", "fcprojb"] as const) {
    const a = model.params[name];
    for (let i = 0; i < a.length; i++) a[i] += (rand() - 0.5) * 0.4;
  }
  // Larger weights so attention is not uniform and GELU is not linear.
  for (const name of ["qkvw", "fcw", "wte", "wpe"] as const) {
    const a = model.params[name];
    for (let i = 0; i < a.length; i++) a[i] *= 20;
  }
  const inputs = Int32Array.from({ length: B * T }, () => Math.floor(rand() * config.vocabSize));
  const targets = Int32Array.from({ length: B * T }, () => Math.floor(rand() * config.vocabSize));
  return { model, inputs, targets };
}

describe("backward pass matches finite differences", () => {
  const { model, inputs, targets } = setup();
  model.forward(inputs, targets, B, T);
  model.zeroGrad();
  model.backward();
  const analytic = Float64Array.from(model.gradsFlat);
  const names = Object.keys(model.params) as ParamName[];

  for (const name of names) {
    it(`for ${name}`, () => {
      const p = model.params[name];
      const g = model.grads[name];
      const offset = g.byteOffset / 8;
      const h = 1e-4;
      // Check up to 12 entries spread across the tensor.
      const step = Math.max(1, Math.floor(p.length / 12));
      let worst = 0;
      for (let i = 0; i < p.length; i += step) {
        const old = p[i];
        p[i] = old + h;
        const lp = model.forward(inputs, targets, B, T);
        p[i] = old - h;
        const lm = model.forward(inputs, targets, B, T);
        p[i] = old;
        const numeric = (lp - lm) / (2 * h);
        const a = analytic[offset + i];
        const err = Math.abs(a - numeric) / Math.max(1e-4, Math.abs(a) + Math.abs(numeric)) // relative, absolute for tiny gradients;
        worst = Math.max(worst, err);
      }
      expect(worst).toBeLessThan(1e-5);
    });
  }
});
