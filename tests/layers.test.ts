import { describe, expect, it } from "vitest";
import { GPT } from "../src/model/gpt";
import { attentionForward, softmaxForward } from "../src/model/layers";
import { AdamW, clipGradNorm } from "../src/model/adamw";
import { mulberry32 } from "../src/model/rng";
import { sampleToken } from "../src/model/sample";

describe("attention", () => {
  it("rows sum to 1 and never look ahead", () => {
    const B = 2, T = 6, C = 8, NH = 2;
    const rand = mulberry32(3);
    const inp = Float64Array.from({ length: B * T * 3 * C }, () => rand() * 4 - 2);
    const out = new Float64Array(B * T * C);
    const pre = new Float64Array(B * NH * T * T);
    const att = new Float64Array(B * NH * T * T);
    attentionForward(out, pre, att, inp, B, T, C, NH);
    for (let r = 0; r < B * NH * T; r++) {
      const t = r % T;
      let sum = 0;
      for (let t2 = 0; t2 < T; t2++) {
        const a = att[r * T + t2];
        if (t2 > t) expect(a).toBe(0);
        sum += a;
      }
      expect(sum).toBeCloseTo(1, 12);
    }
  });

  it("changing a later token does not change earlier outputs", () => {
    const model = new GPT({ vocabSize: 5, blockSize: 6, nLayer: 2, nHead: 2, nEmbd: 8 }, "f64");
    model.init(1);
    model.forward([0, 1, 2, 3, 4, 0], null, 1, 6);
    const before = Float64Array.from(model.probsAt(0, 2));
    model.forward([0, 1, 2, 4, 4, 4], null, 1, 6);
    const after = Float64Array.from(model.probsAt(0, 2));
    expect(Array.from(after)).toEqual(Array.from(before));
  });
});

describe("softmax", () => {
  it("is stable for large logits", () => {
    const probs = new Float32Array(3);
    softmaxForward(probs, Float32Array.from([1000, 1000, 0]), 1, 1, 3);
    expect(probs[0]).toBeCloseTo(0.5, 6);
    expect(probs[2]).toBe(0);
  });
});

describe("AdamW", () => {
  it("first step moves each weight by about lr against its gradient sign", () => {
    const opt = new AdamW(2, "f64", { weightDecay: 0 });
    const p = Float64Array.from([1, -1]);
    opt.step(p, Float64Array.from([0.5, -2]), 0.1);
    expect(p[0]).toBeCloseTo(0.9, 6);
    expect(p[1]).toBeCloseTo(-0.9, 6);
  });

  it("weight decay pulls weights toward zero with zero gradient", () => {
    const opt = new AdamW(1, "f64", { weightDecay: 0.5 });
    const p = Float64Array.from([2]);
    opt.step(p, Float64Array.from([0]), 0.1);
    expect(p[0]).toBeCloseTo(2 - 0.1 * 0.5 * 2, 9);
  });

  it("clips the global gradient norm", () => {
    const g = Float64Array.from([3, 4]);
    expect(clipGradNorm(g, 1)).toBe(5);
    expect(g[0]).toBeCloseTo(0.6, 12);
    expect(g[1]).toBeCloseTo(0.8, 12);
  });
});

describe("sampling", () => {
  const probs = Float32Array.from([0.1, 0.6, 0.3]);
  it("temperature 0 picks the most likely token", () => {
    expect(sampleToken(probs, 0, Math.random)).toBe(1);
  });
  it("is repeatable with the same seed", () => {
    const draw = () => {
      const r = mulberry32(5);
      return Array.from({ length: 20 }, () => sampleToken(probs, 1, r));
    };
    expect(draw()).toEqual(draw());
  });
  it("follows the probabilities at temperature 1", () => {
    const rand = mulberry32(11);
    const counts = [0, 0, 0];
    for (let i = 0; i < 20000; i++) counts[sampleToken(probs, 1, rand)]++;
    expect(counts[1] / 20000).toBeCloseTo(0.6, 1);
    expect(counts[0] / 20000).toBeCloseTo(0.1, 1);
  });
});
