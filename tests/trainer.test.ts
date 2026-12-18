import { describe, expect, it } from "vitest";
import { Trainer, type ModelSize } from "../src/model/trainer";

const size: ModelSize = { id: "test", label: "test", nLayer: 1, nHead: 2, nEmbd: 16, blockSize: 16, batchSize: 4 };
const text = "abcdefgh ".repeat(60);

describe("Trainer", () => {
  it("learns a simple repeating text", () => {
    const tr = new Trainer({ text, size, seed: 1, learningRate: 1e-2, warmupSteps: 5 });
    const first = tr.trainStep();
    let last = first;
    for (let i = 0; i < 150; i++) last = tr.trainStep();
    expect(first).toBeGreaterThan(1.8); // about ln(9) at the start
    expect(last).toBeLessThan(0.2);
    // Greedy generation continues the pattern.
    expect(tr.generate("abc", 9, 0, 1)).toBe("defgh abc");
  });

  it("is deterministic for a seed", () => {
    const run = () => {
      const tr = new Trainer({ text, size, seed: 5 });
      return [tr.trainStep(), tr.trainStep(), tr.trainStep()];
    };
    expect(run()).toEqual(run());
  });

  it("returns causal attention maps for each layer and head", () => {
    const tr = new Trainer({ text, size, seed: 2 });
    const { chars, maps } = tr.attention("abcde");
    expect(chars.join("")).toBe("abcde");
    expect(maps).toHaveLength(1);
    expect(maps[0]).toHaveLength(2);
    expect(maps[0][0]).toHaveLength(25);
    expect(maps[0][0][1]).toBe(0); // row 0 cannot see position 1
  });

  it("rejects texts that are too short", () => {
    expect(() => new Trainer({ text: "short", size })).toThrow(RangeError);
  });

  it("measures validation loss on held-back text", () => {
    const tr = new Trainer({ text, size, seed: 3 });
    expect(tr.hasValidation).toBe(true);
    expect(Number.isFinite(tr.validationLoss(2))).toBe(true);
  });
});
