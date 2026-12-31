import { describe, expect, it } from "vitest";
import { CharTokenizer, MAX_VOCAB } from "../src/model/tokenizer";

describe("CharTokenizer", () => {
  it("round-trips text", () => {
    const text = "To be, or not to be:\nthat is the question.";
    const tok = CharTokenizer.fromText(text);
    expect(tok.decode(tok.encode(text))).toBe(text);
    expect(tok.vocabSize).toBe(new Set(text).size);
  });

  it("treats an emoji as one character", () => {
    const tok = CharTokenizer.fromText("a🙂b");
    expect(tok.vocabSize).toBe(3);
    expect(tok.decode(tok.encode("🙂a"))).toBe("🙂a");
  });

  it("refuses texts with too many different characters", () => {
    const text = Array.from({ length: MAX_VOCAB + 1 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join("");
    expect(() => CharTokenizer.fromText(text)).toThrow(RangeError);
  });

  it("skips characters it has not seen", () => {
    const tok = CharTokenizer.fromText("abc");
    expect(Array.from(tok.encode("axb"))).toEqual([0, 1]);
  });

  it("names the characters it has not seen, once each, in order", () => {
    const tok = CharTokenizer.fromText("abc 🙂");
    expect(tok.unknown("Mabx🙂xÉ")).toEqual(["M", "x", "É"]);
    expect(tok.unknown("cab")).toEqual([]);
  });
});
