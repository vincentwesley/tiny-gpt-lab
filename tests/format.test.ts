import { describe, expect, it } from "vitest";
import { formatLoss, skippedNote, smooth, spokenChar, strongestLinks, visibleChar } from "../src/ui/format";
import { niceStep } from "../src/ui/chart";

describe("format helpers", () => {
  it("shows hidden characters", () => {
    expect(visibleChar("\n")).toBe("↵");
    expect(visibleChar(" ")).toBe("·");
    expect(visibleChar("a")).toBe("a");
    expect(spokenChar("\n")).toBe("new line");
  });
  it("formats loss and missing values", () => {
    expect(formatLoss(2.34567)).toBe("2.346");
    expect(formatLoss(null)).toBe("–");
    expect(formatLoss(NaN)).toBe("–");
  });
  it("says when a start held characters the model never saw", () => {
    expect(skippedNote("mar", [])).toBe("");
    expect(skippedNote("Mar", ["M"])).toBe(" It has never seen “M”, so it read your start without it.");
    expect(skippedNote("Zoë X", ["Z", "ë", " ", "X"])).toBe(" It has never seen “Z”, “ë”, “·”, “X”, so it read your start without them.");
    expect(skippedNote("ABCDEFGa", ["A", "B", "C", "D", "E", "F", "G"])).toContain("and 2 more");
    expect(skippedNote("XYZ", ["X", "Y", "Z"])).toBe(" It has never seen any of your start's characters, so it began on its own.");
  });
  it("smooths a series", () => {
    expect(smooth([4, 0], 0.5)).toEqual([4, 2]);
  });
  it("finds the strongest earlier position in each row", () => {
    // 3x3 causal grid
    const g = [1, 0, 0, 0.2, 0.8, 0, 0.7, 0.1, 0.2];
    expect(strongestLinks(g, 3)).toEqual([0, 1, 0]);
  });
  it("picks tidy chart ticks", () => {
    expect(niceStep(25)).toBe(50);
    expect(niceStep(175)).toBe(200);
    expect(niceStep(400)).toBe(500);
    expect(niceStep(750)).toBe(1000);
  });
});
