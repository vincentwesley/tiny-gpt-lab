import { describe, expect, it } from "vitest";
import { formatLoss, smooth, spokenChar, strongestLinks, visibleChar } from "../src/ui/format";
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
