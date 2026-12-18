/** Shows characters that are hard to see on their own (space, newline, tab). */
export function visibleChar(ch: string): string {
  if (ch === "\n") return "↵";
  if (ch === " ") return "·";
  if (ch === "\t") return "⇥";
  return ch;
}

/** Spoken form for screen readers. */
export function spokenChar(ch: string): string {
  if (ch === "\n") return "new line";
  if (ch === " ") return "space";
  if (ch === "\t") return "tab";
  return ch;
}

export function formatLoss(x: number | null | undefined): string {
  return x === null || x === undefined || !Number.isFinite(x) ? "–" : x.toFixed(3);
}

export function formatInt(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

/** Exponential moving average of a series, for a calmer loss curve. */
export function smooth(values: readonly number[], factor = 0.9): number[] {
  const out: number[] = [];
  let s = 0;
  for (let i = 0; i < values.length; i++) {
    s = i === 0 ? values[0] : factor * s + (1 - factor) * values[i];
    out.push(s);
  }
  return out;
}

/** Index of the largest value in each row of a row-major n x n grid. */
export function strongestLinks(grid: ArrayLike<number>, n: number): number[] {
  const out: number[] = [];
  for (let r = 0; r < n; r++) {
    let best = 0;
    for (let c = 1; c <= r; c++) if (grid[r * n + c] > grid[r * n + best]) best = c;
    out.push(best);
  }
  return out;
}
