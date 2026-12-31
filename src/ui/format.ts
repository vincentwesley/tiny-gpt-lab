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

/**
 * What the model did with a start that holds characters it has never seen (it reads only the ones it knows).
 * Empty when it knew them all.
 */
export function skippedNote(prompt: string, skipped: readonly string[]): string {
  if (!skipped.length) return "";
  const known = [...prompt].some((ch) => !skipped.includes(ch));
  const shown = skipped.slice(0, 5).map((ch) => `“${visibleChar(ch)}”`).join(", ");
  const more = skipped.length > 5 ? ` and ${skipped.length - 5} more` : "";
  return known
    ? ` It has never seen ${shown}${more}, so it read your start without ${skipped.length === 1 ? "it" : "them"}.`
    : ` It has never seen any of your start's characters, so it began on its own.`;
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
