import { cssVar, prepare } from "./canvas";
import { spokenChar, strongestLinks, visibleChar } from "./format";

/**
 * Draws one head's attention as a grid: row = the character doing the looking,
 * column = the earlier character it looks at. Brighter = more attention.
 */
export function drawHeatmap(canvas: HTMLCanvasElement, chars: string[], grid: Float32Array, headLabel: string): void {
  const n = chars.length;
  const label = 14;
  const avail = Math.max(120, (canvas.parentElement?.clientWidth ?? 240) - label);
  const cell = Math.max(6, Math.min(18, Math.floor(avail / Math.max(n, 1))));
  const size = label + cell * n;
  const ctx = prepare(canvas, size, size);
  if (!ctx) return;
  const accent = cssVar("--accent");
  const muted = cssVar("--fg-muted");
  const empty = cssVar("--border-soft");
  const font = getComputedStyle(document.documentElement).getPropertyValue("--font-mono") || "monospace";
  ctx.clearRect(0, 0, size, size);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const x = label + c * cell;
      const y = label + r * cell;
      if (c > r) {
        ctx.fillStyle = empty;
        ctx.globalAlpha = 0.25;
      } else {
        // sqrt makes small weights visible without hiding the big ones.
        ctx.fillStyle = accent;
        ctx.globalAlpha = Math.max(0.04, Math.sqrt(grid[r * n + c]));
      }
      ctx.fillRect(x, y, cell - 1, cell - 1);
    }
  }
  ctx.globalAlpha = 1;
  if (cell >= 9) {
    ctx.fillStyle = muted;
    ctx.font = `${Math.min(12, cell - 2)}px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let i = 0; i < n; i++) {
      const ch = visibleChar(chars[i]);
      ctx.fillText(ch, label + i * cell + cell / 2, label / 2);
      ctx.fillText(ch, label / 2, label + i * cell + cell / 2);
    }
  }

  // A short text version for screen readers: where the last few characters look most.
  const links = strongestLinks(grid, n);
  const lastFew = links
    .map((c, r) => ({ r, c }))
    .slice(-3)
    .map(({ r, c }) => `${spokenChar(chars[r])} looks most at ${spokenChar(chars[c])}`)
    .join("; ");
  canvas.setAttribute("aria-label", `${headLabel} attention over ${n} characters. ${lastFew}.`);
}
