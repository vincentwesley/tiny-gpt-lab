import type { LossPoint } from "../worker/protocol";
import { cssVar, prepare } from "./canvas";
import { formatLoss, smooth } from "./format";

export interface ChartData {
  train: LossPoint[];
  val: LossPoint[];
  /** Loss of random guessing, ln(vocab size). */
  baseline: number | null;
}

/** Draws the loss curve: smoothed training loss, validation points and the random-guess line. */
export function drawLossChart(canvas: HTMLCanvasElement, data: ChartData): void {
  const width = Math.max(200, canvas.parentElement?.clientWidth ?? 600);
  const height = 240;
  const ctx = prepare(canvas, width, height);
  if (!ctx) return;
  const fg = cssVar("--fg");
  const muted = cssVar("--fg-muted");
  const grid = cssVar("--border-soft");
  const trainColour = cssVar("--accent");
  const valColour = cssVar("--fx-2");
  const font = getComputedStyle(document.documentElement).getPropertyValue("--font-mono") || "monospace";

  const pad = { l: 44, r: 12, t: 12, b: 30 };
  const w = width - pad.l - pad.r;
  const h = height - pad.t - pad.b;
  const lastStep = Math.max(data.train.at(-1)?.step ?? 0, data.val.at(-1)?.step ?? 0);
  const xStep = niceStep(Math.max(lastStep, 100) / 4);
  const xMax = Math.max(xStep * 4, Math.ceil(lastStep / xStep) * xStep);
  const ys = [...data.train.map((p) => p.loss), ...data.val.map((p) => p.loss)];
  if (data.baseline) ys.push(data.baseline);
  const yMax = Math.max(1, Math.ceil(Math.max(...ys, 1) * 2) / 2);
  const yMin = 0;
  const x = (step: number) => pad.l + (step / xMax) * w;
  const y = (loss: number) => pad.t + h - ((Math.min(loss, yMax) - yMin) / (yMax - yMin)) * h;

  ctx.clearRect(0, 0, width, height);
  ctx.font = `12px ${font}`;
  ctx.lineWidth = 1;

  // Grid and axis labels.
  ctx.strokeStyle = grid;
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const yStep = yMax > 3 ? 1 : 0.5;
  for (let v = 0; v <= yMax + 1e-9; v += yStep) {
    ctx.beginPath();
    ctx.moveTo(pad.l, y(v));
    ctx.lineTo(pad.l + w, y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(1), pad.l - 6, y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let s = 0; s <= xMax; s += xStep) ctx.fillText(String(s), x(s), pad.t + h + 6);

  // Random-guess baseline.
  if (data.baseline) {
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = muted;
    ctx.beginPath();
    ctx.moveTo(pad.l, y(data.baseline));
    ctx.lineTo(pad.l + w, y(data.baseline));
    ctx.stroke();
    ctx.restore();
  }

  // Training loss, smoothed.
  if (data.train.length > 1) {
    const sm = smooth(data.train.map((p) => p.loss));
    ctx.strokeStyle = trainColour;
    ctx.lineWidth = 2;
    ctx.beginPath();
    data.train.forEach((p, i) => (i === 0 ? ctx.moveTo(x(p.step), y(sm[i])) : ctx.lineTo(x(p.step), y(sm[i]))));
    ctx.stroke();
  }

  // Validation loss: line with square markers (square = house pixel style).
  if (data.val.length) {
    ctx.strokeStyle = valColour;
    ctx.fillStyle = valColour;
    ctx.lineWidth = 2;
    ctx.beginPath();
    data.val.forEach((p, i) => (i === 0 ? ctx.moveTo(x(p.step), y(p.loss)) : ctx.lineTo(x(p.step), y(p.loss))));
    ctx.stroke();
    for (const p of data.val) ctx.fillRect(x(p.step) - 3, y(p.loss) - 3, 6, 6);
  }

  ctx.fillStyle = fg;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("loss", 4, 0);

  const lastTrain = data.train.length ? smooth(data.train.map((p) => p.loss)).at(-1) : null;
  const lastVal = data.val.at(-1)?.loss ?? null;
  canvas.setAttribute(
    "aria-label",
    data.train.length
      ? `Loss chart. Step ${lastStep}: training loss ${formatLoss(lastTrain)}, validation loss ${formatLoss(lastVal)}, random guessing ${formatLoss(data.baseline)}.`
      : "Loss chart. Training has not started yet.",
  );
}

/** Rounds up to 1, 2 or 5 times a power of ten, for tidy axis ticks. */
export function niceStep(raw: number): number {
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1))));
  for (const m of [1, 2, 5, 10]) if (m * pow >= raw) return m * pow;
  return 10 * pow;
}
