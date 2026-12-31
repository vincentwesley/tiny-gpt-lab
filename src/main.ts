import "./style.css";
import { animate } from "motion";
import "./credits/credits.js";
import "./brand/logo-resize";
import { applyTheme, nextTheme, type Theme } from "./theme";
import { MIN_TEXT_CHARS, MODEL_SIZES } from "./model/sizes";
import { MAX_OWN_CHARS, OWN_TEXT_ID, TEXTS } from "./texts";
import { drawLossChart } from "./ui/chart";
import { formatInt, formatLoss, skippedNote, smooth } from "./ui/format";
import { drawHeatmap } from "./ui/heatmap";
import { AUTO_SAMPLE_ID, MAX_STEPS, type FromWorker, type LossPoint, type ToWorker } from "./worker/protocol";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---- Theme -------------------------------------------------------------------------------
const KEY = "theme";
const store = {
  get: (): Theme => {
    try {
      return localStorage.getItem(KEY) === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  },
  set: (t: Theme) => {
    try {
      localStorage.setItem(KEY, t);
    } catch {
      /* storage blocked: theme just won't persist */
    }
  },
};
const themeBtn = $<HTMLButtonElement>("#theme");
function syncTheme(t: Theme): void {
  applyTheme(t);
  themeBtn.setAttribute("aria-pressed", String(t === "light"));
  themeBtn.textContent = t === "light" ? "Dark theme" : "Light theme";
}
syncTheme(store.get());
themeBtn.addEventListener("click", () => {
  const t = nextTheme(store.get());
  store.set(t);
  syncTheme(t);
  redrawAll();
});

// ---- Elements ----------------------------------------------------------------------------
const choicesEl = $<HTMLDivElement>("#text-choices");
const ownWrap = $<HTMLDivElement>("#own-wrap");
const ownText = $<HTMLTextAreaElement>("#own-text");
const ownCount = $<HTMLParagraphElement>("#own-count");
const sizeSel = $<HTMLSelectElement>("#size");
const trainBtn = $<HTMLButtonElement>("#train");
const resetBtn = $<HTMLButtonElement>("#reset");
const statusEl = $<HTMLParagraphElement>("#status");
const chart = $<HTMLCanvasElement>("#chart");
const stStep = $<HTMLElement>("#st-step");
const stLoss = $<HTMLElement>("#st-loss");
const stVal = $<HTMLElement>("#st-val");
const stSpeed = $<HTMLElement>("#st-speed");
const stParams = $<HTMLElement>("#st-params");
const promptIn = $<HTMLInputElement>("#prompt");
const tempIn = $<HTMLInputElement>("#temp");
const tempOut = $<HTMLOutputElement>("#temp-out");
const genBtn = $<HTMLButtonElement>("#generate");
const sampleMeta = $<HTMLParagraphElement>("#sample-meta");
const sampleOut = $<HTMLPreElement>("#sample");
const attText = $<HTMLTextAreaElement>("#att-text");
const layerSel = $<HTMLSelectElement>("#layer");
const attBtn = $<HTMLButtonElement>("#att-go");
const attMeta = $<HTMLParagraphElement>("#att-meta");
const headsEl = $<HTMLDivElement>("#heads");

for (const t of TEXTS) {
  const label = document.createElement("label");
  label.className = "choice";
  const input = document.createElement("input");
  input.type = "radio";
  input.name = "text";
  input.value = t.id;
  const span = document.createElement("span");
  const strong = document.createElement("strong");
  strong.textContent = t.label;
  const small = document.createElement("small");
  small.textContent = t.about;
  span.append(strong, small);
  label.append(input, span);
  choicesEl.append(label);
}
const radios = () => [...document.querySelectorAll<HTMLInputElement>('input[name="text"]')];
radios()[0].checked = true;
for (const s of MODEL_SIZES) sizeSel.add(new Option(s.label, s.id));
attText.value = TEXTS[0].attentionPrompt;

// ---- State -------------------------------------------------------------------------------
type Phase = "idle" | "loading" | "training" | "paused" | "done";
let phase: Phase = "idle";
let worker: Worker | null = null;
/** What the current model was set up with; a different pick means a fresh model. */
let setupKey = "";
let train: LossPoint[] = [];
let val: LossPoint[] = [];
let baseline: number | null = null;
let nHead = 0;
let requestId = 0;
let lastAttention: { chars: string[]; maps: Float32Array[][] } | null = null;
const textCache = new Map<string, string>();

function selectedTextId(): string {
  return radios().find((r) => r.checked)?.value ?? TEXTS[0].id;
}
function hash(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (Math.imul(h, 31) + s.charCodeAt(i)) | 0;
  return h;
}
function currentKey(): string {
  const id = selectedTextId();
  return `${id}|${sizeSel.value}|${id === OWN_TEXT_ID ? `${ownText.value.length}:${hash(ownText.value)}` : ""}`;
}

function setStatus(text: string): void {
  statusEl.textContent = text;
}

function setPhase(p: Phase): void {
  phase = p;
  trainBtn.disabled = p === "loading";
  trainBtn.textContent =
    p === "training" ? "Pause" : p === "paused" ? "Resume" : p === "done" ? "Train new model" : "Train";
  resetBtn.disabled = p === "idle" || p === "loading";
  const ready = p === "training" || p === "paused" || p === "done";
  genBtn.disabled = !ready;
  attBtn.disabled = !ready;
}

// ---- Worker ------------------------------------------------------------------------------
function send(msg: ToWorker): void {
  worker?.postMessage(msg);
}

function newWorker(): Worker {
  worker?.terminate();
  const w = new Worker(new URL("./worker/train.worker.ts", import.meta.url), { type: "module" });
  w.onmessage = (e: MessageEvent<FromWorker>) => onWorker(e.data);
  w.onerror = () => {
    setPhase("idle");
    setStatus("The training worker stopped unexpectedly. Press Train to try again.");
  };
  return w;
}

function onWorker(msg: FromWorker): void {
  switch (msg.type) {
    case "ready": {
      baseline = Math.log(msg.vocabSize);
      nHead = msg.nHead;
      stParams.textContent = formatInt(msg.params);
      layerSel.replaceChildren(
        ...Array.from({ length: msg.nLayer }, (_, i) => new Option(`Layer ${i + 1} of ${msg.nLayer}`, String(i))),
      );
      setStatus(`Training on ${formatInt(msg.vocabSize)} different characters with ${formatInt(msg.params)} parameters.`);
      setPhase("training");
      send({ type: "start" });
      onPickChange(); // the pick may have changed while the text loaded: pause and offer a fresh model
      redrawAll();
      break;
    }
    case "progress": {
      train.push(...msg.points);
      if (msg.val) val.push(msg.val);
      stStep.textContent = formatInt(train.at(-1)?.step ?? 0);
      stLoss.textContent = formatLoss(train.length ? smooth(train.map((p) => p.loss)).at(-1) : null);
      stVal.textContent = formatLoss(val.at(-1)?.loss);
      if (msg.stepsPerSec > 0) stSpeed.textContent = msg.stepsPerSec.toFixed(1);
      if (msg.done) {
        setPhase("done");
        setStatus(`Finished ${formatInt(MAX_STEPS)} steps. Keep asking it to write, or start a new model.`);
      }
      scheduleChart();
      break;
    }
    case "sample-result": {
      const auto = msg.id === AUTO_SAMPLE_ID;
      const note = auto ? "" : skippedNote(msg.prompt, msg.skipped);
      sampleMeta.textContent = auto
        ? `Written on its own at step ${formatInt(msg.step)}:`
        : `Written at step ${formatInt(msg.step)}${msg.prompt ? ", carrying on from your start" : ""}${note ? `.${note}` : ":"}`;
      sampleOut.textContent = (auto ? "" : msg.prompt) + msg.text;
      if (!reducedMotion()) animate(sampleOut, { opacity: [0.4, 1] }, { duration: 0.3 });
      if (auto) requestAttention();
      break;
    }
    case "attention-result": {
      lastAttention = { chars: msg.chars, maps: msg.maps };
      attMeta.textContent = `Attention at step ${formatInt(msg.step)}, over ${msg.chars.length} characters. Each row looks back at the columns to its left.`;
      drawHeads();
      break;
    }
    case "error": {
      setPhase(train.length ? "paused" : "idle");
      setStatus(msg.message);
      break;
    }
  }
}

// ---- Training controls -------------------------------------------------------------------
async function loadText(): Promise<string> {
  const id = selectedTextId();
  if (id === OWN_TEXT_ID) return ownText.value;
  const t = TEXTS.find((x) => x.id === id)!;
  const cached = textCache.get(t.id);
  if (cached) return cached;
  const res = await fetch(t.url);
  if (!res.ok) throw new Error(`Could not load ${t.label} (error ${res.status}).`);
  const text = await res.text();
  textCache.set(t.id, text);
  return text;
}

async function startFresh(): Promise<void> {
  const id = selectedTextId();
  if (id === OWN_TEXT_ID) {
    const n = [...ownText.value].length;
    if (n < MIN_TEXT_CHARS) {
      setStatus(`Your text has ${formatInt(n)} characters; please paste at least ${MIN_TEXT_CHARS}.`);
      ownText.focus();
      return;
    }
    if (n > MAX_OWN_CHARS) {
      setStatus(`Your text has ${formatInt(n)} characters; the lab takes up to ${formatInt(MAX_OWN_CHARS)}.`);
      return;
    }
  }
  worker?.terminate();
  worker = null;
  setPhase("loading");
  setStatus("Loading the text…");
  clearRun();
  // The key of what is being loaded, taken before the wait: a pick changed while the text downloads must not
  // be recorded as this model's (the page would then offer Pause and Resume for a model trained on the old pick).
  const key = currentKey();
  try {
    const text = await loadText();
    setupKey = key;
    const t = TEXTS.find((x) => x.id === id);
    attText.value = t ? t.attentionPrompt : [...text].slice(0, 24).join("");
    worker = newWorker();
    setStatus("Building the model…");
    send({ type: "setup", text, sizeId: sizeSel.value, seed: 1337 });
  } catch (err) {
    setPhase("idle");
    setStatus(err instanceof Error ? err.message : "Could not load the text.");
  }
}

function clearRun(): void {
  train = [];
  val = [];
  baseline = null;
  lastAttention = null;
  stStep.textContent = "0";
  stLoss.textContent = "–";
  stVal.textContent = "–";
  stSpeed.textContent = "–";
  stParams.textContent = "–";
  sampleMeta.textContent = "No sample yet.";
  sampleOut.textContent = "";
  headsEl.replaceChildren();
  attMeta.textContent = "Train for a moment, then the maps appear here.";
  scheduleChart();
}

trainBtn.addEventListener("click", () => {
  const sameModel = setupKey === currentKey();
  if (phase === "training" && sameModel) {
    send({ type: "pause" });
    setPhase("paused");
    setStatus("Paused. Press Resume to keep training.");
    return;
  }
  if (phase === "paused" && sameModel) {
    send({ type: "start" });
    setPhase("training");
    setStatus("Training…");
    return;
  }
  void startFresh();
});

resetBtn.addEventListener("click", () => {
  worker?.terminate();
  worker = null;
  setupKey = "";
  clearRun();
  setPhase("idle");
  setStatus("Cleared. Pick a text, then press Train.");
});

function onPickChange(): void {
  ownWrap.hidden = selectedTextId() !== OWN_TEXT_ID;
  if (phase !== "idle" && phase !== "loading" && setupKey !== currentKey()) {
    if (phase === "training") {
      send({ type: "pause" });
      setPhase("paused");
    }
    trainBtn.textContent = "Train new model";
    setStatus("You changed the text or size. Press Train new model to start fresh with it.");
  }
}
choicesEl.parentElement!.addEventListener("change", onPickChange);
sizeSel.addEventListener("change", onPickChange);
ownText.addEventListener("input", () => {
  ownCount.textContent = `${formatInt([...ownText.value].length)} characters`;
  onPickChange();
});

// ---- Sampling and attention --------------------------------------------------------------
tempIn.addEventListener("input", () => {
  tempOut.value = Number(tempIn.value).toFixed(1);
});
genBtn.addEventListener("click", () => {
  send({
    type: "sample",
    id: ++requestId,
    prompt: promptIn.value,
    length: 300,
    temperature: Number(tempIn.value),
    seed: requestId,
  });
});

function requestAttention(): void {
  send({ type: "attention", id: ++requestId, prompt: attText.value || "\n" });
}
attBtn.addEventListener("click", requestAttention);
layerSel.addEventListener("change", drawHeads);

function drawHeads(): void {
  if (!lastAttention) return;
  const layer = Number(layerSel.value) || 0;
  const maps = lastAttention.maps[layer];
  if (!maps) return;
  if (headsEl.children.length !== maps.length) {
    headsEl.replaceChildren(
      ...maps.map((_, h) => {
        const fig = document.createElement("figure");
        fig.className = "head";
        const canvas = document.createElement("canvas");
        canvas.setAttribute("role", "img");
        const cap = document.createElement("figcaption");
        cap.textContent = `Head ${h + 1}`;
        fig.append(canvas, cap);
        return fig;
      }),
    );
  }
  const chars = lastAttention.chars;
  maps.forEach((grid, h) => {
    const canvas = headsEl.children[h].querySelector("canvas")!;
    drawHeatmap(canvas, chars, grid, `Layer ${layer + 1}, head ${h + 1} of ${nHead}`);
  });
}

// ---- Drawing -----------------------------------------------------------------------------
let chartFrame = 0;
function scheduleChart(): void {
  if (chartFrame) return;
  chartFrame = requestAnimationFrame(() => {
    chartFrame = 0;
    drawLossChart(chart, { train, val, baseline });
  });
}
function redrawAll(): void {
  scheduleChart();
  drawHeads();
}
new ResizeObserver(() => redrawAll()).observe(document.querySelector("main")!);

setPhase("idle");
