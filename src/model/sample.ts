import type { Arr } from "./layers";

/**
 * Picks a token from probabilities sharpened or flattened by temperature.
 * Temperature 0 (or below 0.01) always picks the most likely token.
 */
export function sampleToken(probs: Arr, temperature: number, rand: () => number): number {
  const V = probs.length;
  if (temperature < 0.01) {
    let best = 0;
    for (let i = 1; i < V; i++) if (probs[i] > probs[best]) best = i;
    return best;
  }
  // p^(1/temperature), renormalised: same as softmax(logits / temperature).
  const w = new Float64Array(V);
  let sum = 0;
  const inv = 1 / temperature;
  for (let i = 0; i < V; i++) {
    w[i] = Math.pow(Math.max(probs[i], 0), inv);
    sum += w[i];
  }
  if (!(sum > 0) || !Number.isFinite(sum)) return sampleToken(probs, 0, rand);
  let r = rand() * sum;
  for (let i = 0; i < V; i++) {
    r -= w[i];
    if (r <= 0) return i;
  }
  return V - 1;
}
