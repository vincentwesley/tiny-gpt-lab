/**
 * The building blocks of a GPT, each with a hand-written forward and backward pass.
 *
 * The structure follows the CPU reference in llm.c by Andrej Karpathy (MIT licence,
 * see THIRD_PARTY_NOTICES.md), ported to TypeScript. Shapes use B (batch), T (time),
 * C (channels), NH (heads), V (vocab). Every array is flat and row-major. Backward
 * functions ADD into their gradient outputs, so callers zero gradients first.
 *
 * Functions take Float32Array or Float64Array: the app trains in 32-bit floats and
 * the gradient-check tests run the same code in 64-bit floats.
 */

export type Arr = Float32Array | Float64Array;
export type Ids = ArrayLike<number>;

/** out[b,t,:] = wte[token,:] + wpe[t,:] */
export function encoderForward(out: Arr, inp: Ids, wte: Arr, wpe: Arr, B: number, T: number, C: number): void {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const ix = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) out[o + i] = wte[ix + i] + wpe[p + i];
    }
  }
}

export function encoderBackward(dwte: Arr, dwpe: Arr, dout: Arr, inp: Ids, B: number, T: number, C: number): void {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const ix = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) {
        const d = dout[o + i];
        dwte[ix + i] += d;
        dwpe[p + i] += d;
      }
    }
  }
}

const LN_EPS = 1e-5;

export function layernormForward(
  out: Arr, mean: Arr, rstd: Arr, inp: Arr, weight: Arr, bias: Arr, B: number, T: number, C: number,
): void {
  for (let bt = 0; bt < B * T; bt++) {
    const x = bt * C;
    let m = 0;
    for (let i = 0; i < C; i++) m += inp[x + i];
    m /= C;
    let v = 0;
    for (let i = 0; i < C; i++) {
      const d = inp[x + i] - m;
      v += d * d;
    }
    v /= C;
    const s = 1 / Math.sqrt(v + LN_EPS);
    for (let i = 0; i < C; i++) out[x + i] = s * (inp[x + i] - m) * weight[i] + bias[i];
    mean[bt] = m;
    rstd[bt] = s;
  }
}

export function layernormBackward(
  dinp: Arr, dweight: Arr, dbias: Arr, dout: Arr, inp: Arr, weight: Arr, mean: Arr, rstd: Arr,
  B: number, T: number, C: number,
): void {
  for (let bt = 0; bt < B * T; bt++) {
    const x = bt * C;
    const m = mean[bt];
    const s = rstd[bt];
    let dnormMean = 0;
    let dnormNormMean = 0;
    for (let i = 0; i < C; i++) {
      const norm = (inp[x + i] - m) * s;
      const dnorm = weight[i] * dout[x + i];
      dnormMean += dnorm;
      dnormNormMean += dnorm * norm;
    }
    dnormMean /= C;
    dnormNormMean /= C;
    for (let i = 0; i < C; i++) {
      const norm = (inp[x + i] - m) * s;
      const dnorm = weight[i] * dout[x + i];
      dbias[i] += dout[x + i];
      dweight[i] += norm * dout[x + i];
      dinp[x + i] += (dnorm - dnormMean - norm * dnormNormMean) * s;
    }
  }
}

/** Reusable scratch space for transposes, one per float type. */
const scratch = new Map<string, Arr>();
function scratchOf(like: Arr, key: string, n: number): Arr {
  const k = `${key}:${like instanceof Float64Array ? 64 : 32}`;
  let s = scratch.get(k);
  if (!s || s.length < n) {
    s = like instanceof Float64Array ? new Float64Array(n) : new Float32Array(n);
    scratch.set(k, s);
  }
  return s;
}

/** dst (cols, rows) = src (rows, cols) transposed. */
function transpose(dst: Arr, src: Arr, rows: number, cols: number): void {
  for (let r = 0; r < rows; r++) {
    const o = r * cols;
    for (let c = 0; c < cols; c++) dst[c * rows + r] = src[o + c];
  }
}

/**
 * out (M,N) = A (M,K) @ Bt (N,K)^T (+ bias over N), or added into out when accumulate is set.
 * Both inputs are read along K, which keeps memory access sequential; a 4x4 block of
 * outputs is kept in local variables so every value loaded is used four times.
 */
function gemmNT(out: Arr, A: Arr, Bt: Arr, bias: Arr | null, M: number, N: number, K: number, accumulate: boolean): void {
  const M4 = M - (M % 4);
  const N4 = N - (N % 4);
  for (let m = 0; m < M4; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let n = 0; n < N4; n += 4) {
      const b0 = n * K, b1 = b0 + K, b2 = b1 + K, b3 = b2 + K;
      let c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      let c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
      for (let k = 0; k < K; k++) {
        const x0 = A[a0 + k], x1 = A[a1 + k], x2 = A[a2 + k], x3 = A[a3 + k];
        const y0 = Bt[b0 + k], y1 = Bt[b1 + k], y2 = Bt[b2 + k], y3 = Bt[b3 + k];
        c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
        c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
        c20 += x2 * y0; c21 += x2 * y1; c22 += x2 * y2; c23 += x2 * y3;
        c30 += x3 * y0; c31 += x3 * y1; c32 += x3 * y2; c33 += x3 * y3;
      }
      if (bias) {
        const z0 = bias[n], z1 = bias[n + 1], z2 = bias[n + 2], z3 = bias[n + 3];
        c00 += z0; c01 += z1; c02 += z2; c03 += z3;
        c10 += z0; c11 += z1; c12 += z2; c13 += z3;
        c20 += z0; c21 += z1; c22 += z2; c23 += z3;
        c30 += z0; c31 += z1; c32 += z2; c33 += z3;
      }
      const o0 = m * N + n;
      const o1 = (m + 1) * N + n;
      const o2 = (m + 2) * N + n;
      const o3 = (m + 3) * N + n;
      if (accumulate) {
        out[o0] += c00; out[o0 + 1] += c01; out[o0 + 2] += c02; out[o0 + 3] += c03;
        out[o1] += c10; out[o1 + 1] += c11; out[o1 + 2] += c12; out[o1 + 3] += c13;
        out[o2] += c20; out[o2 + 1] += c21; out[o2 + 2] += c22; out[o2 + 3] += c23;
        out[o3] += c30; out[o3 + 1] += c31; out[o3 + 2] += c32; out[o3 + 3] += c33;
      } else {
        out[o0] = c00; out[o0 + 1] = c01; out[o0 + 2] = c02; out[o0 + 3] = c03;
        out[o1] = c10; out[o1 + 1] = c11; out[o1 + 2] = c12; out[o1 + 3] = c13;
        out[o2] = c20; out[o2 + 1] = c21; out[o2 + 2] = c22; out[o2 + 3] = c23;
        out[o3] = c30; out[o3 + 1] = c31; out[o3 + 2] = c32; out[o3 + 3] = c33;
      }
    }
  }
  // Leftover rows and columns.
  for (let m = 0; m < M; m++) {
    const nStart = m < M4 ? N4 : 0;
    const a = m * K;
    for (let n = nStart; n < N; n++) {
      const b = n * K;
      let v = bias ? bias[n] : 0;
      for (let k = 0; k < K; k++) v += A[a + k] * Bt[b + k];
      const o = m * N + n;
      out[o] = accumulate ? out[o] + v : v;
    }
  }
}

/** out (B,T,OC) = inp (B,T,C) @ weight (OC,C)^T + bias (OC) */
export function matmulForward(
  out: Arr, inp: Arr, weight: Arr, bias: Arr | null, B: number, T: number, C: number, OC: number,
): void {
  gemmNT(out, inp, weight, bias, B * T, OC, C, false);
}

export function matmulBackward(
  dinp: Arr, dweight: Arr, dbias: Arr | null, dout: Arr, inp: Arr, weight: Arr,
  B: number, T: number, C: number, OC: number,
): void {
  const BT = B * T;
  // dinp (BT,C) += dout (BT,OC) @ weight (OC,C)  ->  needs weight transposed to (C,OC).
  const wT = scratchOf(weight, "wT", C * OC);
  transpose(wT, weight, OC, C);
  gemmNT(dinp, dout, wT, null, BT, C, OC, true);
  // dweight (OC,C) += dout^T (OC,BT) @ inp (BT,C)  ->  both transposed so the sum runs along BT.
  const doutT = scratchOf(dout, "doutT", OC * BT);
  const inpT = scratchOf(inp, "inpT", C * BT);
  transpose(doutT, dout, BT, OC);
  transpose(inpT, inp, BT, C);
  gemmNT(dweight, doutT, inpT, null, OC, C, BT, true);
  if (dbias) {
    for (let j = 0; j < OC; j++) {
      let s = 0;
      const o = j * BT;
      for (let i = 0; i < BT; i++) s += doutT[o + i];
      dbias[j] += s;
    }
  }
}

/**
 * Causal multi-head self-attention.
 * inp holds q, k, v side by side: (B, T, 3C). out is (B, T, C).
 * preatt and att are (B, NH, T, T); only the lower triangle is used.
 */
export function attentionForward(
  out: Arr, preatt: Arr, att: Arr, inp: Arr, B: number, T: number, C: number, NH: number,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < NH; h++) {
        const q = b * T * C3 + t * C3 + h * hs;
        const row = b * NH * T * T + h * T * T + t * T;
        let maxval = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) {
          const k = b * T * C3 + t2 * C3 + h * hs + C;
          let val = 0;
          for (let i = 0; i < hs; i++) val += inp[q + i] * inp[k + i];
          val *= scale;
          if (val > maxval) maxval = val;
          preatt[row + t2] = val;
        }
        let expsum = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const e = Math.exp(preatt[row + t2] - maxval);
          expsum += e;
          att[row + t2] = e;
        }
        const inv = expsum === 0 ? 0 : 1 / expsum;
        for (let t2 = 0; t2 < T; t2++) {
          if (t2 <= t) att[row + t2] *= inv;
          else {
            att[row + t2] = 0;
            preatt[row + t2] = 0;
          }
        }
        const o = b * T * C + t * C + h * hs;
        for (let i = 0; i < hs; i++) out[o + i] = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const v = b * T * C3 + t2 * C3 + h * hs + 2 * C;
          const a = att[row + t2];
          for (let i = 0; i < hs; i++) out[o + i] += a * inp[v + i];
        }
      }
    }
  }
}

export function attentionBackward(
  dinp: Arr, dpreatt: Arr, datt: Arr, dout: Arr, inp: Arr, att: Arr,
  B: number, T: number, C: number, NH: number,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < NH; h++) {
        const row = b * NH * T * T + h * T * T + t * T;
        const q = b * T * C3 + t * C3 + h * hs;
        const o = b * T * C + t * C + h * hs;
        // Into att and the values.
        for (let t2 = 0; t2 <= t; t2++) {
          const v = b * T * C3 + t2 * C3 + h * hs + 2 * C;
          const a = att[row + t2];
          let d = 0;
          for (let i = 0; i < hs; i++) {
            d += inp[v + i] * dout[o + i];
            dinp[v + i] += a * dout[o + i];
          }
          datt[row + t2] += d;
        }
        // Softmax backward: dpre[j] = att[j] * (datt[j] - sum_k att[k] * datt[k]).
        let dot = 0;
        for (let t2 = 0; t2 <= t; t2++) dot += att[row + t2] * datt[row + t2];
        for (let t2 = 0; t2 <= t; t2++) dpreatt[row + t2] += att[row + t2] * (datt[row + t2] - dot);
        // Into q and k.
        for (let t2 = 0; t2 <= t; t2++) {
          const k = b * T * C3 + t2 * C3 + h * hs + C;
          const d = dpreatt[row + t2] * scale;
          if (d === 0) continue;
          for (let i = 0; i < hs; i++) {
            dinp[q + i] += inp[k + i] * d;
            dinp[k + i] += inp[q + i] * d;
          }
        }
      }
    }
  }
}

const GELU_SCALE = Math.sqrt(2 / Math.PI);

/** GELU, tanh approximation (as in GPT-2). */
export function geluForward(out: Arr, inp: Arr, N: number): void {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    const cube = 0.044715 * x * x * x;
    out[i] = 0.5 * x * (1 + Math.tanh(GELU_SCALE * (x + cube)));
  }
}

export function geluBackward(dinp: Arr, inp: Arr, dout: Arr, N: number): void {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    const cube = 0.044715 * x * x * x;
    const arg = GELU_SCALE * (x + cube);
    const th = Math.tanh(arg);
    const sech2 = 1 - th * th;
    const local = 0.5 * (1 + th) + x * 0.5 * sech2 * GELU_SCALE * (1 + 3 * 0.044715 * x * x);
    dinp[i] += local * dout[i];
  }
}

export function residualForward(out: Arr, inp1: Arr, inp2: Arr, N: number): void {
  for (let i = 0; i < N; i++) out[i] = inp1[i] + inp2[i];
}

export function residualBackward(dinp1: Arr, dinp2: Arr, dout: Arr, N: number): void {
  for (let i = 0; i < N; i++) {
    dinp1[i] += dout[i];
    dinp2[i] += dout[i];
  }
}

/** Row-wise softmax over the last axis (V). */
export function softmaxForward(probs: Arr, logits: Arr, B: number, T: number, V: number): void {
  for (let bt = 0; bt < B * T; bt++) {
    const r = bt * V;
    let maxval = -Infinity;
    for (let i = 0; i < V; i++) if (logits[r + i] > maxval) maxval = logits[r + i];
    let sum = 0;
    for (let i = 0; i < V; i++) {
      const e = Math.exp(logits[r + i] - maxval);
      probs[r + i] = e;
      sum += e;
    }
    for (let i = 0; i < V; i++) probs[r + i] /= sum;
  }
}

export function crossentropyForward(losses: Arr, probs: Arr, targets: Ids, B: number, T: number, V: number): void {
  for (let bt = 0; bt < B * T; bt++) {
    losses[bt] = -Math.log(Math.max(probs[bt * V + targets[bt]], 1e-30));
  }
}

/** Combined softmax + cross-entropy backward: dlogits += (probs - onehot) * dloss. */
export function crossentropySoftmaxBackward(
  dlogits: Arr, dlosses: Arr, probs: Arr, targets: Ids, B: number, T: number, V: number,
): void {
  for (let bt = 0; bt < B * T; bt++) {
    const r = bt * V;
    const d = dlosses[bt];
    const ix = targets[bt];
    for (let i = 0; i < V; i++) dlogits[r + i] += (probs[r + i] - (i === ix ? 1 : 0)) * d;
  }
}
