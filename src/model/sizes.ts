/** Model sizes offered in the page, and text limits. Kept apart from the model so the page bundle stays small. */

export interface ModelSize {
  id: string;
  label: string;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  blockSize: number;
  batchSize: number;
}

/** Sizes picked so a laptop shows learning within a minute or two. */
export const MODEL_SIZES: readonly ModelSize[] = [
  { id: "tiny", label: "Tiny (2 layers, 4 heads)", nLayer: 2, nHead: 4, nEmbd: 48, blockSize: 48, batchSize: 8 },
  { id: "small", label: "Small (3 layers, 4 heads)", nLayer: 3, nHead: 4, nEmbd: 64, blockSize: 64, batchSize: 8 },
];

export const MIN_TEXT_CHARS = 200;
