/** Character-level tokenizer: every distinct character in the text is one token. */

export const MAX_VOCAB = 256;

export class CharTokenizer {
  readonly chars: string[];
  private readonly index: Map<string, number>;

  constructor(chars: string[]) {
    this.chars = chars;
    this.index = new Map(chars.map((c, i) => [c, i]));
  }

  /** Builds the vocabulary from a text. Characters are code points, so emoji count as one. */
  static fromText(text: string): CharTokenizer {
    const set = new Set<string>();
    for (const ch of text) set.add(ch);
    const chars = [...set].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    if (chars.length > MAX_VOCAB) {
      throw new RangeError(`This text has ${chars.length} different characters; the lab handles up to ${MAX_VOCAB}.`);
    }
    return new CharTokenizer(chars);
  }

  get vocabSize(): number {
    return this.chars.length;
  }

  /** Encodes text to token ids. Unknown characters are skipped. */
  encode(text: string): Int32Array {
    const out: number[] = [];
    for (const ch of text) {
      const id = this.index.get(ch);
      if (id !== undefined) out.push(id);
    }
    return Int32Array.from(out);
  }

  decode(ids: ArrayLike<number>): string {
    let s = "";
    for (let i = 0; i < ids.length; i++) s += this.chars[ids[i]] ?? "";
    return s;
  }

  /** The distinct characters of `text` that are not in the vocabulary, in the order they first appear. */
  unknown(text: string): string[] {
    const out = new Set<string>();
    for (const ch of text) if (!this.index.has(ch)) out.add(ch);
    return [...out];
  }

  has(ch: string): boolean {
    return this.index.has(ch);
  }
}
