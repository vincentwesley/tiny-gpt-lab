/** Texts bundled with the lab. Each is public domain; sources are in THIRD_PARTY_NOTICES.md. */
export interface BundledText {
  id: string;
  label: string;
  /** One line shown under the choice. */
  about: string;
  url: string;
  /** Default text for the attention view. */
  attentionPrompt: string;
}

export const TEXTS: readonly BundledText[] = [
  {
    id: "shakespeare",
    label: "Shakespeare",
    about: "About 1 MB of lines from his plays, the classic tiny-model test.",
    url: "texts/shakespeare.txt",
    attentionPrompt: "ROMEO:\nBut soft, what light",
  },
  {
    id: "names",
    label: "Baby names",
    about: "32,000 common US baby names, one per line. It learns to invent new ones.",
    url: "texts/names.txt",
    attentionPrompt: "\nemma\nolivia\nisabella\n",
  },
];

export const OWN_TEXT_ID = "own";
/** Longest text we accept from a paste (characters), so the page stays responsive. */
export const MAX_OWN_CHARS = 2_000_000;
