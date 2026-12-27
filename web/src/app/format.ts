import type { Passage } from "./api";

/** "p. 5", "pp. 5–6", or nothing for formats without pages. */
export function pages(passage: Passage): string {
  const { page_start: from, page_end: to } = passage;
  if (from === null) return "";
  return to === null || to === from ? `p. ${from}` : `pp. ${from}–${to}`;
}

/** Split text around the quote so it can be marked. Whitespace may differ between the two. */
export function around(text: string, quote: string): [string, string, string] | null {
  const words = quote.trim().split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words[0]) return null;
  const match = new RegExp(words.join("\\s+")).exec(text);
  if (!match) return null;
  const end = match.index + match[0].length;
  return [text.slice(0, match.index), match[0], text.slice(end)];
}

export const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export const seconds = (ms: number) => (ms < 100 ? "under 0.1 s" : `${(ms / 1000).toFixed(1)} s`);
