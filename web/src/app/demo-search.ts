import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import type { Doc, Passage, Source, Statement } from "./api";

export interface LibraryFile {
  model: string;
  queryPrefix: string;
  dimensions: number;
  documents: Doc[];
  passages: Passage[];
  quotes: [passage: number, sentence: string][];
}

export type Embed = (text: string) => Promise<Float32Array>;

const TOP_PASSAGES = 6;
const TOP_QUOTES = 3;
/** Below this the best passage is rarely an answer. Set on the tuning half of eval/questions.py. */
const CLEAR_MATCH = 0.6;

export async function createEmbedder(
  model: Uint8Array,
  tokenizer: object,
  tokenizerConfig: object,
): Promise<Embed> {
  const session = await ort.InferenceSession.create(model);
  const tokens = new Tokenizer(tokenizer, tokenizerConfig);
  return async (text) => {
    const ids = tokens.encode(text).ids.slice(0, 512);
    const input = (value: (id: number) => number) =>
      new ort.Tensor("int64", BigInt64Array.from(ids, (id) => BigInt(value(id))), [1, ids.length]);
    const feeds: Record<string, ort.Tensor> = {
      input_ids: input((id) => id),
      attention_mask: input(() => 1),
      token_type_ids: input(() => 0),
    };
    const output = await session.run(
      Object.fromEntries(session.inputNames.map((name) => [name, feeds[name]!])),
    );
    const hidden = output[session.outputNames[0]!]!;
    // This model's sentence vector is the hidden state of the first token.
    const vector = (hidden.data as Float32Array).slice(0, hidden.dims[2]);
    const length = Math.hypot(...vector);
    return vector.map((value) => value / length);
  };
}

export interface Found {
  sources: Source[];
  statements: Statement[];
}

/** The server's vector search, then the sentences closest to the question, quoted as they are. */
export function find(
  query: Float32Array,
  library: LibraryFile,
  vectors: Int8Array,
  documentIds: string[] | null,
): Found {
  const { passages, quotes, dimensions } = library;
  const similarity = (row: number) => {
    let sum = 0;
    const start = row * dimensions;
    for (let i = 0; i < dimensions; i++) sum += query[i]! * vectors[start + i]!;
    return sum / 127;
  };
  const top = passages
    .map((passage, index) => ({ passage, index }))
    .filter(({ passage }) => !documentIds || documentIds.includes(passage.document_id))
    .map((entry) => ({ ...entry, score: similarity(entry.index) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, TOP_PASSAGES);
  const sources = top.map(({ passage, score }, rank): Source => {
    return { passage, relevance: score, dense_rank: rank + 1, keyword_rank: null, rerank_rank: null };
  });
  const clear = (top[0]?.score ?? 0) >= CLEAR_MATCH;
  const position = new Map(top.map(({ index }, rank) => [index, rank + 1]));
  const statements = quotes
    .map(([owner, text], index) => ({ source: position.get(owner), text, index }))
    .filter((quote) => quote.source !== undefined)
    .map((quote) => ({ ...quote, score: similarity(passages.length + quote.index) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, TOP_QUOTES)
    .map(({ source, text }): Statement => {
      return {
        text: text.replace(/^- /, ""),
        citations: [{ source: source!, quote: text, support: 1 }],
        status: clear ? "supported" : "weak",
      };
    });
  return { sources, statements };
}
