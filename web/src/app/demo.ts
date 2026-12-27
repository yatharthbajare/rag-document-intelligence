/** Stands in for api.ts in the browser demo. There is no server: everything runs on this page. */
import { env } from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { type Answer, ApiError, type AskHandlers, type Doc, type Health, type Passage } from "./api";
import { createEmbedder, type Embed, find, type LibraryFile } from "./demo-search";

export * from "./api";

env.wasm.wasmPaths = { wasm };
env.wasm.numThreads = 1; // More threads need headers that a static host can't send.

const FILES = "../demo/"; // Relative to the workspace page, so the site can live at any path.
const OFFLINE = "Couldn't download the demo's files. Check your connection, then try again.";

async function download(path: string, onProgress?: (bytes: number) => void): Promise<Uint8Array> {
  try {
    const response = await fetch(FILES + path);
    if (!response.ok || !response.body) throw new Error(String(response.status));
    const chunks: Uint8Array[] = [];
    let size = 0;
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      size += value.length;
      onProgress?.(size);
    }
    const whole = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      whole.set(chunk, offset);
      offset += chunk.length;
    }
    return whole;
  } catch {
    throw new ApiError(OFFLINE, 0);
  }
}
const json = async (path: string) => JSON.parse(new TextDecoder().decode(await download(path)));

/** Run once and share the result, but let a failed attempt be retried. */
function once<T>(task: () => Promise<T>): () => Promise<T> {
  let result: Promise<T> | null = null;
  return () =>
    (result ??= task().catch((error) => {
      result = null;
      throw error;
    }));
}

const library = once<LibraryFile>(() => json("library.json"));
const vectors = once(async () => new Int8Array((await download("vectors.bin")).buffer));

let progress = "";
let report: ((status: string) => void) | null = null;
function announce(status: string) {
  progress = status;
  report?.(status);
}
const embedder = once<Embed>(async () => {
  const folder = `models/${(await library()).model}/`;
  const megabytes = (bytes: number) => Math.round(bytes / 1e6);
  const [model, tokenizer, config] = await Promise.all([
    download(`${folder}onnx/model_quantized.onnx`, (bytes) =>
      announce(`Downloading the search model, ${megabytes(bytes)} of 34 MB. This happens once…`),
    ),
    json(`${folder}tokenizer.json`),
    json(`${folder}tokenizer_config.json`),
  ]);
  announce("Starting the search model…");
  return createEmbedder(model, tokenizer, config);
});

export async function getHealth(): Promise<Health> {
  return {
    mode: "extractive",
    read_only: true,
    needs_key: false,
    max_upload_mb: 0,
    note: "This demo runs in your browser, so your questions stay on your device. The full version also takes your own files, ranks passages a second time, and can write answers with a language model.",
  };
}
export const getDocuments = async (): Promise<Doc[]> => (await library()).documents;
export const getPassages = async (id: string): Promise<Passage[]> =>
  (await library()).passages.filter((passage) => passage.document_id === id);

export async function ask(
  question: string,
  documentIds: string[] | null,
  handlers: AskHandlers,
  signal: AbortSignal,
): Promise<Answer> {
  report = (status) => !signal.aborted && handlers.onStatus?.(status);
  if (progress) report(progress);
  const [loaded, rows, embed] = await Promise.all([library(), vectors(), embedder()]);
  announce("");
  const asked = new Date();
  const started = performance.now();
  const query = await embed(loaded.queryPrefix + question);
  const { sources, statements } = find(query, loaded, rows, documentIds);
  const elapsed = Math.round(performance.now() - started);
  return {
    id: crypto.randomUUID(),
    asked_at: asked.toISOString(),
    question,
    answered: statements.length > 0,
    mode: "extractive",
    model: loaded.model,
    statements,
    sources,
    retrieval_ms: elapsed,
    total_ms: elapsed,
  };
}
