export type FileType = "pdf" | "markdown" | "html";

export interface Doc {
  id: string;
  title: string;
  filename: string;
  file_type: FileType;
  pages: number | null;
  passages: number;
}

export interface Passage {
  id: string;
  document_id: string;
  title: string;
  ordinal: number;
  text: string;
  section: string[];
  page_start: number | null;
  page_end: number | null;
}

export interface Source {
  passage: Passage;
  relevance: number;
  dense_rank: number | null;
  keyword_rank: number | null;
  rerank_rank: number | null; // The browser demo has no reranker.
}

export interface Citation {
  source: number;
  quote: string;
  support: number;
}

export interface Statement {
  text: string;
  citations: Citation[];
  status: "supported" | "weak" | "uncited";
}

export interface Answer {
  id: string;
  asked_at: string;
  question: string;
  answered: boolean;
  mode: "extractive" | "generative";
  model: string;
  statements: Statement[];
  sources: Source[];
  retrieval_ms: number;
  total_ms: number;
}

export interface Health {
  mode: "extractive" | "generative";
  read_only: boolean;
  needs_key: boolean;
  max_upload_mb: number;
  note?: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

const KEY = "sidenote-api-key";
export const saveKey = (key: string) => sessionStorage.setItem(KEY, key);

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const key = sessionStorage.getItem(KEY);
  if (key) headers.set("X-API-Key", key);
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { ...init, headers });
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError("Can't reach the server. Check that it's running, then try again.", 0);
  }
  if (!response.ok) throw new ApiError(await describe(response), response.status);
  return response;
}

async function describe(response: Response): Promise<string> {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return String(detail[0]?.msg).replace(/^Value error, /, "");
  } catch {
    // Not JSON, for example a proxy's error page.
  }
  return `The server answered with an error (${response.status}).`;
}

export const getHealth = async (): Promise<Health> => (await request("/health")).json();
export const getDocuments = async (): Promise<Doc[]> => (await request("/documents")).json();
export const getPassages = async (id: string): Promise<Passage[]> =>
  (await request(`/documents/${id}/passages`)).json();
export const getLog = async (): Promise<Answer[]> => (await request("/audit?limit=100")).json();

export async function upload(file: File): Promise<void> {
  const body = new FormData();
  body.append("file", file);
  await request("/documents", { method: "POST", body });
}
export async function loadSamples(): Promise<void> {
  await request("/documents/samples", { method: "POST" });
}
export async function remove(id: string): Promise<void> {
  await request(`/documents/${id}`, { method: "DELETE" });
}

/** Split complete server-sent events off the front of a buffer. */
export function takeEvents(buffer: string): { events: [string, unknown][]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.map((block): [string, unknown] => {
    const [first = "", second = ""] = block.split("\n");
    return [first.replace("event: ", ""), JSON.parse(second.replace("data: ", ""))];
  });
  return { events, rest };
}

export interface AskHandlers {
  onSources: (sources: Source[]) => void;
  onText: (text: string) => void;
  onStatus?: (status: string) => void;
}

export async function ask(
  question: string,
  documentIds: string[] | null,
  handlers: AskHandlers,
  signal: AbortSignal,
): Promise<Answer> {
  const response = await request("/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, document_ids: documentIds }),
    signal,
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const { events, rest } = takeEvents(buffer + value);
    buffer = rest;
    for (const [name, data] of events) {
      if (name === "sources") handlers.onSources(data as Source[]);
      else if (name === "text") handlers.onText(data as string);
      else if (name === "answer") return data as Answer;
      else if (name === "error") throw new ApiError(data as string, 500);
    }
  }
  throw new ApiError("The connection dropped before the answer finished. Try again.", 0);
}
