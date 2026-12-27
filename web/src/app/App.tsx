import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  type Answer,
  ApiError,
  ask,
  type Doc,
  getDocuments,
  getHealth,
  getLog,
  type Health,
  saveKey,
  type Source,
} from "#backend";
import { AnswerView } from "./AnswerView";
import { count } from "./format";
import { Library } from "./Library";
import { Reader, type Target } from "./Reader";

const EXAMPLES = [
  "Does unlocking a phone count as a second factor?",
  "Which identity level requires showing up in person?",
  "Can two relying parties share the same MAC key?",
];

type Status = "loading" | "ready" | "locked" | { error: string };
interface Pending {
  question: string;
  sources: Source[] | null;
  text: string;
  status: string;
}

const messageOf = (error: unknown) =>
  error instanceof ApiError ? error.message : "Something went wrong. Try again.";

export function App() {
  const [status, setStatus] = useState<Status>("loading");
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<Doc[]>([]);
  const [excluded, setExcluded] = useState<ReadonlySet<string>>(new Set());
  const [question, setQuestion] = useState(
    () => new URLSearchParams(location.search).get("q") ?? "",
  );
  const [pending, setPending] = useState<Pending | null>(null);
  const [failure, setFailure] = useState<{ question: string; message: string } | null>(null);
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [view, setView] = useState<"ask" | "log">("ask");
  const [target, setTarget] = useState<Target | null>(null);
  const request = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => setDocuments(await getDocuments()), []);

  const connect = useCallback(async () => {
    setStatus("loading");
    try {
      setHealth(await getHealth());
      await refresh();
      setStatus("ready");
    } catch (error) {
      setStatus(
        error instanceof ApiError && error.status === 401
          ? "locked"
          : { error: messageOf(error) },
      );
    }
  }, [refresh]);

  useEffect(() => {
    void connect();
  }, [connect]);

  const selected = documents.filter((d) => !excluded.has(d.id));

  async function submit(text: string) {
    const asked = text.trim();
    if (asked.length < 3 || selected.length === 0) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setView("ask");
    setFailure(null);
    setPending({ question: asked, sources: null, text: "", status: "" });
    try {
      const answer = await ask(
        asked,
        selected.length === documents.length ? null : selected.map((d) => d.id),
        {
          onSources: (sources) => setPending((p) => p && { ...p, sources }),
          onStatus: (status) => setPending((p) => p && { ...p, status }),
          onText: (partial) => setPending((p) => p && { ...p, text: partial }),
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setAnswers((previous) => [answer, ...previous]);
      setQuestion("");
      setPending(null);
    } catch (error) {
      if (controller.signal.aborted) return; // Stopped, or replaced by a newer question.
      setFailure({ question: asked, message: messageOf(error) });
      setPending(null);
    }
  }

  function stop() {
    request.current?.abort();
    setPending(null);
  }

  // A question carried over from the landing page runs once the library is there.
  const carried = useRef(question);
  useEffect(() => {
    if (status !== "ready" || !carried.current || documents.length === 0) return;
    const text = carried.current;
    carried.current = "";
    history.replaceState(null, "", location.pathname);
    void submit(text);
  });

  if (status !== "ready") {
    return (
      <main className="gate">
        <h1>Sidenote</h1>
        {status === "loading" && <p role="status">Opening your library…</p>}
        {status === "locked" && <KeyForm onSaved={connect} />}
        {typeof status === "object" && (
          <>
            <p role="alert">{status.error}</p>
            <button type="button" className="button" onClick={connect}>
              Reconnect
            </button>
          </>
        )}
      </main>
    );
  }

  const blank = !pending && !failure && answers.length === 0;
  return (
    <div className="shell">
      <header className="top">
        <a href="../" className="wordmark">
          Sidenote
        </a>
        <nav aria-label="Workspace">
          <button type="button" aria-pressed={view === "ask"} onClick={() => setView("ask")}>
            Ask
          </button>
          {!health?.read_only && (
            <button type="button" aria-pressed={view === "log"} onClick={() => setView("log")}>
              Answer log
            </button>
          )}
        </nav>
      </header>

      <Library
        documents={documents}
        excluded={excluded}
        onExclude={setExcluded}
        onChanged={refresh}
        onOpen={(doc) => setTarget({ documentId: doc.id, title: doc.title })}
        readOnly={health?.read_only ?? false}
        note={health?.note}
        maxMb={health?.max_upload_mb ?? 20}
      />

      <main className="desk">
        {view === "log" ? (
          <Log onOpen={setTarget} />
        ) : (
          <>
            <form
              className="ask"
              onSubmit={(event) => {
                event.preventDefault();
                void submit(question);
              }}
            >
              <label htmlFor="question">
                Ask {scope(selected.length, documents.length)}
              </label>
              <div className="ask-row">
                <input
                  id="question"
                  value={question}
                  maxLength={1000}
                  autoComplete="off"
                  onChange={(event) => setQuestion(event.target.value)}
                />
                {pending ? (
                  <button type="button" className="button quiet" onClick={stop}>
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="button"
                    disabled={selected.length === 0 || question.trim().length < 3}
                  >
                    Find the answer
                  </button>
                )}
              </div>
              {documents.length > 0 && selected.length === 0 && (
                <p className="hint">Tick at least one document in the library to ask about it.</p>
              )}
            </form>

            {failure && (
              <section className="notice" role="alert">
                <h2>{failure.question}</h2>
                <p>{failure.message}</p>
                <button
                  type="button"
                  className="button quiet"
                  onClick={() => submit(failure.question)}
                >
                  Ask again
                </button>
              </section>
            )}
            {pending && <PendingView pending={pending} documents={selected.length} />}
            {blank && documents.length > 0 && (
              <section className="blank">
                <h2>What do you need to check?</h2>
                <p>
                  Each statement in the answer appears beside the passage it came from. Open a
                  passage to read it in place.
                </p>
                {documents.some((d) => d.filename.startsWith("sp800")) && (
                  <ul>
                    {EXAMPLES.map((example) => (
                      <li key={example}>
                        <button
                          type="button"
                          className="link-button"
                          onClick={() => {
                            setQuestion(example);
                            void submit(example);
                          }}
                        >
                          {example}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            )}
            {blank && documents.length === 0 && (
              <section className="blank">
                <h2>Your library is empty</h2>
                <p>
                  {health?.read_only
                    ? "This demo has no documents loaded yet."
                    : "Add a PDF, markdown or HTML file to the library, or load the sample library: four NIST publications on digital identity."}
                </p>
              </section>
            )}
            {answers.map((answer) => (
              <AnswerView key={answer.id} answer={answer} onOpen={setTarget} />
            ))}
          </>
        )}
      </main>
      <Reader target={target} onClose={() => setTarget(null)} />
    </div>
  );
}

function scope(selected: number, total: number): string {
  if (total === 0) return "your documents";
  return selected === total ? `all ${count(total, "document")}` : `${selected} of ${total} documents`;
}

function PendingView({ pending, documents }: { pending: Pending; documents: number }) {
  const step =
    pending.status ||
    (pending.sources
      ? `Reading ${count(pending.sources.length, "passage")}…`
      : `Searching ${count(documents, "document")}…`);
  return (
    <section className="answer" aria-busy="true">
      <h2>{pending.question}</h2>
      <p role="status" className="step">
        {step}
      </p>
      {pending.text ? (
        <p className="draft">{pending.text}</p>
      ) : (
        <div className="lines" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
      )}
    </section>
  );
}

function Log({ onOpen }: { onOpen: (target: Target) => void }) {
  const [entries, setEntries] = useState<Answer[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    getLog().then(setEntries, (reason) => setError(messageOf(reason)));
  }, []);
  if (error) return <p role="alert">{error}</p>;
  if (!entries) return <p role="status">Loading the log…</p>;
  if (entries.length === 0) {
    return (
      <section className="blank">
        <h2>No answers yet</h2>
        <p>Every answer is kept here with the passages and rankings behind it.</p>
      </section>
    );
  }
  return (
    <section className="log">
      <h1>Answer log</h1>
      <p>Every answer given, with the passages and rankings it was based on.</p>
      {entries.map((entry) => (
        <details key={entry.id}>
          <summary>
            <span>{entry.question}</span>
            <time dateTime={entry.asked_at}>
              {new Date(entry.asked_at).toLocaleString(undefined, {
                dateStyle: "medium",
                timeStyle: "short",
              })}
            </time>
          </summary>
          <AnswerView answer={entry} onOpen={onOpen} />
        </details>
      ))}
    </section>
  );
}

function KeyForm({ onSaved }: { onSaved: () => void }) {
  const [key, setKey] = useState("");
  function save(event: FormEvent) {
    event.preventDefault();
    saveKey(key.trim());
    onSaved();
  }
  return (
    <form onSubmit={save}>
      <label htmlFor="key">This library needs an access key</label>
      <div className="ask-row">
        <input
          id="key"
          type="password"
          value={key}
          onChange={(event) => setKey(event.target.value)}
        />
        <button type="submit" className="button" disabled={!key.trim()}>
          Open library
        </button>
      </div>
    </form>
  );
}
