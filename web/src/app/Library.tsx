import { type DragEvent, useRef, useState } from "react";
import { ApiError, type Doc, loadSamples, remove, upload } from "#backend";
import { count } from "./format";

interface Props {
  documents: Doc[];
  excluded: ReadonlySet<string>;
  onExclude: (ids: ReadonlySet<string>) => void;
  onChanged: () => Promise<void>;
  onOpen: (doc: Doc) => void;
  readOnly: boolean;
  note?: string;
  maxMb: number;
}

const TYPES = { pdf: "PDF", markdown: "Markdown", html: "HTML" } as const;

export function Library(props: Props) {
  const { documents, excluded, onExclude, onChanged, onOpen, readOnly, note, maxMb } = props;
  const [busy, setBusy] = useState("");
  const [errors, setErrors] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  async function run(label: string, task: () => Promise<void>, name = "") {
    setBusy(label);
    try {
      await task();
      await onChanged();
    } catch (error) {
      const message = error instanceof ApiError ? error.message : "That didn't work. Try again.";
      setErrors((previous) => [...previous, name ? `${name}: ${message}` : message]);
    } finally {
      setBusy("");
    }
  }

  async function add(files: File[]) {
    setErrors([]);
    for (const [index, file] of files.entries()) {
      const place = files.length > 1 ? ` (${index + 1} of ${files.length})` : "";
      await run(`Reading ${file.name}${place}…`, () => upload(file), file.name);
    }
  }

  function toggle(id: string) {
    const next = new Set(excluded);
    if (!next.delete(id)) next.add(id);
    onExclude(next);
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    if (!readOnly && !busy) void add([...event.dataTransfer.files]);
  }

  return (
    <aside
      className="library"
      aria-label="Library"
      data-dragging={dragging || undefined}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(!readOnly);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false);
      }}
      onDrop={drop}
    >
      <h2>Library</h2>
      <ul>
        {documents.map((doc) => (
          <li key={doc.id}>
            <input
              type="checkbox"
              id={`use-${doc.id}`}
              checked={!excluded.has(doc.id)}
              onChange={() => toggle(doc.id)}
            />
            <div>
              <label htmlFor={`use-${doc.id}`}>{doc.title}</label>
              <p>
                {TYPES[doc.file_type]},{" "}
                {doc.pages ? count(doc.pages, "page") : count(doc.passages, "passage")}
              </p>
              {removing === doc.id ? (
                <p className="row-actions">
                  <button
                    type="button"
                    className="link-button danger"
                    disabled={!!busy}
                    onClick={() => {
                      setErrors([]);
                      setRemoving(null);
                      void run("Removing…", () => remove(doc.id), doc.title);
                    }}
                  >
                    Remove document
                  </button>
                  <button type="button" className="link-button" onClick={() => setRemoving(null)}>
                    Keep
                  </button>
                </p>
              ) : (
                <p className="row-actions">
                  <button type="button" className="link-button" onClick={() => onOpen(doc)}>
                    Read<span className="visually-hidden"> {doc.title}</span>
                  </button>
                  {!readOnly && (
                    <button
                      type="button"
                      className="link-button"
                      onClick={() => setRemoving(doc.id)}
                    >
                      Remove<span className="visually-hidden"> {doc.title}</span>
                    </button>
                  )}
                </p>
              )}
            </div>
          </li>
        ))}
      </ul>

      <div role="status" className="busy">
        {busy}
      </div>
      {errors.length > 0 && (
        <ul role="alert" className="errors">
          {errors.map((error) => (
            <li key={error}>{error}</li>
          ))}
        </ul>
      )}

      {note && <p className="about">{note}</p>}
      {!readOnly && (
        <div className="add">
          <input
            ref={picker}
            type="file"
            multiple
            hidden
            accept=".pdf,.md,.markdown,.html,.htm"
            onChange={(event) => {
              const files = [...(event.target.files ?? [])];
              event.target.value = ""; // So choosing the same file again still fires.
              void add(files);
            }}
          />
          <button
            type="button"
            className="button quiet"
            disabled={!!busy}
            onClick={() => picker.current?.click()}
          >
            Add documents
          </button>
          {documents.length === 0 && (
            <button
              type="button"
              className="button"
              disabled={!!busy}
              onClick={() => {
                setErrors([]);
                void run("Indexing 4 sample documents. This takes about a minute…", loadSamples);
              }}
            >
              Load the sample library
            </button>
          )}
          <p>PDF, markdown or HTML, up to {maxMb} MB each. You can also drop files here.</p>
        </div>
      )}
    </aside>
  );
}
