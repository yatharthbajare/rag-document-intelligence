import { useEffect, useRef, useState } from "react";
import { ApiError, getPassages, type Passage } from "#backend";
import { around, pages } from "./format";

export interface Target {
  documentId: string;
  title: string;
  passageId?: string;
  quote?: string;
}

/** The whole document in a side panel, scrolled to the cited passage with the quote marked. */
export function Reader({ target, onClose }: { target: Target | null; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [passages, setPassages] = useState<Passage[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!target) return;
    dialog.current?.showModal();
    setPassages(null);
    setError("");
    let current = true;
    getPassages(target.documentId).then(
      (loaded) => current && setPassages(loaded),
      (reason) => {
        if (!current) return;
        const gone = reason instanceof ApiError && reason.status === 404;
        setError(
          gone
            ? "This document has been removed from the library, so only the quote is left."
            : "Couldn't open the document. Close this and try again.",
        );
      },
    );
    return () => {
      current = false;
    };
  }, [target]);

  useEffect(() => {
    if (passages) dialog.current?.querySelector("[data-cited]")?.scrollIntoView({ block: "center" });
  }, [passages]);

  return (
    <dialog
      ref={dialog}
      className="reader"
      aria-labelledby="reader-title"
      onClose={onClose}
      onClick={(event) => event.target === dialog.current && dialog.current.close()}
    >
      {target && (
        <div className="reader-body">
          <header>
            <h2 id="reader-title">{target.title}</h2>
            <button type="button" className="button quiet" onClick={() => dialog.current?.close()}>
              Close
            </button>
          </header>
          <div className="reader-text" tabIndex={0}>
            {error && <p role="alert">{error}</p>}
            {!passages && !error && <p role="status">Opening the document…</p>}
            {passages?.map((passage, index) => (
              <Section
                key={passage.id}
                passage={passage}
                heading={passage.section.join() !== passages[index - 1]?.section.join()}
                cited={passage.id === target.passageId}
                quote={passage.id === target.passageId ? target.quote : undefined}
              />
            ))}
          </div>
        </div>
      )}
    </dialog>
  );
}

interface SectionProps {
  passage: Passage;
  heading: boolean;
  cited: boolean;
  quote?: string;
}

function Section({ passage, heading, cited, quote }: SectionProps) {
  const parts = quote ? around(passage.text, quote) : null;
  return (
    <section data-cited={cited || undefined}>
      {heading && passage.section.length > 0 && <h3>{passage.section.at(-1)}</h3>}
      {cited && passage.page_start !== null && <p className="page">{pages(passage)}</p>}
      <p className="text">
        {parts ? (
          <>
            {parts[0]}
            <mark>{parts[1]}</mark>
            {parts[2]}
          </>
        ) : (
          passage.text
        )}
      </p>
    </section>
  );
}
