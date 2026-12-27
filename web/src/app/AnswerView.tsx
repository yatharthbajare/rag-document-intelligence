import { useState } from "react";
import type { Answer, Citation, Source } from "./api";
import { count, pages, seconds } from "./format";
import type { Target } from "./Reader";

interface Props {
  answer: Answer;
  onOpen: (target: Target) => void;
}

export function AnswerView({ answer, onOpen }: Props) {
  const [active, setActive] = useState<number | null>(null);
  const open = (source: Source, quote?: string) =>
    onOpen({
      documentId: source.passage.document_id,
      title: source.passage.title,
      passageId: source.passage.id,
      quote,
    });

  const quoted = answer.mode === "extractive";
  return (
    <article className="answer">
      <h2>{answer.question}</h2>
      {quoted && answer.statements.some((s) => s.status === "weak") && (
        <p className="none">
          No clear answer in the selected documents. These are the closest sentences.
        </p>
      )}
      {answer.answered ? (
        <ol className="statements">
          {answer.statements.map((statement, index) => (
            <li key={index} data-active={active === index || undefined}>
              <div className="statement">
                <p>
                  {statement.status === "supported" ? <mark>{statement.text}</mark> : statement.text}
                </p>
                {!quoted && statement.status !== "supported" && (
                  <p className="flag">
                    {statement.status === "weak"
                      ? "Check this one. The cited passage may not say it."
                      : "No source given. Treat this as unverified."}
                  </p>
                )}
              </div>
              <div className="notes">
                {statement.citations.map((citation) => (
                  <Note
                    key={citation.source}
                    citation={citation}
                    source={answer.sources[citation.source - 1]!}
                    showQuote={!quoted}
                    onOpen={open}
                    onActive={(on) => setActive(on ? index : null)}
                  />
                ))}
              </div>
            </li>
          ))}
        </ol>
      ) : (
        <p className="none">
          {answer.sources.length > 0
            ? "The closest passages don't answer this. They're listed below in case they help."
            : "Nothing in the selected documents answers this. Try the words the document itself would use, or add a document that covers it."}
        </p>
      )}

      <footer>
        <p>
          {quoted
            ? "Quoted word for word from your documents. No language model is connected, so read each quote in context."
            : `Written by ${answer.model} and checked against each source.`}{" "}
          Answered in {seconds(answer.total_ms)}.
        </p>
        {answer.sources.length > 0 && (
          <details>
            <summary>How {count(answer.sources.length, "passage was", "passages were")} chosen</summary>
            <Ranks sources={answer.sources} onOpen={open} />
          </details>
        )}
      </footer>
    </article>
  );
}

interface NoteProps {
  citation: Citation;
  source: Source;
  showQuote: boolean;
  onOpen: (source: Source, quote: string) => void;
  onActive: (active: boolean) => void;
}

function Note({ citation, source, showQuote, onOpen, onActive }: NoteProps) {
  const { passage } = source;
  return (
    <button
      type="button"
      className="note"
      onClick={() => onOpen(source, citation.quote)}
      onPointerEnter={() => onActive(true)}
      onPointerLeave={() => onActive(false)}
      onFocus={() => onActive(true)}
      onBlur={() => onActive(false)}
    >
      {showQuote && <span className="quote">“{citation.quote.replace(/^- /, "")}”</span>}
      <span className="where">{passage.section.at(-1) ?? passage.title}</span>
      <span className="from">
        {[passage.section.length ? passage.title : "", pages(passage)].filter(Boolean).join(", ")}
      </span>
      <span className="action">Read in place</span>
    </button>
  );
}

function Ranks({ sources, onOpen }: { sources: Source[]; onOpen: (source: Source) => void }) {
  const keywords = sources.some((source) => source.keyword_rank !== null);
  const reranked = sources.some((source) => source.rerank_rank !== null);
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th scope="col">Passage</th>
            <th scope="col">Meaning</th>
            {keywords && <th scope="col">Keywords</th>}
            {reranked && <th scope="col">Close reading</th>}
          </tr>
        </thead>
        <tbody>
          {sources.map((source) => (
            <tr key={source.passage.id}>
              <th scope="row">
                <button type="button" className="link-button" onClick={() => onOpen(source)}>
                  {source.passage.section.at(-1) ?? source.passage.title}
                </button>
              </th>
              <td>{source.dense_rank ?? "–"}</td>
              {keywords && <td>{source.keyword_rank ?? "–"}</td>}
              {reranked && <td>{source.rerank_rank}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <p>Each column is the passage's rank at that step. A dash means the step didn't find it.</p>
    </div>
  );
}
