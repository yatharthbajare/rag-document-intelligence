import { expect, test } from "vitest";
import { type Passage, takeEvents } from "./api";
import { find, type LibraryFile } from "./demo-search";
import { around, pages, seconds } from "./format";

const passage = { page_start: 5, page_end: 5 } as Parameters<typeof pages>[0];

test("page labels", () => {
  expect(pages(passage)).toBe("p. 5");
  expect(pages({ ...passage, page_end: 6 })).toBe("pp. 5–6");
  expect(pages({ ...passage, page_start: null, page_end: null })).toBe("");
});

test("finds a quote whose spacing or punctuation would trip a naive search", () => {
  expect(around("A (b)\n  c. D", "(b) c.")).toEqual(["A ", "(b)\n  c.", " D"]);
  expect(around("A", "missing")).toBeNull();
  expect(around("A", "  ")).toBeNull();
});

test("events split across network chunks", () => {
  const first = takeEvents('event: text\ndata: "a\\n\\nb"\n\nevent: te');
  expect(first).toEqual({ events: [["text", "a\n\nb"]], rest: "event: te" });
  expect(takeEvents(`${first.rest}xt\ndata: "c"\n\n`).events).toEqual([["text", "c"]]);
});

test("durations", () => {
  expect(seconds(12)).toBe("under 0.1 s");
  expect(seconds(2740)).toBe("2.7 s");
});

test("demo search ranks passages, respects the filter and quotes only what it found", () => {
  const make = (id: string, document_id: string) => ({ id, document_id }) as Passage;
  const library = {
    dimensions: 2,
    passages: [make("p0", "a"), make("p1", "b")],
    quotes: [
      [0, "- From a."],
      [1, "From b."],
    ],
  } as unknown as LibraryFile;
  const vectors = Int8Array.from([127, 0, 0, 127, 127, 0, 0, 127]);
  const query = Float32Array.from([1, 0]);
  const all = find(query, library, vectors, null);
  expect(all.sources.map((s) => s.passage.id)).toEqual(["p0", "p1"]);
  expect(all.statements[0]).toMatchObject({
    text: "From a.",
    citations: [{ source: 1, quote: "- From a." }],
    status: "supported",
  });
  const filtered = find(query, library, vectors, ["b"]);
  expect(filtered.statements.map((s) => [s.text, s.status])).toEqual([["From b.", "weak"]]);
});
