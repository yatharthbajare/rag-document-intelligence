import { expect, test } from "vitest";
import { takeEvents } from "./api";
import { around, pages } from "./format";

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
