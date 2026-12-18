// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "bun:test";
import { inspectDecisions } from "./decisions";

test("repeated values resolve to the requested transition in the right project", () => {
  const rows = inspectDecisions(process.env.CMEM_SOURCE ?? "");
  expect(rows).toHaveLength(4);
  const expected = ["MAROON", "PEPPER", "COBALT", "YELLOW"];
  rows.forEach(({ hits, context }, depth) => {
    expect(hits).toHaveLength(3);
    expect(hits.every(hit => hit.narrative.startsWith("[atlas-1]"))).toBe(true);
    const fact = JSON.parse(context!);
    expect(fact.recorded).toBe(expected[depth]);
    expect(fact.revisionsBack).toBe(depth);
    const sources = fact.sources.map((id: number) => hits.find(hit => hit.id === id)!.narrative);
    expect(sources).toHaveLength(Math.max(1, depth));
    expect(sources.at(-1)).toContain(expected[depth]);
    expect(sources.join(" ")).not.toMatch(/fallback|rejected/i);
    if (depth === 1) expect(sources[0]).toContain("MAROON");
  });
});
