// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "bun:test";
import records from "./records.json";
import { retrieve } from "./recall";

test("every synthetic question has a unique answer", () => {
  expect(new Set(records.map(r => r.answer)).size).toBe(48);
  expect(new Set(records.map(r => r.query)).size).toBe(48);
  for (const { answer } of records) expect(answer).toMatch(/^[A-F0-9]{6}$/);
});

test("both stores can reopen and retrieve the original records", () => {
  const source = process.env.CMEM_SOURCE;
  if (!source) throw new Error("Set CMEM_SOURCE to the Claude-Mem checkout");
  const rows = retrieve(source);
  expect(rows.length).toBe(96);
  for (const row of rows) {
    for (const hits of [row.memory, row.sqlite]) {
      expect(hits.length).toBeLessThanOrEqual(3);
      if (row.exact) expect(hits[0]).toContain(row.answer);
    }
    if (!row.exact) expect(records.some(r => r.query === row.question)).toBe(false);
  }
});

test("the inference harness keeps answers out of the empty prompt", async () => {
  let calls = 0;
  let emptyLeaks = 0;
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const { messages } = await request.json();
      if (calls++ % 4 === 0 && records.some(r => messages[0].content.includes(r.answer))) {
        emptyLeaks++;
      }
      return Response.json({ choices: [{ message: { content: "UNKNOWN" } }] });
    },
  });
  try {
    const child = Bun.spawn([process.execPath, import.meta.dir + "/recall.ts"], {
      env: { ...process.env, NEMOTRON_PORT: String(server.port) },
      stdout: "pipe",
    });
    const output = await new Response(child.stdout).text();
    expect(await child.exited).toBe(0);
    expect(calls).toBe(192);
    expect(emptyLeaks).toBe(0);
    expect(JSON.parse(output.trim().split("\n").at(-2)!)).toMatchObject({
      questions: 48, empty: 0, recent: 0, sqlite: 0, memory: 0,
    });
  } finally {
    server.stop(true);
  }
});
