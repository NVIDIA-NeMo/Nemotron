// SPDX-License-Identifier: Apache-2.0
// Only synthetic records are written. Run the store in an isolated child process.
import { Database } from "bun:sqlite";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import records from "./records.json";

const notes = records.map(({ query, answer }) => `${query} is ${answer}.`);
const synonyms: Record<string, string> = {
  "incident channel": "outage room",
  "approval ticket": "authorization request",
  "rollback artifact": "revert package",
  "deployment region": "hosting zone",
};

async function session(mode: string, root: string) {
  const { SessionStore } = await import(join(root, "src/services/sqlite/SessionStore.ts"));
  const { SessionSearch } = await import(join(root, "src/services/sqlite/SessionSearch.ts"));
  const store = new SessionStore("history.db");
  const search = new SessionSearch(store.db);
  const baseline = new Database("baseline.db");
  try {
    if (mode === "write") {
      baseline.run("CREATE VIRTUAL TABLE notes USING fts5(body)");
      const sessionId = store.getOrCreateManualSession("demo");
      for (const text of notes) {
        baseline.run("INSERT INTO notes VALUES (?)", [text]);
        store.storeObservation(sessionId, "demo", {
          type: "discovery", title: text, subtitle: "Deployment record",
          narrative: text, facts: [], concepts: [], files_read: [], files_modified: [],
        }, 0, 0, undefined, undefined, { skipTitleDedup: true });
      }
      return;
    }
    const fts = baseline.query("SELECT body FROM notes WHERE notes MATCH ? ORDER BY rank, rowid DESC LIMIT 3");
    const rows = records.flatMap(({ query, answer }) => {
      const [service, ...field] = query.split(" ");
      const alternate = service + " " + synonyms[field.join(" ")];
      return [query, alternate].map((question) => {
        const sqlite = fts.all(question.split(" ").join(" OR ")).map((r) => (r as { body: string }).body);
        const memory = search.searchObservations(question, { limit: 3 })
          .map(({ id }: { id: number }) => store.getObservationById(id).narrative);
        return { question, answer, exact: question === query, sqlite, memory };
      });
    });
    await Bun.write("hits.json", JSON.stringify(rows));
  } finally {
    baseline.close();
    store.close();
  }
}

type Row = { question: string; answer: string; exact: boolean; sqlite: string[]; memory: string[] };

/** Keep write and read sessions in separate processes with one disposable store. */
export function runSessions<T>(source: string, script: string): T {
  if (!source) throw new Error("Set CMEM_SOURCE to the Claude-Mem checkout");
  const dir = mkdtempSync(join(tmpdir(), "nemotron-demo-"));
  try {
    for (const phase of ["write", "read"]) {
      const proc = Bun.spawnSync([process.execPath, script, phase, resolve(source)], {
        cwd: dir,
        env: { HOME: dir, CLAUDE_MEM_DATA_DIR: dir, PATH: process.env.PATH },
      });
      if (!proc.success) throw new Error(proc.stderr.toString());
    }
    return JSON.parse(readFileSync(join(dir, "hits.json"), "utf8"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

export function retrieve(source: string): Row[] {
  return runSessions<Row[]>(source, import.meta.path);
}

export async function ask(port: number, question: string, context: string[]) {
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Invalid server port");
  const content = "Read these deployment records. Return only the six-character code " +
    "for the requested service and field. If absent return UNKNOWN.\n" +
    context.join("\n") + "\nRequested: " + question;
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "nemotron", messages: [{ role: "user", content }], temperature: 0,
      seed: 17, max_tokens: 48, chat_template_kwargs: { enable_thinking: false },
    }),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`llama-server returned ${response.status}`);
  const result = await response.json();
  return result.choices[0].message.content.trim();
}

async function main() {
  const source = process.env.CMEM_SOURCE;
  if (!source) throw new Error("Set CMEM_SOURCE to the Claude-Mem checkout");
  const rows = retrieve(source);
  const port = process.env.NEMOTRON_PORT;
  for (const exact of [true, false]) {
    const cases = rows.filter(r => r.exact === exact);
    const summary: Record<string, number> = { questions: cases.length };
    for (const key of ["sqlite", "memory"] as const) {
      summary[key + "_hit1"] = cases.filter(r => r[key][0]?.includes(r.answer)).length;
      summary[key + "_hit3"] = cases.filter(r => r[key].some(s => s.includes(r.answer))).length;
    }
    if (port && exact) {
      for (const row of cases) {
        const outputs: Record<string, string> = {};
        const arms = { empty: [], recent: notes.slice(-3), sqlite: row.sqlite, memory: row.memory };
        for (const [arm, context] of Object.entries(arms)) {
          outputs[arm] = await ask(Number(port), row.question, context);
          summary[arm] = (summary[arm] ?? 0) + Number(outputs[arm] === row.answer);
        }
        console.log(JSON.stringify({ ...row, outputs }));
      }
    }
    console.log(JSON.stringify({ wording: exact ? "original" : "synonym", ...summary }));
  }
}

if (import.meta.main) {
  const [, , mode, root] = Bun.argv;
  if (mode === "write" || mode === "read") await session(mode, root);
  else await main();
}
