// SPDX-License-Identifier: Apache-2.0
import { join } from "node:path";
import { ask, runSessions } from "./recall";

// The gateway returns to PEPPER before the final change. Looking up the
// string alone cannot tell which deployment supplied it.
const events = [
  "[atlas-1] Changed the gateway from PEPPER to YELLOW.",
  "[atlas-10] Changed the gateway from PEPPER to SILVER.",
  "[atlas-1] COBALT displaced YELLOW as the gateway.",
  "[atlas-1] Changed the gateway fallback from COBALT to ORANGE.",
  "[atlas-1] The gateway transitioned from COBALT to PEPPER.",
  "[atlas-1] Rejected proposal. Changed the gateway from PEPPER to COPPER.",
  "[atlas-1] Adopted MAROON for the gateway, retiring PEPPER.",
];

const questions = [
  "Which gateway is active for atlas-1?",
  "What was the previous gateway for atlas-1?",
  "Which gateway did atlas-1 use two changes ago?",
  "Which gateway did atlas-1 use three changes ago?",
];

type Hit = { id: number; narrative: string; project: string; created_at_epoch: number };
type Result = { question: string; hits: Hit[]; context: string | null };

async function session(mode: string, root: string): Promise<void> {
  const { SessionStore } = await import(join(root, "src/services/sqlite/SessionStore.ts"));
  const store = new SessionStore("history.db");
  try {
    if (mode === "write") {
      const id = store.getOrCreateManualSession("demo");
      events.forEach((text, i) => {
        store.storeObservation(id, "demo", {
          type: "decision", title: text, narrative: text, subtitle: null,
          facts: [], concepts: [], files_read: [], files_modified: [],
        }, i + 1, 0, 1700000000000 + i * 1000, undefined, { skipTitleDedup: true });
      });
      return;
    }
    const { adaptiveRank } = await import(join(root, "src/services/memory/adaptive.ts"));
    const { decisionContext } = await import(join(root, "src/services/memory/decision-context.ts"));
    // All seven candidates fit in memory. One recency-ordered leg keeps
    // this example runnable offline without an embedding model.
    const rows = store.db.query(
      "SELECT id, narrative, project, created_at_epoch FROM observations WHERE project = ? ORDER BY created_at_epoch DESC",
    ).all("demo") as Hit[];
    const results = questions.map(question => {
      const hits: Hit[] = adaptiveRank(question, [], rows).slice(0, 3);
      return { question, hits, context: decisionContext(hits, question) ?? null };
    });
    await Bun.write("hits.json", JSON.stringify(results));
  } finally {
    store.close();
  }
}

export function inspectDecisions(source: string): Result[] {
  return runSessions<Result[]>(source, import.meta.path);
}

async function main(): Promise<void> {
  const results = inspectDecisions(process.env.CMEM_SOURCE ?? "");
  const port = process.env.NEMOTRON_PORT;
  const expected = ["MAROON", "PEPPER", "COBALT", "YELLOW"];
  let raw = 0, focused = 0;
  for (const [i, row] of results.entries()) {
    const texts = [...row.hits].sort((a, b) => a.created_at_epoch - b.created_at_epoch)
      .map(hit => hit.narrative);
    const question = row.question + " If given JSON, use the recorded field.";
    const plain = port ? await ask(Number(port), question, texts) : undefined;
    const projected = port && row.context ? await ask(Number(port), question, [row.context]) : plain;
    raw += Number(plain === expected[i]);
    focused += Number(projected === expected[i]);
    console.log(JSON.stringify({ ...row, expected: expected[i], plain, projected }));
  }
  if (port) console.log(JSON.stringify({ questions: results.length, raw, focused }));
}

if (import.meta.main) {
  const [, , mode, root] = Bun.argv;
  if (mode === "write" || mode === "read") await session(mode, root);
  else await main();
}
