# Cross-session decision recall with Nemotron 3 Nano 4B

A service changes gateways, returns to an earlier value and deploys again.
Which gateway did it use **two changes ago**? This example lets you inspect
what a memory store retrieved, which change it selected, and what Nemotron
answered. You can run the retrieval step without a GPU or model.

One process writes synthetic events to temporary SQLite storage through
[Claude-Mem](https://github.com/thedotmack/claude-mem). It exits before
a second process reads them. The application retrieves records and supplies
them to a fresh chat for each question. No personal memory, agent installation,
hosted endpoint or changes to Nemotron's dependencies are required.

## Run the offline checks

Use a POSIX shell, Git, Node.js with npm, and [Bun](https://bun.sh/) with
SQLite FTS5. Tested on macOS arm64 with Bun 1.4.4. Run from this directory.
The example imports source modules from a pinned community fork. Review
that checkout before running it. Set CMEM_SOURCE only to trusted code.

```sh
export CMEM_SOURCE="$(mktemp -d)/claude-mem"
git clone --single-branch --branch examples/nemotron-decision-replay \
  https://github.com/ajsai47/claude-mem.git "$CMEM_SOURCE"
git -C "$CMEM_SOURCE" checkout --detach 52b1c96886c26862ff14369e8b83d21a03ec6053
npm --prefix "$CMEM_SOURCE" install --ignore-scripts --no-audit --no-fund --no-package-lock
bun test
bun decisions.ts
bun recall.ts
```

In `decisions.ts`, seven events include a similarly named project,
a fallback setting and a rejected proposal. The accepted gateway path
for atlas-1 is PEPPER → YELLOW → COBALT → PEPPER → MAROON. Each output
line includes three ranked hits, a derived field with source IDs and the
expected code. For two changes back, inspect the source trail from the
latest deployment through the change that replaced COBALT. The small
example ranks all seven records from a single recency-ordered list.
If field selection fails, the reader receives the original records.

In `recall.ts`, 48 independent facts provide a simpler control. Compare
Claude-Mem SessionSearch with SQLite FTS5 using OR terms and BM25.
The second lookup replaces field names with synonyms. Both stores
ranked 48/48 exact targets first in a local run. Changing the wording
reduced both to 12/48 first hits and 36/48 top-three hits.

## Ask Nemotron

Install [llama.cpp](https://github.com/ggml-org/llama.cpp) with
`llama-server` available. Allow about 2.84 GB of disk space for the
quantized weights and enough memory for a 2,048-token context.
Review the [model card and license](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF).
In a second terminal, start a loopback server. The example was tested
with llama.cpp build 12359.

```sh
curl -fL 'https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/resolve/ba223d14e45525f7fae81db77ea8cabeb2fc6c25/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf' -o nano.gguf
echo 'be5d9a656a51922f24f1f09a759cebb694e1f5d9728bf0ef9f8c972c5a0b5ef2  nano.gguf' | shasum -a 256 -c -
llama-server -m nano.gguf --host 127.0.0.1 --port 18096 --alias nemotron -c 2048 -np 1 -t 3 --jinja --no-webui --no-warmup
```

Back in the original terminal, run the four decision questions first.
The optional second command sends 192 prompts using empty context, the last
three records, SQLite and Claude-Mem. Stop the server with Ctrl-C afterwards.

```sh
NEMOTRON_PORT=18096 bun decisions.ts
NEMOTRON_PORT=18096 bun recall.ts > /tmp/nemotron-recall.jsonl
tail -2 /tmp/nemotron-recall.jsonl
```

## Read the results

Both decision variants use the same instruction and questions. One supplies
the three raw observations in chronological order. The other supplies
the requested field and its source IDs. Claude-Mem performs part of the
reasoning in this variant. Scores measure the combined system.

| Question | Expected | Raw records | Cited field |
|---|---|---|---|
| Current | MAROON | MAROON | MAROON |
| Previous | PEPPER | YELLOW | PEPPER |
| Two changes ago | COBALT | PEPPER | COBALT |
| Three changes ago | YELLOW | PEPPER | UNKNOWN |

These are illustrative results from one run at temperature zero, seed 17,
thinking disabled and up to 48 output tokens. The last record contained
YELLOW even though the reader returned UNKNOWN. This distinguishes a
reader error from a retrieval miss. Results can vary by backend.

A separate [synthetic comparison and offline audit](https://github.com/ajsai47/claude-mem/tree/52b1c96886c26862ff14369e8b83d21a03ec6053/scripts/eval/session-learning/retrieval/review)
uses 1,200 development questions and 300 held-out questions with a different
prompt and hybrid retrieval. To rescore its saved outputs without inference,
use Python 3.12 and run

```sh
python3 "$CMEM_SOURCE/scripts/eval/session-learning/retrieval/review/audit.py"
```

A value may repeat, so inspect the cited transition even when the answer
matches. Project labels in a shared store help ranking. Applications must
enforce user and project permissions separately.
