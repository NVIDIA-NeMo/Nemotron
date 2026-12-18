"""Nemotron 3.5 Decision checks Nemotron 3.5 Super's thinking at fixed checkpoints. After two "settled" checks in a
row, we ask Nemotron 3.5 Super to answer using its thinking up to the second check."""

import json
from concurrent.futures import ThreadPoolExecutor

import httpx

CHECKPOINTS = list(range(8192, 32768 + 1, 2048)) + list(range(36864, 61440 + 1, 4096))  # thinking tokens
CEILING = 65536  # thinking tokens; Nemotron 3.5 Super answers here without asking Nemotron 3.5 Decision
THRESHOLD, IN_A_ROW = 0.622459352016449, 2
TAIL_CHARS = 750  # how much of the latest thinking Nemotron 3.5 Decision reads
CLOSE = "\n</think>\n"  # the text that ends Nemotron 3.5 Super's thinking
ANSWER_TOKENS = 16384  # room for the answer after a stop
CONTEXT = 262144  # prompt, thinking and answer
SAMPLING = {"temperature": 1.0, "top_p": 0.95}
CHAT_KWARGS = {"enable_thinking": True}
SETTLED = {
    "settled": {
        "type": "noul",
        "instructions": "Has the reasoning already reached its final answer, so more thinking will not change it?",
    }
}
STREAM_TIMEOUT = httpx.Timeout(3600.0, connect=30.0)


def headers(server):
    return {"Authorization": f"Bearer {server['api_key']}"} if server.get("api_key") else {}


class Decision:
    """Asks Nemotron 3.5 Decision whether Nemotron 3.5 Super's answer has settled, in a pool of background threads."""

    def __init__(self, server, client, workers=32):
        self.server, self.client, self.pool = server, client, ThreadPoolExecutor(workers)

    def settled(self, question, thinking, tokens_so_far):
        state = {
            "question": question,
            "tokens_so_far": tokens_so_far,
            "model": "Super",
            "thinking_tail": thinking[-TAIL_CHARS:],
        }
        body = {"model": self.server["model"], "state": state, "questions": SETTLED}
        url, kw = self.server["url"] + "/systemone", {"headers": headers(self.server), "json": body, "timeout": 300}
        try:
            r = self.client.post(url, **kw)
        except httpx.TransportError:  # a dropped connection: ask once more, never guess an answer
            r = self.client.post(url, **kw)
        r.raise_for_status()
        return float(r.json()["answers"]["settled"]["noul"])


def think_and_answer(
    server, client, tokenizer, messages, decision=None, question=None, sampling=None, chat_kwargs=None
):
    """Nemotron 3.5 Super's answer to one chat request, how its thinking ended, and the tokens it generated.
    With decision=None, Nemotron 3.5 Super thinks until it finishes (the baseline arm)."""
    sampling = SAMPLING if sampling is None else sampling
    chat_kwargs = CHAT_KWARGS if chat_kwargs is None else chat_kwargs
    question = messages[-1]["content"] if question is None else question
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    per_request = server.get("max_tokens") or CONTEXT  # the server's cap on one request's output, if it has one
    body = {
        "model": server["model"],
        "messages": messages,
        "stream": True,
        "max_tokens": min(CONTEXT - count(prompt), per_request),
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": chat_kwargs,
        **sampling,
    }
    thinking, answer, checks, pending = [], [], [], []
    todo = list(CHECKPOINTS) if decision else []
    stop, ceiling, streak, answering, finish, seen, usage = None, None, 0, False, None, 0, None
    look_at = todo[0] if todo else None

    def recount():
        """Count the thinking exactly, ask Nemotron 3.5 Decision about every checkpoint it has passed, and note the
        ceiling."""
        nonlocal ceiling
        text = "".join(thinking)
        ends = [
            end for _, end in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        ]

        def keep(c):  # the thinking up to exactly c tokens
            return text[: max(ends[c - 8 : c])]

        while todo and len(ends) > todo[0]:
            c = todo.pop(0)
            pending.append((c, keep(c), decision.pool.submit(decision.settled, question, keep(c), c)))
        if not todo and len(ends) > CEILING:
            ceiling = ("ceiling", CEILING, keep(CEILING))
        return len(ends)

    def collect(wait):
        """Apply Nemotron 3.5 Decision's answers strictly in checkpoint order; stop after IN_A_ROW yeses."""
        nonlocal stop, streak
        while pending and stop is None and (wait or pending[0][2].done()):
            c, kept, future = pending.pop(0)
            checks.append({"tokens": c, "p": future.result()})
            streak = streak + 1 if checks[-1]["p"] >= THRESHOLD else 0
            if streak >= IN_A_ROW:
                stop = ("decision", c, kept)

    url = server["url"] + "/chat/completions"
    with client.stream("POST", url, json=body, headers=headers(server), timeout=STREAM_TIMEOUT) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(f"server error: {event['error']}")
            was_thinking = not answering
            for choice in event.get("choices", []):
                text = choice["delta"].get("reasoning_content") or choice["delta"].get("reasoning") or ""
                thinking.append(text)
                if text and decision:
                    seen += count(text)  # a running count; recount() makes it exact
                if choice["delta"].get("content"):
                    answer.append(choice["delta"]["content"])
                    answering = True
                finish = choice.get("finish_reason") or finish
            usage = event.get("usage") or usage
            if decision and was_thinking and (answering or seen > look_at):
                seen = recount()
                look_at = max(seen + 16, todo[0] if todo else CEILING)
            if ceiling:
                break
            collect(wait=answering)  # once Nemotron 3.5 Super answers, every check already asked decides first
            if stop:
                break
    # leaving the `with` block closed the stream, which ends the request
    if not (stop or ceiling):
        if finish is None:
            raise RuntimeError("the stream ended without a finish reason")
        if decision and not answering:
            recount()
    collect(wait=True)
    for _, _, future in pending:
        future.cancel()
    stop = stop or ceiling
    full_thinking = "".join(thinking)
    result = {
        "checks": checks,
        "thinking_tokens": count(full_thinking),
        "usage": usage,
        "prompt_tokens": count(prompt),
    }
    if stop is None:  # Nemotron 3.5 Super finished on its own: keep its answer
        result.update(how="natural", finish=finish, answer="".join(answer), kept_thinking=full_thinking)
    else:  # close the thinking where it was cut and let Nemotron 3.5 Super write only the answer
        how, c, kept = stop
        result["kept_thinking"] = kept
        room = min(CONTEXT - count(prompt + kept + CLOSE) - 16, ANSWER_TOKENS, per_request)
        if room <= 0:  # no room left for an answer: graded as an empty answer
            result.update(how=how, stopped_at=c, finish="length", answer="")
        else:
            body = {"model": server["model"], "prompt": prompt + kept + CLOSE, "max_tokens": room, **sampling}
            out = client.post(server["url"] + "/completions", headers=headers(server), json=body, timeout=3600)
            out.raise_for_status()
            choice = out.json()["choices"][0]
            if choice.get("finish_reason") is None:
                raise RuntimeError("the forced answer ended without a finish reason")
            result.update(how=how, stopped_at=c, finish=choice["finish_reason"], answer=choice["text"])
    result["tokens"] = result["thinking_tokens"] + count(result["answer"])
    return result
