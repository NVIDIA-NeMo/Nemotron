"""decision-stop: NeMo Helix request middleware (register it as request middleware only).

Both modes call Nemotron 3.5 Super and return an ImmediateResponse. In decision mode, NVIDIA Nemotron 3.5 Decision
checks whether to ask Nemotron 3.5 Super to answer early. With mode="baseline", Nemotron 3.5 Super finishes on its own.
If Nemotron 3.5 Super is reachable only through a proxy, set DECISION_STOP_SUPER_PROXY for the platform (it applies to
Nemotron 3.5 Super's requests only)."""

import asyncio
import os
import time
import uuid
from typing import Any, Literal

import httpx
from nemo_helix_plugin.inference_middleware import ImmediateResponse, NemoInferenceMiddleware
from pydantic import BaseModel

from . import stop_rule


class Server(BaseModel):
    url: str  # OpenAI-compatible base URL, ending in /v1
    model: str
    api_key: str | None = None
    max_tokens: int | None = None  # the server's cap on one request's output, if it has one (Nemotron 3.5 Super only)


class DecisionStopConfig(BaseModel):
    mode: Literal["decision", "baseline"] = "decision"
    super: Server
    decision: Server | None = None  # needed for mode "decision"
    max_in_flight: int = 10  # requests to Nemotron 3.5 Super at once


class DecisionStopMiddleware(NemoInferenceMiddleware):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = None
        self.client = httpx.Client(timeout=stop_rule.STREAM_TIMEOUT)
        self.super_client = httpx.Client(
            timeout=stop_rule.STREAM_TIMEOUT, proxy=os.environ.get("DECISION_STOP_SUPER_PROXY")
        )
        self.gates: dict[str, asyncio.Semaphore] = {}

    async def on_startup(self) -> None:
        from transformers import AutoTokenizer

        name = os.environ.get("DECISION_STOP_TOKENIZER", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16")
        self.tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, name, trust_remote_code=True)

    async def validate_middleware_config(self, config_type: str, config: Any) -> DecisionStopConfig:
        return DecisionStopConfig.model_validate(config)

    def answer(self, cfg: DecisionStopConfig, messages: list, sampling: dict, chat_kwargs: dict) -> dict:
        """Run the stop rule for one request (in a worker thread)."""
        decision = None
        if cfg.mode == "decision":
            decision = stop_rule.Decision(cfg.decision.model_dump(), self.client)
        try:
            return stop_rule.think_and_answer(
                cfg.super.model_dump(),
                self.super_client,
                self.tokenizer,
                messages,
                decision,
                None,
                sampling,
                chat_kwargs,
            )
        finally:
            if decision:
                decision.pool.shutdown(wait=False, cancel_futures=True)

    async def process_request(self, ctx, request, middleware_config: DecisionStopConfig):
        cfg, body = middleware_config, request.body
        sampling = {"temperature": body.get("temperature", 1.0), "top_p": body.get("top_p", 0.95)}
        chat_kwargs = body.get("chat_template_kwargs") or {"enable_thinking": True}
        gate = self.gates.setdefault(cfg.super.url, asyncio.Semaphore(cfg.max_in_flight))
        async with gate:
            result = await asyncio.to_thread(self.answer, cfg, body["messages"], sampling, chat_kwargs)
        message = {"role": "assistant", "content": result["answer"], "reasoning_content": result["kept_thinking"]}
        return ImmediateResponse(
            data={
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", cfg.super.model),
                "choices": [{"index": 0, "message": message, "finish_reason": result["finish"]}],
                "usage": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["tokens"],  # Nemotron 3.5 Super's thinking received plus its answer
                    "total_tokens": result["prompt_tokens"] + result["tokens"],
                },
            }
        )
