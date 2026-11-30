"""Support Desk Lab agent for the NeMo Gym revision pinned by NeMo RL.

Independent implementation using the public NeMo Gym agent/model interfaces.
Install as responses_api_agents/tutorial_support/app.py in the Gym checkout.
The legacy_agent environment server owns dispatch; this agent owns one complete
browser episode. Every policy request goes through Gym's model server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from uuid import uuid4

import anyio
from fastapi import HTTPException, Request, Response
from pydantic import ConfigDict, Field, PrivateAttr

from nemo_gym.agents import BaseResponsesAPIAgentConfig, Body, SimpleResponsesAPIAgent
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    accumulate_response_usage,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from support_workflow.browser import BrowserEpisode, REWARD_MODES, training_reward_breakdown
from support_workflow.tasks import DATASET_VERSION

LOG = logging.getLogger(__name__)


class SupportAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    max_steps: int = Field(default=24, ge=1)
    max_episode_seconds: float = Field(default=180, gt=0)
    max_concurrent_episodes: int = Field(default=4, ge=1)
    max_output_tokens: int | None = Field(default=256, ge=32)
    artifact_dir: str = "/workspace/tutorial/runs/rollouts"
    partial_credit_on_train: bool = False
    reward_mode: str = "shaped_v5"


class SupportRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    task: dict


class SupportRunResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task: dict
    task_id: str
    reason: str
    actions: int
    invalid_actions: int
    noop_actions: int = 0
    elapsed_seconds: float
    environment_error: bool = False
    inference_error: bool = False
    artifact_dir: str
    trace: list[dict] = Field(default_factory=list)
    records: list[dict] = Field(default_factory=list)


class SupportWorkflowAgent(SimpleResponsesAPIAgent):
    config: SupportAgentConfig
    _slots: asyncio.Semaphore = PrivateAttr()

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        if self.config.reward_mode not in REWARD_MODES:
            raise ValueError(f"Unsupported reward_mode {self.config.reward_mode!r}; expected one of {REWARD_MODES}")
        self._slots = asyncio.Semaphore(self.config.max_concurrent_episodes)

    async def _call_model(self, params, cookies, url_path):
        reply = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=url_path,
            json=params,
            cookies=cookies,
            _max_num_tries=1,
        )
        await raise_for_status(reply)
        result = NeMoGymResponse.model_validate(await get_response_json(reply))
        merged_cookies = dict(cookies)
        merged_cookies.update({key: getattr(value, "value", value) for key, value in reply.cookies.items()})
        return result, merged_cookies

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        """Model proxy; complete benchmark attempts use the /run route below."""
        result, cookies = await self._call_model(
            body, request.cookies, self.url_path_for_request("/v1/responses", request)
        )
        for key, value in cookies.items():
            response.set_cookie(key, value)
        return result

    @staticmethod
    async def _observation(episode: BrowserEpisode, public_feedback: dict | None = None):
        # Screenshot pixels are the sole source of application information.
        # Do not attach task.verifier, DOM text, selectors, or the private store.
        screenshot = await episode.screenshot()
        content = []
        if public_feedback:
            content.append({"type": "input_text", "text": json.dumps(public_feedback)})
        content.append({"type": "input_image", "image_url": "data:image/png;base64," + screenshot, "detail": "auto"})
        return NeMoGymEasyInputMessage(role="user", content=content)

    async def run(self, request: Request, body: SupportRunRequest) -> SupportRunResponse:
        async with self._slots:
            return await self._run_episode(request, body)

    async def _run_episode(self, request: Request, body: SupportRunRequest) -> SupportRunResponse:
        started = time.perf_counter()
        task_id = str(body.task["task_id"])
        # Each rollout owns a unique directory, even when GRPO repeats a task.
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)[:100]
        artifact_dir = Path(self.config.artifact_dir) / f"{safe_id}-{uuid4().hex}"
        artifact_dir.mkdir(parents=True, exist_ok=False)
        episode = None
        last_response = None
        outputs = []
        usage = None
        cookies = dict(request.cookies)
        stage = "create"
        failure = None
        score = {"reward": 0.0, "reason": "no_request", "records": []}
        params = body.responses_create_params.model_copy(deep=True)
        if self.config.max_output_tokens is not None:
            params = params.model_copy(update={"max_output_tokens": self.config.max_output_tokens})
        base_input = (
            [NeMoGymEasyInputMessage(role="user", content=params.input)]
            if isinstance(params.input, str)
            else list(params.input)
        )
        model_path = self.url_path_for_run("/v1/responses", body)

        try:
            async with asyncio.timeout(self.config.max_episode_seconds):
                episode = await BrowserEpisode.create(
                    body.task,
                    artifact_dir=artifact_dir,
                    max_actions=self.config.max_steps,
                    timeout_seconds=self.config.max_episode_seconds,
                )
                # Put the initial screenshot in the returned trajectory too.
                # NeMo RL's multimodal path recognizes images before turn one.
                outputs.append(await self._observation(episode))
                for _ in range(self.config.max_steps):
                    stage = "model"
                    current = params.model_copy(update={"input": base_input + outputs})
                    last_response, cookies = await self._call_model(current, cookies, model_path)
                    # Keep the original typed output items. Rebuilding them from
                    # text would discard token IDs, logprobs and capture receipts.
                    outputs.extend(last_response.output)
                    usage = accumulate_response_usage(usage, last_response.usage)
                    calls = [item for item in last_response.output if item.type == "function_call"]
                    if not calls:
                        episode.done = True
                        episode.termination_reason = "agent_stopped"
                        break
                    stage = "action"
                    for call in calls:
                        try:
                            action = json.loads(call.arguments)
                        except (json.JSONDecodeError, TypeError):
                            action = {"action": "invalid_json"}
                        if call.name != "computer" or len(calls) != 1:
                            action = {"action": "invalid_tool_call"}
                        feedback = await episode.step(action, normalized=True)
                        if feedback.get("termination_reason") == "environment_error":
                            raise RuntimeError(feedback.get("error") or "Browser action failed")
                        outputs.append(
                            NeMoGymFunctionCallOutput(
                                type="function_call_output",
                                call_id=call.call_id,
                                output=json.dumps(feedback),
                            )
                        )
                    if episode.done:
                        break
                    outputs.append(await self._observation(episode))
                if not episode.done:
                    episode.done = True
                    episode.termination_reason = "action_limit"
                # Preserve the terminal frame as evidence, without adding an
                # unused observation after the final model turn.
                await episode.screenshot()
                stage = "verify"
                score = await episode.verify()
                if score.get("termination_reason") == "environment_error":
                    raise RuntimeError("Browser verifier could not read application state")
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            # The episode deadline is a task limit. If an earlier model turn
            # exists, score its actual terminal state and report timeout as a
            # policy outcome. An unavailable browser/verifier is still masked.
            score = {"reward": 0.0, "reason": "timeout", "records": []}
            if episode is not None and last_response is not None:
                episode.done = True
                episode.termination_reason = "timeout"
                try:
                    async with asyncio.timeout(10):
                        score = await episode.verify()
                    if score.get("termination_reason") == "environment_error":
                        raise RuntimeError("Verifier failed after episode timeout")
                except Exception as error:
                    failure = {"stage": "verify", "type": type(error).__name__, "message": str(error)[:500]}
                    score = {"reward": 0.0, "reason": "environment_error", "records": []}
            else:
                failure = {"stage": stage, "type": "TimeoutError", "message": "Episode expired before a policy response"}
        except Exception as error:
            # Infrastructure errors are masked from learning, not silently
            # treated as failed policy behavior. The sidecar survives even if
            # no model response exists and Gym must record a failed attempt.
            LOG.exception("Support workflow failed during %s", stage)
            failure = {"stage": stage, "type": type(error).__name__, "message": str(error)[:500]}
            score = {"reward": 0.0, "reason": "inference_error" if stage == "model" else "environment_error", "records": []}
        finally:
            if episode is not None:
                try:
                    with anyio.fail_after(20, shield=True):
                        await episode.close()
                except Exception as error:
                    LOG.exception("Browser cleanup failed")
                    failure = failure or {"stage": "cleanup", "type": type(error).__name__, "message": str(error)[:500]}

        exact = int(score["reward"]) if failure is None else 0
        # Ensure outcome includes episode telemetry even for test doubles that omit keys.
        score_with_telemetry = {
            **score,
            "action_count": score.get("action_count", episode.actions if episode is not None else 0),
            "invalid_actions": score.get("invalid_actions", episode.invalid_actions if episode is not None else 0),
            "noop_actions": score.get("noop_actions", getattr(episode, "noop_actions", 0) if episode is not None else 0),
            "max_actions": score.get("max_actions", self.config.max_steps),
            "termination_reason": score.get(
                "termination_reason", episode.termination_reason if episode is not None else None
            ),
        }
        partial = (
            self.config.partial_credit_on_train
            and body.task.get("split") == "train"
            and body.task.get("dataset_version") == DATASET_VERSION
        )
        if partial and failure is None:
            breakdown = training_reward_breakdown(body.task, score_with_telemetry, mode=self.config.reward_mode)
            reward = float(breakdown["reward"])
        else:
            breakdown = None
            reward = float(exact)
        metrics = {
            "task_id": task_id,
            "group_id": str(body.task["group_id"]),
            "reward": reward,
            "exact_success": exact,
            "reward_mode": self.config.reward_mode if partial else "exact",
            "reward_breakdown": breakdown,
            "reason": score["reason"],
            "termination_reason": episode.termination_reason if episode is not None else None,
            "actions": episode.actions if episode is not None else 0,
            "invalid_actions": episode.invalid_actions if episode is not None else 0,
            "noop_actions": getattr(episode, "noop_actions", 0) if episode is not None else 0,
            "max_noop_streak": getattr(episode, "max_noop_streak", 0) if episode is not None else 0,
            "visited_tabs": list(getattr(episode, "visited_tabs", [])) if episode is not None else [],
            "elapsed_seconds": time.perf_counter() - started,
            "environment_error": bool(failure and failure["stage"] != "model"),
            "inference_error": bool(failure and failure["stage"] == "model"),
            "artifact_dir": str(artifact_dir),
            "trace": episode.trace if episode is not None else [],
            "records": score.get("records", []),
            "mask_sample": failure is not None,
        }
        (artifact_dir / "result.json").write_text(json.dumps({**metrics, "failure": failure}, indent=2))
        if last_response is None:
            raise HTTPException(503, f"No policy response; see {artifact_dir / 'result.json'}")
        final_response = last_response.model_copy(update={"output": outputs, "usage": usage})
        result = body.model_dump()
        result.update(metrics)
        result["workflow_metrics"] = {
            key: value for key, value in metrics.items() if key != "records"
        }
        result["response"] = final_response
        if failure:
            result["failure_kind"] = "support_workflow:" + score["reason"]
            result["failure_reason"] = json.dumps(failure)
        return SupportRunResponse.model_validate(result)


if __name__ == "__main__":
    SupportWorkflowAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SupportWorkflowAgent.run_webserver()
