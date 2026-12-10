# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Policy server with optional Real-Time Chunking (RTC), for flow-matching policies (pi0, pi05, smolvla).

Without ``--rtc=true`` it behaves exactly like ``lerobot.async_inference.policy_server``.

```shell
python -m lerobot.async_inference.policy_server_rtc \
     --host=127.0.0.1 --port=8090 --fps=30 \
     --rtc=true --rtc_mode=auto --rtc_execution_horizon=10
```

Run the unchanged robot client against it with ``--aggregate_fn_name=latest_only``: with RTC the new chunk
already continues the previous one, so blending the overlap would only average two equal actions or, where
the delay was underestimated, smear the new chunk.

How it works. The server remembers the last chunk it sent (in the policy's normalized action space) and
the observation timestep its index 0 belongs to. The client stamps each observation with the timestep of
the last action it executed, ``t``; the new chunk's index ``k`` is executed at timestep ``t + k``. So the
actions of the previous chunk from timestep ``t`` on are what the robot keeps executing while the new chunk
is computed and sent back: they are passed as ``prev_chunk_left_over``, and the first ``inference_delay``
of them are kept (``trained``: hard-inpainted, ``guided``: guidance during denoising).

``inference_delay`` (in controller steps) is estimated from the time between the client stamping the
observation and the chunk being ready on the server (upload, queueing, inference; the largest of the last
30), plus ``--inference_latency`` (the server's minimum response time) and ``--rtc_downlink_latency`` for the
small reply. This compares the client's wall clock with the server's, so keep both NTP-synced, or fix the
delay with ``--rtc_fixed_delay``.
Overestimating it is harmless: the client drops actions whose timestep it already executed, and the extra
prefix steps it does execute are copies of the previous chunk. Underestimating it only skips a few of the
new chunk's first actions.

With ``use_relative_actions`` the model-space chunk is relative to the state of the observation it was
predicted from. The leftover is therefore taken from the absolute (postprocessed) previous chunk and
re-expressed relative to the new observation's state before it is passed to the policy.
"""

import logging
import math
import threading
import time
from concurrent import futures
from dataclasses import asdict, dataclass, field
from pprint import pformat
from typing import Protocol, cast

import draccus
import grpc
import torch

from lerobot.policies.rtc import LatencyTracker, reanchor_relative_rtc_prefix
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep
from lerobot.transport import services_pb2_grpc

from .configs import PolicyServerConfig
from .helpers import Observation, TimedAction, TimedObservation, get_logger
from .policy_server import PolicyServer

RTC_MODES = ("auto", "trained", "guided")


class _RTCPredictActionChunk(Protocol):
    """Call shape of ``predict_action_chunk`` on an RTC-capable policy."""

    def __call__(
        self, batch: Observation, *, inference_delay: int, prev_chunk_left_over: torch.Tensor | None
    ) -> torch.Tensor: ...


@dataclass
class RTCPolicyServerConfig(PolicyServerConfig):
    rtc: bool = field(default=False, metadata={"help": "Enable Real-Time Chunking"})
    rtc_mode: str = field(
        default="auto",
        metadata={
            "help": "auto (trained if the checkpoint was trained with RTC, else guided), trained, guided"
        },
    )
    rtc_execution_horizon: int = field(
        default=10, metadata={"help": "Previous-chunk steps to stay consistent with"}
    )
    rtc_max_guidance_weight: float = field(default=10.0, metadata={"help": "Guidance weight (guided mode)"})
    rtc_downlink_latency: float = field(
        default=0.03,
        metadata={"help": "Seconds for the action chunk to reach the client (added to the delay)"},
    )
    rtc_fixed_delay: int = field(
        default=-1, metadata={"help": "Fixed inference delay in steps; -1 estimates it from measured latency"}
    )

    def __post_init__(self):
        super().__post_init__()
        if self.rtc_mode not in RTC_MODES:
            raise ValueError(f"rtc_mode must be one of {RTC_MODES}, got {self.rtc_mode!r}")
        if self.rtc_execution_horizon <= 0:
            raise ValueError(f"rtc_execution_horizon must be positive, got {self.rtc_execution_horizon}")


def leftover_from(prev_chunk: torch.Tensor | None, prev_t0: int, obs_timestep: int) -> torch.Tensor | None:
    """Actions of the previous chunk (T, A) from ``obs_timestep`` on, or None if there are none."""
    if prev_chunk is None:
        return None
    offset = obs_timestep - prev_t0
    if offset < 0 or offset >= prev_chunk.shape[0]:
        return None
    return prev_chunk[offset:]


def fit_length(actions: torch.Tensor, steps: int) -> torch.Tensor:
    """Truncate, or pad by holding the last action (zeros would decode to the dataset mean)."""
    if actions.shape[0] >= steps:
        return actions[:steps]
    return torch.cat([actions, actions[-1:].expand(steps - actions.shape[0], -1)], dim=0)


def estimate_delay(round_trip_s: float, dt: float) -> int:
    """Controller steps that pass while a chunk is computed and delivered. The +1 covers index 0 of the new
    chunk, which belongs to the observation's own timestep and was executed before the observation was sent."""
    return math.ceil(max(round_trip_s, 0.0) / dt) + 1


class RTCPolicyServer(PolicyServer):
    prefix = "policy_server_rtc"
    logger = get_logger(prefix)

    def __init__(self, config: RTCPolicyServerConfig) -> None:
        super().__init__(config)
        self.config: RTCPolicyServerConfig = config
        self._rtc_lock = threading.Lock()
        self._rtc_mode: str | None = None
        self._training_max_delay = 0
        self._latency = LatencyTracker(maxlen=30)
        self._current_obs: TimedObservation | None = None
        self._prev_chunk: torch.Tensor | None = None  # (T, A), normalized, on the policy device
        self._prev_chunk_abs: torch.Tensor | None = None  # (T, A), postprocessed, kept for relative actions
        self._prev_t0 = 0
        self._relative_step: RelativeActionsProcessorStep | None = None
        self._normalizer_step: NormalizerProcessorStep | None = None

    def _reset_rtc(self) -> None:
        with self._rtc_lock:
            self._prev_chunk = None
            self._prev_chunk_abs = None
            self._latency.reset()

    def _reset_server(self) -> None:
        super()._reset_server()
        self._reset_rtc()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        response = super().SendPolicyInstructions(request, context)
        if self.config.rtc and self.policy is not None:
            self._setup_rtc()
        return response

    def _setup_rtc(self) -> None:
        """Validate the loaded policy for RTC and attach an RTCConfig to it."""
        if self.policy is None:
            raise RuntimeError("No policy loaded")
        supports = getattr(self.policy, "supports_rtc", None)
        if not callable(supports) or not supports():
            raise ValueError(f"Policy {self.policy_type} does not support RTC; run without --rtc")

        self._training_max_delay = int(getattr(self.policy.config, "rtc_training_max_delay", 0))
        mode = self.config.rtc_mode
        if mode == "auto":
            mode = "trained" if self._training_max_delay > 0 else "guided"
        if mode == "trained":
            if self._training_max_delay <= 0:
                raise ValueError(
                    "rtc_mode=trained needs a checkpoint trained with policy.rtc_training_max_delay > 0"
                )
            chunk = self.actions_per_chunk or 0
            if (
                not self._training_max_delay
                <= self.config.rtc_execution_horizon
                <= chunk - self._training_max_delay
            ):
                raise ValueError(
                    f"rtc_execution_horizon ({self.config.rtc_execution_horizon}) must lie between "
                    f"rtc_training_max_delay ({self._training_max_delay}) and "
                    f"actions_per_chunk - rtc_training_max_delay ({chunk - self._training_max_delay})"
                )
        self._rtc_mode = mode

        self.policy.config.rtc_config = RTCConfig(
            enabled=True,
            mode=mode,
            execution_horizon=self.config.rtc_execution_horizon,
            max_guidance_weight=self.config.rtc_max_guidance_weight,
        )
        self.policy.init_rtc_processor()

        steps = self.preprocessor.steps if self.preprocessor is not None else []
        self._relative_step = next(
            (s for s in steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled), None
        )
        self._normalizer_step = next((s for s in steps if isinstance(s, NormalizerProcessorStep)), None)
        self._reset_rtc()
        self.logger.info(
            f"RTC enabled | mode: {mode} | execution horizon: {self.config.rtc_execution_horizon} | "
            f"checkpoint rtc_training_max_delay: {self._training_max_delay} | "
            f"relative actions: {self._relative_step is not None}"
        )

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        self._current_obs = observation_t
        chunk = super()._predict_action_chunk(observation_t)
        if self.config.rtc:
            # client stamp -> chunk ready on the server: upload + queueing + inference
            stamp_to_ready = time.time() - observation_t.get_timestamp()
            with self._rtc_lock:
                self._latency.add(stamp_to_ready)
                if self._relative_step is not None and self._prev_chunk is not None:
                    self._prev_chunk_abs = torch.stack([a.get_action() for a in chunk])
        return chunk

    def _get_action_chunk(self, observation: Observation) -> torch.Tensor:
        if not self.config.rtc or self._rtc_mode is None:
            return super()._get_action_chunk(observation)
        if self.policy is None or self.actions_per_chunk is None or self._current_obs is None:
            raise RuntimeError("No policy loaded or no observation being processed")

        obs_t = self._current_obs
        timestep = obs_t.get_timestep()
        with self._rtc_lock:
            if obs_t.must_go:  # the client's queue ran empty (start, after a pause): nothing to continue
                self._prev_chunk = None
                self._prev_chunk_abs = None
            leftover = leftover_from(self._prev_chunk, self._prev_t0, timestep)
            leftover_abs = leftover_from(self._prev_chunk_abs, self._prev_t0, timestep)
            latency = self._latency.max()

        if leftover is not None and self._relative_step is not None:
            # The leftover is relative to the previous observation's state: re-anchor it on this one's
            # (cached by the preprocessor that just ran on this observation).
            state = self._relative_step.get_cached_state()
            if leftover_abs is None or state is None:
                leftover = None
            else:
                leftover = reanchor_relative_rtc_prefix(
                    prev_actions_absolute=leftover_abs,
                    current_state=state,
                    relative_step=self._relative_step,
                    normalizer_step=self._normalizer_step,
                    policy_device=leftover.device,
                )

        delay = 0
        prev = None
        if leftover is not None:
            if self.config.rtc_fixed_delay >= 0:
                delay = self.config.rtc_fixed_delay
            else:
                round_trip = latency + self.config.inference_latency + self.config.rtc_downlink_latency
                delay = estimate_delay(round_trip, self.config.environment_dt) if latency else 0
                if not latency and self._rtc_mode == "trained":
                    delay = self._training_max_delay  # first transition: no measurement yet
            delay = min(delay, leftover.shape[0])
            if self._rtc_mode == "trained":
                delay = min(delay, self._training_max_delay)
            prev = fit_length(leftover, self.config.rtc_execution_horizon)

        predict = cast(_RTCPredictActionChunk, self.policy.predict_action_chunk)
        chunk = predict(observation, inference_delay=delay, prev_chunk_left_over=prev)
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, : self.actions_per_chunk, :]

        with self._rtc_lock:
            self._prev_chunk = chunk[0].detach()
            self._prev_t0 = timestep
        self.logger.info(
            f"RTC chunk for obs #{timestep} | leftover: {0 if leftover is None else leftover.shape[0]} | "
            f"delay: {delay} | latency(max): {1000 * latency:.0f}ms"
        )
        return chunk


@draccus.wrap()
def serve(cfg: RTCPolicyServerConfig):
    logging.info(pformat(asdict(cfg)))
    policy_server = RTCPolicyServer(cfg)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")
    policy_server.logger.info(f"RTC PolicyServer started on {cfg.host}:{cfg.port} (rtc={cfg.rtc})")
    server.start()
    server.wait_for_termination()
    policy_server.logger.info("Server terminated")


if __name__ == "__main__":
    serve()
