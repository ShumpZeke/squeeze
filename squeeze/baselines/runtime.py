from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


def throughput_from_trials(*, new_tokens: int, elapsed_seconds: list[float]) -> float:
    if new_tokens <= 0 or not elapsed_seconds or any(value <= 0 for value in elapsed_seconds):
        raise ValueError("Decode throughput trials require positive tokens and elapsed times")
    return float((new_tokens * len(elapsed_seconds)) / sum(elapsed_seconds))


class CachedOnnxModel:
    """Small Transformers-shaped adapter over one cached-decoder ONNX graph."""

    def __init__(
        self,
        session: Any,
        *,
        layer_count: int,
        attention_heads: int,
        head_dim: int,
    ) -> None:
        self.session = session
        self.layer_count = layer_count
        self.attention_heads = attention_heads
        self.head_dim = head_dim

    def _empty_past(self, batch_size: int) -> list[np.ndarray]:
        shape = (batch_size, self.attention_heads, 0, self.head_dim)
        return [np.empty(shape, dtype=np.float32) for _ in range(self.layer_count * 2)]

    def _feed(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        past: list[np.ndarray],
    ) -> dict[str, np.ndarray]:
        if len(past) != self.layer_count * 2:
            raise ValueError("Cached ONNX runtime received the wrong number of past tensors")
        feed = {
            "input_ids": np.ascontiguousarray(input_ids, dtype=np.int64),
            "attention_mask": np.ascontiguousarray(attention_mask, dtype=np.int64),
        }
        for index in range(self.layer_count):
            feed[f"past.{index}.key"] = past[2 * index]
            feed[f"past.{index}.value"] = past[2 * index + 1]
        return feed

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **_: object,
    ) -> SimpleNamespace:
        if use_cache:
            raise ValueError("Quality evaluation must call the ONNX adapter with use_cache=False")
        ids = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        mask = (
            np.ones_like(ids, dtype=np.int64)
            if attention_mask is None
            else attention_mask.detach().cpu().numpy().astype(np.int64, copy=False)
        )
        outputs = self.session.run(
            ["logits"],
            self._feed(ids, mask, self._empty_past(ids.shape[0])),
        )
        return SimpleNamespace(logits=torch.from_numpy(outputs[0]))

    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int,
        do_sample: bool,
        use_cache: bool,
        **_: object,
    ) -> torch.Tensor:
        if do_sample or not use_cache:
            raise ValueError("Cached ONNX generation requires greedy decoding with use_cache=True")
        if max_new_tokens <= 0:
            raise ValueError("Cached ONNX generation requires a positive token count")
        ids = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        if ids.ndim != 2:
            raise ValueError("Cached ONNX generation input must have shape [batch, tokens]")
        mask = (
            np.ones_like(ids, dtype=np.int64)
            if attention_mask is None
            else attention_mask.detach().cpu().numpy().astype(np.int64, copy=False)
        )
        generated = ids.copy()
        current = ids
        past = self._empty_past(ids.shape[0])
        for step in range(max_new_tokens):
            outputs = self.session.run(None, self._feed(current, mask, past))
            next_token = np.argmax(outputs[0][:, -1, :], axis=-1).astype(np.int64)[:, None]
            generated = np.concatenate((generated, next_token), axis=1)
            if step + 1 == max_new_tokens:
                break
            past = outputs[1:]
            current = next_token
            mask = np.ones((ids.shape[0], past[0].shape[2] + 1), dtype=np.int64)
        return torch.from_numpy(generated)


def create_cpu_session(model_path: str, *, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def create_cuda_session(
    model_path: str,
    *,
    threads: int,
    enable_profiling: bool = False,
    profile_file_prefix: str | None = None,
) -> Any:
    # Importing torch first loads the CUDA/cuDNN DLLs bundled with its wheel.
    # ONNX Runtime 1.20 otherwise advertises CUDA but silently falls back when
    # Windows cannot resolve those shared libraries.
    import torch  # noqa: F401
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = enable_profiling
    if profile_file_prefix is not None:
        options.profile_file_prefix = profile_file_prefix
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if session.get_providers()[:1] != ["CUDAExecutionProvider"]:
        raise RuntimeError(
            "Stage 1 requires an active CUDAExecutionProvider; ONNX Runtime fell back to CPU"
        )
    return session
