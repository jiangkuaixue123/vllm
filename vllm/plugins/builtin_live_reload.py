# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in built-in live-reload worker plugin for V1 workers.

Registers worker RPCs via `vllm.plugins.live_runtime.register_worker_rpc`
when `VLLM_ENABLE_LIVE_RUNTIME=1` is set (without overriding any RPC name
already registered by an external `vllm.general_plugins` package):

- `hot_reload_forward(path=..., sha256=...)`
- `restore_forward()`
- `reload_encoder(target=..., path=..., sha256=..., dry_run=...)`
- `reset_runtime_state(seed=None, empty_cache=True)`

Also provides sync (`*_on_engine` for `LLM` / `LLMEngine`) and async
(`*_on_async_engine` for `AsyncLLM`) client-side helpers so engine frontends
require zero core edits.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import inspect
import os
import sys
import time
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.distributed as dist
import torch.nn as nn

import vllm.envs as envs
from vllm.config.compilation import CompilationMode
from vllm.plugins.live_runtime import get_worker_rpcs, register_worker_rpc
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import unlock_workspace

_T = TypeVar("_T")
_LOAD_SEQ = 0


class ProcessStateDriftError(RuntimeError):
    """Raised when a live-reloaded forward mutates guarded process state."""


@dataclasses.dataclass(frozen=True, slots=True)
class ProcessStateSnapshot:
    """Immutable snapshot of PyTorch runtime flags, `sys.path`, and env hashes."""

    grad_enabled: bool
    deterministic_algorithms: bool
    float32_matmul_precision: str
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    cuda_matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    sys_path: tuple[str, ...]
    env_digests: dict[str, str]


class ProcessStateGuard:
    """Captures and verifies guarded process state across live-reload swaps.

    Environment variable values are hashed with SHA-256 and reported only as
    advisory key names (never logging raw secret values).
    """

    def __init__(self, snapshot: ProcessStateSnapshot | None = None) -> None:
        self.baseline = self.capture() if snapshot is None else snapshot

    @staticmethod
    def capture() -> ProcessStateSnapshot:
        return ProcessStateSnapshot(
            grad_enabled=torch.is_grad_enabled(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
            sys_path=tuple(sys.path),
            env_digests={
                k: hashlib.sha256(
                    v.encode("utf-8", errors="surrogateescape")
                ).hexdigest()
                for k, v in os.environ.items()
            },
        )

    def verify(self) -> list[str]:
        """Raise `ProcessStateDriftError` on strict drift; return changed env keys."""
        current = self.capture()
        checks = (
            ("grad_enabled", self.baseline.grad_enabled, current.grad_enabled),
            (
                "deterministic_algorithms",
                self.baseline.deterministic_algorithms,
                current.deterministic_algorithms,
            ),
            (
                "float32_matmul_precision",
                self.baseline.float32_matmul_precision,
                current.float32_matmul_precision,
            ),
            (
                "cudnn_deterministic",
                self.baseline.cudnn_deterministic,
                current.cudnn_deterministic,
            ),
            (
                "cudnn_benchmark",
                self.baseline.cudnn_benchmark,
                current.cudnn_benchmark,
            ),
            (
                "cuda_matmul_allow_tf32",
                self.baseline.cuda_matmul_allow_tf32,
                current.cuda_matmul_allow_tf32,
            ),
            (
                "cudnn_allow_tf32",
                self.baseline.cudnn_allow_tf32,
                current.cudnn_allow_tf32,
            ),
            ("sys_path", self.baseline.sys_path, current.sys_path),
        )
        drifts = [
            f"{name}: {base_val!r} -> {cur_val!r}"
            for name, base_val, cur_val in checks
            if base_val != cur_val
        ]
        if drifts:
            raise ProcessStateDriftError(
                "Process state drifted during live reload: " + "; ".join(drifts)
            )
        all_keys = set(self.baseline.env_digests) | set(current.env_digests)
        return sorted(
            k
            for k in all_keys
            if self.baseline.env_digests.get(k) != current.env_digests.get(k)
        )


LayoutFingerprint = tuple[int, tuple[int, ...], tuple[int, ...], str, str]


def parameter_layout(model: nn.Module) -> dict[str, LayoutFingerprint]:
    """Return a pointer/shape/stride/dtype/device signature of all tensors."""
    layout: dict[str, LayoutFingerprint] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        layout[f"param:{name}"] = (
            param.data_ptr(),
            tuple(param.shape),
            tuple(param.stride()),
            str(param.dtype),
            str(param.device),
        )
    for name, buf in model.named_buffers(remove_duplicate=False):
        layout[f"buffer:{name}"] = (
            buf.data_ptr(),
            tuple(buf.shape),
            tuple(buf.stride()),
            str(buf.dtype),
            str(buf.device),
        )
    return layout


@dataclasses.dataclass
class _ForwardSlot:
    original: Callable[..., Any]
    boot_guard: ProcessStateGuard
    boot_layout: dict[str, LayoutFingerprint]
    active_sha256: str | None = None
    active_module_name: str | None = None
    broken: bool = False


_FORWARD_SLOTS: weakref.WeakKeyDictionary[Any, _ForwardSlot] = (
    weakref.WeakKeyDictionary()
)
_ENCODER_SLOTS: weakref.WeakKeyDictionary[Any, dict[str, _ForwardSlot]] = (
    weakref.WeakKeyDictionary()
)


def _require_enabled() -> None:
    if not envs.VLLM_ENABLE_LIVE_RUNTIME:
        raise RuntimeError(
            "Live runtime seams are disabled; set VLLM_ENABLE_LIVE_RUNTIME=1."
        )


def _all_ranks_agree(fn: Callable[[], _T]) -> _T:
    """Execute `fn()` and ensure all distributed ranks agree on success/failure."""
    if not (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    ):
        return fn()

    group = None
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group().cpu_group
    except Exception:
        group = None

    ok = True
    err_msg = ""
    result: Any = None
    try:
        result = fn()
    except Exception as exc:
        ok = False
        err_msg = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"

    world_size = dist.get_world_size(group=group)
    gathered: list[tuple[bool, str] | None] = [None] * world_size
    dist.all_gather_object(gathered, (ok, err_msg), group=group)
    failures = [
        msg
        for entry in gathered
        if entry is not None and not entry[0]
        for msg in (entry[1],)
    ]
    if failures:
        raise RuntimeError("; ".join(failures))
    return result


def _check_worker_idle(worker: Any) -> None:
    runner = worker.model_runner
    if "req_states" in runner.__dict__ and runner.req_states is not None:
        if runner.req_states.req_id_to_index:
            raise RuntimeError(
                "Cannot live-reload while requests are active on worker "
                f"({len(runner.req_states.req_id_to_index)} active)."
            )
        return
    if "requests" in runner.__dict__ and runner.requests is not None:
        if runner.requests:
            raise RuntimeError(
                "Cannot live-reload while requests are active on worker "
                f"({len(runner.requests)} active)."
            )
        return
    raise RuntimeError(
        "Cannot verify worker idleness: model_runner exposes neither "
        "`req_states` nor `requests`."
    )


def _check_reload_supported(worker: Any) -> None:
    """Reject unsupported parallelism and compilation before loading code."""
    parallel_cfg = worker.parallel_config
    if parallel_cfg.pipeline_parallel_size > 1:
        raise RuntimeError(
            "hot_reload_forward does not support pipeline_parallel_size > 1 "
            f"(got {parallel_cfg.pipeline_parallel_size})."
        )
    if parallel_cfg.data_parallel_size > 1:
        raise RuntimeError(
            "hot_reload_forward does not support data_parallel_size > 1 "
            f"(got {parallel_cfg.data_parallel_size})."
        )
    comp_cfg = worker.vllm_config.compilation_config
    if comp_cfg.mode is not None and comp_cfg.mode != CompilationMode.NONE:
        raise RuntimeError(
            "hot_reload_forward is incompatible with torch.compile / Dynamo "
            f"(compilation_config.mode={comp_cfg.mode!r}); disable compilation "
            "or use eager / full-graph-only mode."
        )
    cg_mode = comp_cfg.cudagraph_mode
    if cg_mode is not None and cg_mode.has_piecewise_cudagraphs():
        raise RuntimeError(
            "hot_reload_forward is incompatible with piecewise CUDA graphs "
            f"(cudagraph_mode={cg_mode!r}); disable piecewise capture."
        )


def _check_reload_compatible(worker: Any) -> bool:
    """Validate the decoder and determine whether it needs full recapture."""
    _check_reload_supported(worker)
    cg_mode = worker.vllm_config.compilation_config.cudagraph_mode
    if cg_mode is None or not cg_mode.has_full_cudagraphs():
        return False
    cg_mgr = worker.model_runner.__dict__.get("cudagraph_manager")
    return cg_mgr is not None and cg_mgr.needs_capture()


def _get_or_init_slot(worker: Any) -> _ForwardSlot:
    slot = _FORWARD_SLOTS.get(worker)
    if slot is None:
        model = worker.get_model()
        slot = _ForwardSlot(
            original=model.forward,
            boot_guard=ProcessStateGuard(),
            boot_layout=parameter_layout(model),
        )
        _FORWARD_SLOTS[worker] = slot
    return slot


def _clear_worker_caches(worker: Any) -> None:
    worker.reset_mm_cache()
    reset_encoder_fn = getattr(worker, "reset_encoder_cache", None)
    if callable(reset_encoder_fn):
        reset_encoder_fn()


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_verified_source(path: str, expected_sha256: str) -> bytes:
    source_bytes = Path(path).read_bytes()
    actual_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path!r}: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )
    return source_bytes


def _load_make_forward(
    path: str, expected_sha256: str
) -> tuple[str, Callable[[Callable[..., Any]], Callable[..., Any]]]:
    global _LOAD_SEQ
    source_bytes = _read_verified_source(path, expected_sha256)
    _LOAD_SEQ += 1
    mod_name = f"_vllm_live_forward_{expected_sha256}_{_LOAD_SEQ}"
    module = types.ModuleType(mod_name)
    module.__file__ = path
    sys.modules[mod_name] = module
    try:
        code = compile(source_bytes, path, "exec")
        exec(code, module.__dict__)
        make_forward = module.__dict__.get("make_forward")
        if not callable(make_forward):
            raise TypeError(
                f"Module {path!r} must define a callable `make_forward(orig_forward)`"
            )
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod_name, make_forward


def _release_and_recapture(worker: Any, needs_full_recapture: bool) -> float:
    if not needs_full_recapture:
        return 0.0
    t0 = time.perf_counter()
    runner = worker.model_runner
    cg_mgr = runner.__dict__.get("cudagraph_manager")
    if cg_mgr is not None:
        cg_mgr.release_graphs()
    speculator = runner.__dict__.get("speculator")
    if speculator is not None:
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

        for attr in vars(speculator).values():
            if isinstance(attr, CudaGraphManager):
                attr.release_graphs()
    unlock_workspace()
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
    runner.capture_model()
    return time.perf_counter() - t0


def _error_payload(exc: Exception) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _raise_if_rank_failed(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    error_classes: dict[str, type[Exception]] = {
        "ProcessStateDriftError": ProcessStateDriftError,
        "ValueError": ValueError,
        "TypeError": TypeError,
    }
    for res in results:
        if isinstance(res, dict) and not res.get("ok", True):
            err_type = str(res.get("error_type", "RuntimeError"))
            err_msg = str(res.get("error", "Live-reload worker RPC failed"))
            raise error_classes.get(err_type, RuntimeError)(err_msg)
    return results


def hot_reload_forward(
    worker: Any,
    *,
    path: str,
    sha256: str,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify, load, and atomically swap `worker.get_model().forward`."""
    try:
        model = worker.get_model()
        slot = _get_or_init_slot(worker)
        prev_forward = model.forward
        prev_sha256 = slot.active_sha256
        prev_module_name = slot.active_module_name
        loaded_mod_name: str | None = None

        def _phase1_preflight_load_and_verify() -> tuple[str, Callable[..., Any], bool]:
            nonlocal loaded_mod_name
            _require_enabled()
            if slot.broken:
                raise RuntimeError(
                    "Worker forward slot is marked broken after a failed rollback; "
                    "restart the worker."
                )
            _check_worker_idle(worker)
            needs_recap = _check_reload_compatible(worker)
            mod_name, make_forward = _load_make_forward(path, sha256)
            loaded_mod_name = mod_name
            new_fwd = make_forward(slot.original)
            if not callable(new_fwd):
                raise TypeError(
                    f"`make_forward` in {path!r} must return a callable, "
                    f"got {type(new_fwd).__name__}"
                )
            slot.boot_guard.verify()
            if parameter_layout(model) != slot.boot_layout:
                raise ProcessStateDriftError(
                    "Model parameter/buffer layout drifted during live reload."
                )
            return mod_name, new_fwd, needs_recap

        try:
            mod_name, new_forward, needs_full_recapture = _all_ranks_agree(
                _phase1_preflight_load_and_verify
            )
        except Exception:
            if loaded_mod_name is not None:
                sys.modules.pop(loaded_mod_name, None)
            raise

        # Phase 2: All ranks agreed on Phase 1. Run swap + capture collectives
        # outside _all_ranks_agree so an asymmetric capture error never hangs
        # in gloo while peers block in NCCL.
        try:
            model.forward = new_forward
            _clear_worker_caches(worker)
            capture_s = _release_and_recapture(worker, needs_full_recapture)
            env_changed = slot.boot_guard.verify()
            if parameter_layout(model) != slot.boot_layout:
                raise ProcessStateDriftError(
                    "Model parameter/buffer layout drifted after live reload."
                )
        except Exception:
            sys.modules.pop(mod_name, None)
            model.forward = prev_forward
            slot.active_sha256 = prev_sha256
            slot.active_module_name = prev_module_name
            slot.broken = True
            raise

        if prev_module_name is not None and prev_module_name != mod_name:
            sys.modules.pop(prev_module_name, None)
        slot.active_sha256 = sha256
        slot.active_module_name = mod_name
        return {
            "ok": True,
            "active": sha256,
            "capture_s": capture_s,
            "env_changed": env_changed,
        }
    except Exception as exc:
        if raise_on_error:
            raise
        return _error_payload(exc)


def restore_forward(worker: Any, *, raise_on_error: bool = True) -> dict[str, Any]:
    """Restore the original `model.forward` and verify boot process state."""
    try:
        model = worker.get_model()
        slot = _get_or_init_slot(worker)

        def _phase1_preflight() -> bool:
            _require_enabled()
            if slot.broken:
                raise RuntimeError(
                    "Worker forward slot is marked broken after a failed rollback; "
                    "restart the worker."
                )
            _check_worker_idle(worker)
            return _check_reload_compatible(worker)

        needs_full_recapture = _all_ranks_agree(_phase1_preflight)

        try:
            model.forward = slot.original
            if slot.active_module_name is not None:
                sys.modules.pop(slot.active_module_name, None)
            slot.active_module_name = None
            slot.active_sha256 = None
            _clear_worker_caches(worker)
            capture_s = _release_and_recapture(worker, needs_full_recapture)
            env_changed = slot.boot_guard.verify()
            if parameter_layout(model) != slot.boot_layout:
                raise ProcessStateDriftError(
                    "Model parameter/buffer layout drifted relative to boot snapshot."
                )
        except Exception:
            slot.broken = True
            raise
        return {
            "ok": True,
            "active": None,
            "capture_s": capture_s,
            "env_changed": env_changed,
        }
    except Exception as exc:
        if raise_on_error:
            raise
        return _error_payload(exc)


def reset_runtime_state(
    worker: Any,
    *,
    seed: int | None = None,
    empty_cache: bool = True,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Reset MM/encoder caches, optionally empty accelerator cache, and reseed."""
    try:
        _require_enabled()
        _clear_worker_caches(worker)
        if empty_cache and torch.accelerator.is_available():
            torch.accelerator.empty_cache()
        target_seed = worker.model_config.seed if seed is None else seed
        set_random_seed(
            target_seed,
            data_parallel_index=worker.parallel_config.data_parallel_index,
        )
        return {"ok": True, "seed": target_seed, "empty_cache": empty_cache}
    except Exception as exc:
        if raise_on_error:
            raise
        return _error_payload(exc)


def _encoder_target(worker: Any, target: str) -> nn.Module:
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

    _require_enabled()
    _check_reload_supported(worker)
    config = worker.vllm_config
    if config.parallel_config.world_size != 1:
        raise RuntimeError("Encoder reload requires a single worker.")
    if config.ec_transfer_config is not None or config.kv_transfer_config is not None:
        raise RuntimeError("Encoder reload does not support EC or KV transfer.")
    state = worker.model_runner.model_state
    if (
        not state.supports_mm_inputs
        or not state.encoder_runner.model._tower_model_names
    ):
        raise ValueError("This worker has no multimodal encoder.")
    model = state.encoder_runner.model
    if not any(
        target == root or target.startswith(root + ".")
        for root in model._tower_model_names
    ):
        raise ValueError(f"{target!r} is not in an encoder tower.")
    module = dict(model.named_modules()).get(target)
    if (
        module is None
        or isinstance(module, StageMissingLayer)
        or type(module).forward is nn.Module.forward
    ):
        raise ValueError(f"Missing encoder module {target!r}.")
    if config.compilation_config.compile_mm_encoder or has_compiled_submodule(model):
        raise RuntimeError("Encoder reload does not support torch.compile.")
    return module


def _swap_encoder_forward(
    worker: Any, module: nn.Module, forward: Callable, slot: _ForwardSlot
) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.multimodal.encoder_budget import MultiModalBudget
    from vllm.platforms import current_platform
    from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture

    runner = worker.model_runner
    encoder = runner.model_state.encoder_runner
    manager = encoder.cudagraph_manager
    captured = manager is not None and manager.is_captured()
    previous = module.forward
    called = False
    traced = False

    def record_call(*args):
        nonlocal called, traced
        called = True
        if captured and current_platform.is_current_stream_capturing():
            traced = True

    def layout(out: torch.Tensor):
        return out.shape, out.dtype, out.device

    def graph_layout():
        return {
            (path, key): layout(meta.output_buffer)
            for path, graphs in manager.budget_graphs.items()
            for key, meta in graphs.items()
        }

    def verify():
        slot.boot_guard.verify()
        if parameter_layout(encoder.model) != slot.boot_layout:
            raise ProcessStateDriftError("Encoder reload changed the model layout.")

    def probe():
        outputs = encoder.execute_mm_encoder(inputs)
        if not called or not outputs:
            raise RuntimeError("Encoder probe did not reach the target module.")
        if not all(torch.isfinite(out).all() for out in outputs):
            raise RuntimeError("Non-finite encoder output.")
        return [layout(out) for out in outputs]

    def recapture():
        with freeze_gc_for_cudagraph_capture():
            encoder.capture()
        if graph_layout() != previous_graphs:
            raise RuntimeError("Encoder reload changed the captured output layout.")

    with set_current_vllm_config(worker.vllm_config):
        budget = MultiModalBudget(
            worker.vllm_config, runner.mm_registry, enable_cache=False
        )
        inputs = budget.get_dummy_encoder_profile_inputs(max_items_per_batch=1)
        verify()
        previous_graphs = graph_layout() if captured else {}
        encoder.clear()
        try:
            with module.register_forward_hook(record_call):
                expected = probe()
                module.forward = forward
                called = False
                if probe() != expected:
                    raise RuntimeError("Encoder reload changed the embedding layout.")
                if captured:
                    recapture()
                    if not traced:
                        raise RuntimeError(
                            "Encoder capture bypassed the target module."
                        )
            verify()
        except Exception:
            module.forward = previous
            try:
                if captured:
                    recapture()
                verify()
            except Exception as exc:
                slot.broken = True
                raise RuntimeError(
                    "Encoder rollback failed. Restart the worker."
                ) from exc
            raise


@torch.inference_mode()
def reload_encoder(
    worker: Any, *, target: str, path: str | None, sha256: str, dry_run: bool
) -> dict[str, Any]:
    """Replace a tower module's forward or restore its original binding."""
    mod_name = None
    try:
        module = _encoder_target(worker, target)
        encoder = worker.model_runner.model_state.encoder_runner
        manager = encoder.cudagraph_manager
        slots = _ENCODER_SLOTS.get(worker, {})
        if any(s.broken for s in slots.values()):
            raise RuntimeError("Encoder rollback failed. Restart the worker.")
        slot = slots.get(target)
        plan = {
            "ok": True,
            "target": target,
            "active": slot.active_sha256 if slot else None,
            "graphs": manager.path_token_budgets
            if manager is not None and manager.is_captured()
            else {},
        }
        if dry_run or (path is None and slot is None):
            if path is not None:
                compile(_read_verified_source(path, sha256), path, "exec")
            return plan
        _check_worker_idle(worker)
        if slot is None:
            slot = _ForwardSlot(
                module.forward, ProcessStateGuard(), parameter_layout(encoder.model)
            )
            _ENCODER_SLOTS.setdefault(worker, {})[target] = slot
        forward = slot.original
        if path is not None:
            mod_name, make_forward = _load_make_forward(path, sha256)
            forward = make_forward(slot.original)
            if not callable(forward):
                raise TypeError("make_forward must return a callable.")
        _swap_encoder_forward(worker, module, forward, slot)
        if slot.active_module_name is not None:
            sys.modules.pop(slot.active_module_name, None)
        slot.active_module_name = mod_name
        slot.active_sha256 = sha256 if path is not None else None
        if path is None:
            del slots[target]
        return {**plan, "active": slot.active_sha256}
    except Exception as exc:
        if mod_name is not None:
            sys.modules.pop(mod_name, None)
        return _error_payload(exc)


def register_builtin_live_reload() -> None:
    """Register built-in live-reload worker RPCs without overriding existing ones."""
    existing = get_worker_rpcs()
    handlers: dict[str, Callable[..., Any]] = {
        "hot_reload_forward": hot_reload_forward,
        "restore_forward": restore_forward,
        "reload_encoder": reload_encoder,
        "reset_runtime_state": reset_runtime_state,
    }
    for name, handler in handlers.items():
        if name not in existing:
            register_worker_rpc(name, handler)


def _require_sync_engine(engine: Any) -> None:
    if inspect.iscoroutinefunction(engine.collective_rpc):
        raise TypeError(
            "Sync `*_on_engine` helper received an async engine; "
            "use `*_on_async_engine` instead."
        )


def _reset_sync_engine_caches(engine: Any) -> None:
    if not engine.reset_prefix_cache():
        raise RuntimeError(
            "Cannot live-reload while requests are in flight or KV cache "
            "blocks are in use."
        )
    reset_mm = getattr(engine, "reset_mm_cache", None)
    if callable(reset_mm):
        reset_mm()


async def _reset_async_engine_caches(engine: Any) -> None:
    if not await engine.reset_prefix_cache():
        raise RuntimeError(
            "Cannot live-reload while requests are in flight or KV cache "
            "blocks are in use."
        )
    reset_mm = getattr(engine, "reset_mm_cache", None)
    if callable(reset_mm):
        await reset_mm()


def _encoder_args(target: str, path: str | Path | None, sha256: str | None):
    _require_enabled()
    if path is None and sha256 is not None:
        raise ValueError("Cannot supply a digest when restoring an encoder.")
    if path is not None and sha256 is None:
        sha256 = _sha256_file(path)
    return {
        "target": target,
        "path": str(path) if path is not None else None,
        "sha256": sha256 or "",
    }


def reload_encoder_on_engine(
    engine: Any,
    *,
    target: str,
    path: str | Path | None,
    sha256: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Reload a tower forward on an idle LLM or LLMEngine. Pass None to restore."""
    _require_sync_engine(engine)
    args = _encoder_args(target, path, sha256)
    core = getattr(engine, "llm_engine", engine)
    if not dry_run and core.has_unfinished_requests():
        raise RuntimeError("Drain all requests before reloading the encoder.")
    plan = _raise_if_rank_failed(
        engine.collective_rpc("reload_encoder", kwargs={**args, "dry_run": True})
    )
    if dry_run:
        return plan
    _reset_sync_engine_caches(engine)
    engine.reset_encoder_cache()
    return _raise_if_rank_failed(
        engine.collective_rpc("reload_encoder", kwargs={**args, "dry_run": False})
    )


async def reload_encoder_on_async_engine(
    engine: Any,
    *,
    target: str,
    path: str | Path | None,
    sha256: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Validate before draining AsyncLLM. Leave admission closed on failure."""
    args = _encoder_args(target, path, sha256)
    plan = _raise_if_rank_failed(
        await engine.collective_rpc("reload_encoder", kwargs={**args, "dry_run": True})
    )
    if dry_run:
        return plan
    if await engine.is_paused():
        raise RuntimeError("Encoder reload requires control of the admission pause.")
    await engine.pause_generation(mode="wait", clear_cache=False)
    await _reset_async_engine_caches(engine)
    await engine.reset_encoder_cache()
    result = _raise_if_rank_failed(
        await engine.collective_rpc("reload_encoder", kwargs={**args, "dry_run": False})
    )
    await engine.resume_generation()
    return result


def hot_reload_forward_on_engine(
    engine: Any, path: str | Path, sha256: str | None = None
) -> list[dict[str, Any]]:
    """Sync helper (`LLM`/`LLMEngine`): flush caches and call `hot_reload_forward`."""
    _require_sync_engine(engine)
    resolved_path = str(path)
    digest = _sha256_file(resolved_path) if sha256 is None else sha256
    _reset_sync_engine_caches(engine)
    results = _raise_if_rank_failed(
        engine.collective_rpc(
            "hot_reload_forward",
            kwargs={"path": resolved_path, "sha256": digest, "raise_on_error": False},
        )
    )
    if not engine.reset_prefix_cache():
        raise RuntimeError(
            "Post-swap reset_prefix_cache() failed; requests populated KV "
            "cache during live reload."
        )
    return results


def restore_forward_on_engine(engine: Any) -> list[dict[str, Any]]:
    """Sync helper (`LLM`/`LLMEngine`): flush caches and call `restore_forward`."""
    _require_sync_engine(engine)
    _reset_sync_engine_caches(engine)
    results = _raise_if_rank_failed(
        engine.collective_rpc("restore_forward", kwargs={"raise_on_error": False})
    )
    if not engine.reset_prefix_cache():
        raise RuntimeError(
            "Post-restore reset_prefix_cache() failed; requests populated KV "
            "cache during restore."
        )
    return results


def reset_runtime_state_on_engine(
    engine: Any, *, seed: int | None = None, empty_cache: bool = True
) -> list[dict[str, Any]]:
    """Sync helper (`LLM`/`LLMEngine`): flush caches and call `reset_runtime_state`."""
    _require_sync_engine(engine)
    _reset_sync_engine_caches(engine)
    results = engine.collective_rpc(
        "reset_runtime_state",
        kwargs={"seed": seed, "empty_cache": empty_cache, "raise_on_error": False},
    )
    return _raise_if_rank_failed(results)


async def hot_reload_forward_on_async_engine(
    engine: Any, path: str | Path, sha256: str | None = None
) -> list[dict[str, Any]]:
    """Async helper (`AsyncLLM`): flush caches and call `hot_reload_forward`."""
    resolved_path = str(path)
    digest = _sha256_file(resolved_path) if sha256 is None else sha256
    await _reset_async_engine_caches(engine)
    results = _raise_if_rank_failed(
        await engine.collective_rpc(
            "hot_reload_forward",
            kwargs={"path": resolved_path, "sha256": digest, "raise_on_error": False},
        )
    )
    if not await engine.reset_prefix_cache():
        raise RuntimeError(
            "Post-swap reset_prefix_cache() failed; requests populated KV "
            "cache during live reload."
        )
    return results


async def restore_forward_on_async_engine(engine: Any) -> list[dict[str, Any]]:
    """Async helper (`AsyncLLM`): flush caches and call `restore_forward`."""
    await _reset_async_engine_caches(engine)
    results = _raise_if_rank_failed(
        await engine.collective_rpc("restore_forward", kwargs={"raise_on_error": False})
    )
    if not await engine.reset_prefix_cache():
        raise RuntimeError(
            "Post-restore reset_prefix_cache() failed; requests populated KV "
            "cache during restore."
        )
    return results


async def reset_runtime_state_on_async_engine(
    engine: Any, *, seed: int | None = None, empty_cache: bool = True
) -> list[dict[str, Any]]:
    """Async helper (`AsyncLLM`): flush caches and call `reset_runtime_state`."""
    await _reset_async_engine_caches(engine)
    results = await engine.collective_rpc(
        "reset_runtime_state",
        kwargs={"seed": seed, "empty_cache": empty_cache, "raise_on_error": False},
    )
    return _raise_if_rank_failed(results)
