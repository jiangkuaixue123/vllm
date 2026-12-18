# Live Runtime Plugin Seams

Live runtime plugin seams let out-of-tree `vllm.general_plugins` packages bind worker RPCs without passing `--worker-extension-cls` or patching vLLM internals.

!!! warning "Security"
    Live runtime seams are **disabled by default** (`VLLM_ENABLE_LIVE_RUNTIME=0`). See [Security](../usage/security.md#1-minimize-exposed-endpoints) before enabling them, and use `VLLM_PLUGINS` to allowlist only trusted plugins.

## Enabling live runtime seams

Set `VLLM_ENABLE_LIVE_RUNTIME=1` alongside `VLLM_PLUGINS` before starting the engine or server:

```bash
VLLM_ENABLE_LIVE_RUNTIME=1 VLLM_PLUGINS=my_live_plugin vllm serve my-model
```

`VLLM_ENABLE_LIVE_RUNTIME` defaults to `False` and is separate from `VLLM_SERVER_DEV_MODE`:

- `VLLM_SERVER_DEV_MODE=1` registers HTTP admin endpoints (`/collective_rpc`, `/sleep`, `/reset_prefix_cache`) on the API server.
- `VLLM_ENABLE_LIVE_RUNTIME=1` binds in-process worker RPC handlers registered in `vllm.plugins.live_runtime`.

## Writing a `vllm.general_plugins` plugin

Register worker RPCs in `vllm.plugins.live_runtime` inside a re-entrant `vllm.general_plugins` entry point (either directly or with the `@register_worker_rpc("name")` decorator). For custom weight transports, register an engine with `WeightTransferEngineFactory.register_engine` and pair it with worker RPCs registered via `register_worker_rpc`.

```python
# my_live_plugin/__init__.py
from typing import Any

from vllm.plugins.live_runtime import register_worker_rpc


def register() -> None:
    @register_worker_rpc("live_ping")
    def _worker_ping(worker: Any, tag: str) -> dict[str, Any]:
        return {"rank": worker.rank, "tag": tag}
```

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
my_live_plugin = "my_live_plugin:register"
```

Registered worker RPCs bind onto `WorkerWrapperBase.worker` during `init_worker()` when `VLLM_ENABLE_LIVE_RUNTIME=1` and raise `ValueError` on invalid/dunder names or attribute collisions with `WorkerWrapperBase` or the worker class.

## Built-in live-reload worker plugin

With `VLLM_ENABLE_LIVE_RUNTIME=1`, `vllm.plugins.builtin_live_reload` registers the following worker RPCs unless an external plugin already registered the same name.

- `hot_reload_forward(path=..., sha256=...)`: Reads the candidate file once and verifies its SHA-256 (zero TOCTOU), loads `make_forward(orig_forward)` into a uniquely named isolated module, checks `ProcessStateGuard`, `parameter_layout(model)` (`data_ptr`, `shape`, `stride`, `dtype`, `device`), and worker idleness, swaps `worker.get_model().forward`, clears MM/encoder caches, and releases/recaptures full CUDA graphs (including workspace unlock) when active. Coordinates all distributed ranks with `_all_ranks_agree`, fails closed when `torch.compile` / Dynamo or piecewise CUDA graphs are enabled, and rolls back automatically on error.
- `restore_forward()`: Restores the boot `model.forward`, removes the isolated module from `sys.modules`, releases/recaptures full CUDA graphs if active, verifies boot process state across all ranks, and marks the slot broken if restore fails.
- `reload_encoder` updates or restores a multimodal tower module. Use the [encoder helpers](#reloading-a-multimodal-encoder) to coordinate scheduler and worker caches.
- `reset_runtime_state(seed=None, empty_cache=True)`: Clears worker MM/encoder caches, optionally empties accelerator cache, and deterministically reseeds worker RNGs.

Client-side helpers in `vllm.plugins.builtin_live_reload` verify `reset_prefix_cache()` succeeded (refusing if requests/KV blocks are active), flush MM caches if supported, compute the SHA-256 digest when omitted, and invoke `engine.collective_rpc(...)` directly — with separate sync (`*_on_engine` for `LLM`/`LLMEngine`) and async (`*_on_async_engine` for `AsyncLLM`) variants:

```python
from vllm.plugins.builtin_live_reload import (
    hot_reload_forward_on_async_engine,
    hot_reload_forward_on_engine,
    reset_runtime_state_on_engine,
    restore_forward_on_engine,
)

# Sync (LLM / LLMEngine)
hot_reload_forward_on_engine(engine, "/path/to/candidate_forward.py")
reset_runtime_state_on_engine(engine, seed=123)
restore_forward_on_engine(engine)

# Async (AsyncLLM)
await hot_reload_forward_on_async_engine(async_llm, "/path/to/candidate_forward.py")
```

## Reloading a multimodal encoder

Use a single GPU with compilation disabled. Both an ordinary multimodal engine
and an encoder-only engine can capture encoder graphs with decoder graphs off.
Use `mm_encoder_only=True` and `enable_prefix_caching=False` for an encoder-only
engine. EC and KV transfer are unsupported. Serialize administrative changes
and keep the model weights, preprocessing, token budgets and embedding layout fixed.

The target is the module name under a tower registered by the model. For
example, Qwen's `visual.merger` runs during both eager encoding and graph
capture. The trusted patch file defines `make_forward(original)` and returns
a callable with the original arguments. Each patch receives the startup
binding, including when replacing a previous patch.

!!! warning
    The patch executes Python with the worker's privileges. Only load reviewed
    code from an operator-controlled path. A digest checks file identity and
    cannot protect against side effects such as in-place weight mutations.

To test the reload path, save this identity wrapper as `/opt/patches/merger.py`.

```python
def make_forward(original):
    def forward(x):
        return original(x)

    return forward
```

Start an engine and use the same digest for validation and installation.

```python
# Set VLLM_ENABLE_LIVE_RUNTIME=1 before starting Python.
from hashlib import sha256
from pathlib import Path

from vllm import LLM
from vllm.plugins.builtin_live_reload import reload_encoder_on_engine

llm = LLM(
    "Qwen/Qwen3.5-0.8B",
    max_model_len=2048,
    limit_mm_per_prompt={"image": 2, "video": 0},
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "NONE",
        "cudagraph_mm_encoder": True,
        "encoder_cudagraph_token_budgets": [64, 256],
        "encoder_cudagraph_max_vision_items_per_batch": 2,
    },
)
target = "visual.merger"
patch = Path("/opt/patches/merger.py")
digest = sha256(patch.read_bytes()).hexdigest()
plan = reload_encoder_on_engine(
    llm, target=target, path=patch, sha256=digest, dry_run=True
)
reload_encoder_on_engine(llm, target=target, path=patch, sha256=digest)
reload_encoder_on_engine(llm, target=target, path=None)  # Restore startup code.
```

A dry run checks the target, configuration, SHA-256 and syntax without
executing the file or clearing caches. Pass `sha256=` to pin a reviewed digest.
Run the synchronous helper with exclusive access to an idle engine.
`reload_encoder_on_async_engine` drains requests with `pause_generation(mode="wait")`
after validation. It resumes on success and leaves admission paused on error
during the update.

Updates invalidate prefix KV, processor and encoder caches. The worker checks
an eager input and rebuilds every active encoder graph in a fresh pool.
Decoder graphs and their workspace stay intact. A replacement that needs
a larger shared workspace requires a restart.

If the probe or capture fails, the worker restores the previous binding and
recaptures its graphs. If rollback fails, restart the worker before serving
requests.

## Concrete Use Cases

### 1. Fast `forward()` kernel iteration on a warm server

Keep model weights and KV cache allocated while iterating on a candidate `forward()` patch (with automatic rollback and deterministic reseeding):

```python
from vllm import LLM, SamplingParams
from vllm.plugins.builtin_live_reload import (
    hot_reload_forward_on_engine,
    reset_runtime_state_on_engine,
    restore_forward_on_engine,
)

# Launch with: VLLM_ENABLE_LIVE_RUNTIME=1 python bench.py
llm = LLM("Qwen/Qwen3-0.6B", enforce_eager=False, compilation_config={"mode": 0})
hot_reload_forward_on_engine(llm, "candidate_forward.py")
reset_runtime_state_on_engine(llm, seed=42)
out = llm.generate(["Hello"], SamplingParams(temperature=0.0, max_tokens=32))
restore_forward_on_engine(llm)
```

### 2. Selective CUDA graph bucket recapture & `keep_graph=True` retention

Drop and recapture a single `FULL` decode bucket without clearing unrelated captured buckets:

```python
from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper

wrapper = CUDAGraphWrapper(
    runnable=fn,
    vllm_config=vllm_config,
    runtime_mode=CUDAGraphMode.FULL,
    cudagraph_options=CUDAGraphOptions(keep_graph=True),
)
# Inspect or selectively drop one captured descriptor without clearing others:
descs = wrapper.captured_descriptors()
wrapper.reset_graph(descs[0])
```

### 3. Composable out-of-tree plugin registration without `--worker-extension-cls`

Register distinct worker RPCs from multiple `vllm.general_plugins` packages with automatic collision checking:

```python
from vllm.plugins.live_runtime import register_worker_rpc


def register() -> None:
    @register_worker_rpc("my_custom_probe")
    def _probe(worker, tag: str) -> dict[str, object]:
        return {"rank": worker.rank, "tag": tag}
```
