# Mia recipe update — December 13, 2026

Qwen4 35B FP8 now pins recipe `9d5ad0d9143afea23876a37e557eddc2b4670fc4`.
Its source build includes the grammar library and CUDA graph fix. The adapter
passes an explicit 16 GiB prompt-cache budget. Model and DFlash2 snapshots,
512K context, 16 slots and the authenticated proxy remain configured as before.

DeepSeek V4.1 Flash 1017 now pins recipe
`c7f2b85100f0a7b099c92a4e21825e30d93c9c51` and engine
`fbbc97132cd004237d9887b8d3185896efaedc5c`. The patch-derived image tag is
`tensorfold-dsv41:exl3-tp2-73cf2f106ba7`, including the digest-pinned NVIDIA
base image in the hash. Both ranks need this image. Model, Engram, input-tool,
kernel-kit and compiler pins are unchanged. Spill and KV sharding remain
upstream opt-in features; existing memory guards and NVIDIA runtime adaptation
remain enabled.

Qwen3.8 27B TensorFold already matches upstream at `c11ff138`; no recipe or
weight change is required.

Deploy through this Git project in `~/workspace/ml-compute` on each host.
Back up the current profile, recipe environment, image ID and source revision
before pulling. Stop DeepSeek using its old adapter before changing its pin;
its build requires the memory occupied by the running model. After pulling,
run the matching adapter's `update`, `prepare`, `start` and `smoke` actions.
For Qwen4, build the new image before `restart`; retain the old image ID for
rollback. For Qwen3.8, use `restart` and `smoke`. Check authenticated completion
and streaming in addition to the proxy's authentication smoke test.

The full upstream inventory is in
[`registry/upstream-audit-2026-12-13.json`](../registry/upstream-audit-2026-12-13.json).
