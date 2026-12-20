# Release Notes — `v0.10.2` (`tobu-mistral5-nano` for AMD Strix Halo `gfx1151`)

**Date:** 2026-12-20  
**Scope:** `tobu-mistral5-nano` (`engines/mistral5-nano-gfx1151`) weight loading only. Kernels, decode, server and presets are unchanged from `v0.10.0`. `tobu-q4-35b` stays on `v0.10.1`.  
**Reproducible binary:** `tobu-mistral5-nano`  
- **SHA-256:** `19876f68c800127256cce008d9d4bf9b54518a14b000d4974e44dd34162573ab`  
- **Size:** `2,546,856` bytes  
- **Verified byte-identical** across two clean builds in `tobu-build:gfx1151`. The same container rebuilds the unchanged `v0.10.0` sources to the published `fc4869be…`.

## What was wrong

`NemoEngine::Load` uploaded every weight tensor with `hipMemcpy(dst, tensor.data, n, hipMemcpyHostToDevice)` directly from the read-only private `mmap` of the GGUF. ROCm registers that pageable range as a userptr, and the pages stay resident (they refault even after `MADV_DONTNEED`). During load the whole file (~56 GB) therefore sat in RAM next to the GPU copy (~60 GB GTT).

On a 128 GB box with nothing else running this barely fits. With ~16 GB of other memory residents (for example a VM), free memory reached 0 and the load hung forever, busy-waiting in `rocr::core::BusyWaitSignal::WaitRelaxed` with the GPU idle.

## Fix

- New `copy_from_map()` for all weight uploads: ranges of at least 1 MiB that lie inside the GGUF mapping go through a 256 MiB pinned host buffer (`hipHostMalloc`): CPU `memcpy` mmap -> buffer, `hipMemcpy` buffer -> device, then `madvise(MADV_DONTNEED)` on the page-aligned uploaded range. HIP never touches the mmap pages, so they are really released; a later CPU read refaults from the file.
- Small tensors and pointers outside the mapping keep the plain `hipMemcpy`. If `hipHostMalloc` fails once, the loader falls back to plain `hipMemcpy` for the rest of the load.
- `GgufFile::Base()` accessor in `gguf.hpp`.

## Measured

Measured with the identical loader change on the development engine (same `Load` code path):


- Resident file pages stay ~0 during load. On the box with ~16 GB of other residents the engine is ready in **32 s** (the second box, unpatched: 68 s).
- Output bit-identical to the unpatched engine: temperature 0, 200 tokens, same md5 including reasoning.
- Speed figures in the README are from `v0.10.0`; `v0.10.2` does not touch any kernel or the decode path.

## Upgrade

`./install.sh --engine mistral5-nano` downloads the `v0.10.2` binary (pinned sha256 above). Weights and presets are unchanged.
