# 2026-12-23 — q4e P2P probe / IOMMU fault poisoned pyrite's CUDA driver

**Status:** diagnosis only — no config, boot, or deployment changes made. Owner to reboot pyrite.

## Summary

The `invalid device: CUDA0` error in `llama-cuda` after restarting it was **not** a preset,
container, or `--device` problem. The q4e engine's peer-to-peer (P2P) check, launched by
`RUNBOOK.md` step 2 on a host without `iommu=pt`, performed a GPU-to-GPU DMA write that the
Intel IOMMU blocked. That produced `Xid 31` (MMU fault) and `Xid 154` (`Node Reboot Required`)
on both Tesla P100s, leaving the NVIDIA driver in a state where CUDA initialization fails
host-wide with `CUDA_ERROR_UNKNOWN` (999). A host reboot is required to clear it.

## Timeline (local time EST; `llama-cuda` logs use UTC)

| Time (local) | Event |
| --- | --- |
| 11:16:27 | `docker stop llama-cuda` (dockerd: `stopping restart-manager` container `1101c70a…`), freeing both cards |
| 11:18:44 | `run.sh` starts q4e (RUNBOOK step 2); `[strata]` logs `engine started: …/engine-q4e/build/q4e --serve … --layer-split auto` |
| 11:18:44 | q4e's forked `p2p_child` calls `cudaDeviceEnablePeerAccess` + `cudaMemcpyPeer` / `k_p2p_store` between cards 0 and 1 |
| 11:18:44 | DMAR: `[DMA Write NO_PASID] Request device [03:00.0] fault addr 0xdfffc000 [fault reason 0x05] PTE Write access is not set` (×5) |
| 11:18:44 | `NVRM: Xid (PCI:0000:04:00): 31, pid=1948, name=modprobe, channel 0x06000003, intr 10000000. MMU Fault: ENGINE CE0 HUBCLIENT_CE0 faulted @ 0x1_00010000. Fault is of type FAULT_UNSUPPORTED_APERTURE ACCESS_TYPE_WRITE` |
| 11:18:44 | `NVRM: Xid (PCI:0000:03:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)` and same for `PCI:0000:04:00` |
| ~11:18:45 | q4e reports `P2P check (a child process, 0.7 s): a test copy between the cards came back as zeros (with an Intel IOMMU translating DMA, iommu=pt on the kernel command line usually fixes P2P)` |
| ~11:18:45 | `q4e serve: cuda: unknown error at cudaSetDevice(k.dev)` → engine exits 1 (`EngineDied`) |
| 11:24:08 UTC / 11:24:09 local | `docker start llama-cuda` succeeds as a process, but every model load fails: `ggml_cuda_init: failed to initialize CUDA: unknown error` → `error while handling argument "--device": invalid device: CUDA0` → `model name=Qwen3.8-27B failed to load` |

There were no other Xid events in this boot; the NVIDIA kernel module loaded Dec 6 05:35:48
(uptime 17 days).

## Evidence confirming host-level CUDA failure (not container/config)

- `cuInit(0)` returns **999 (`CUDA_ERROR_UNKNOWN`)** both on the host and inside `llama-cuda`.
- `docker exec llama-cuda /app/llama-server --list-devices` →
  `ggml_cuda_init: failed to initialize CUDA: unknown error`, `Available devices: (none)`.
  Because CUDA never initializes, no `CUDA0` device exists to parse; the `--device` error is
  a misleading downstream symptom.
- Container GPU plumbing is intact: `DeviceRequests` requests all GPUs,
  `NVIDIA_VISIBLE_DEVICES=all`, `/dev/nvidia0`, `/dev/nvidia1`, `/dev/nvidiactl`,
  `/dev/nvidia-uvm`, `/dev/nvidia-modeset` are present; `nvidia-smi` works inside the
  container; `libcuda.so.1` → `libcuda.so.580.196.11` matches the host driver
  (580.196.11, CUDA 13.0) and host `libcuda.so.1` byte-for-byte.
- `nvidia-smi` shows both P100s at 0 MiB / 0% util, no processes, Default compute mode,
  ECC clean — management queries work while CUDA context creation fails.
- `/opt/llama/config/presets.ini` is byte-identical to `llama_router_presets/pyrite.ini`
  (`device = CUDA0,CUDA1` unchanged); image `ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.0`
  unchanged.
- `curl http://127.0.0.1:8502/health/readiness` returned 200 `healthy` — a shallow router
  check that does not probe CUDA/model load, so gateway health did not reflect the outage.

## Root cause in the q4e trial

- `/proc/cmdline` on pyrite:
  `BOOT_IMAGE=/boot/vmlinuz-6.8.0-155-generic root=UUID=… ro reboot=efi nvidia.NVreg_PreserveVideoMemoryAllocations=0`
  — **no `iommu=pt`** (Intel VT-d DMA translation active).
- Upstream `Scream-P100/README.md:744` and `docs/Q4E.md:498` state `iommu=pt` (or VT-d off)
  is required for peer access on Intel boards; without it, P2P copies silently deliver zeros.
- `RUNBOOK.md` step 2 starts `bash run.sh …` with no `Q4E_XCHG=host` and no kernel-param
  prerequisite, so `engine-q4e/src/q4e.cu:5676` calls `pf::p2p_check()` (line 1642), which
  forks a child that enables peer access (`cudaDeviceEnablePeerAccess` at line 1477) and
  writes 1 MiB card-to-card by `cudaMemcpyPeer` and kernel stores (lines 1488, 1496).
- That peer write violated the IOMMU's write permission (`DMAR … PTE Write access is not
  set`), caused `Xid 31` (`FAULT_UNSUPPORTED_APERTURE ACCESS_TYPE_WRITE`) on GPU 04:00,
  and triggered `Xid 154` recovery action `0x2 = Node Reboot Required` on **both** GPUs.
  q4e's P2P check only detected the resulting zeros (engine log message) after the driver
  was already poisoned.
- `strata-vision`'s `ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is
  detected` in `q4e.log` is expected, not the cause: `profile.json` sets vision `"gpu": false`
  so the vision encoder runs on CPU by design.

## Proposed solutions

### 1. Recover pyrite (owner action)

Full host reboot — Xid 154 `0x2` explicitly requires it; container or service restart cannot
clear RM's error state. Verify after reboot before running any GPU workload:

```bash
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
docker exec llama-cuda /app/llama-server --list-devices   # both P100s listed, no ggml_cuda_init error
curl -s http://127.0.0.1:8502/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Reply with exactly: P100 OK"}],"max_tokens":20,"temperature":0}'
```

Do not rely on `/health/readiness` or `/v1/models` alone; they pass even when model load fails.

### 2. Prevent recurrence when retrying q4e

Pick one before re-running RUNBOOK step 2:

- **No boot change (recommended first):** set `Q4E_XCHG=host` for the q4e run, e.g.
  `Q4E_XCHG=host nohup bash run.sh /mnt/fast_scratch/scream-q4e-trial --port 8210 …`
  (or add `"Q4E_XCHG": "host"` to `profile.json`'s `env`).
  `q4e.cu:1643` returns immediately from `p2p_check()`, and `q4e.cu:1829` sets `p2p = false`,
  so no `cudaDeviceEnablePeerAccess` / peer DMA is ever attempted; exchanges go through
  page-locked host memory with identical bits, at some throughput cost (documented upstream).
- **For full P2P performance:** add `iommu=pt` to pyrite's GRUB kernel command line (requires
  another reboot), matching upstream's Intel VT-d requirement. Keep `Q4E_XCHG=host` until
  that reboot has happened and P2P has been sanity-checked safely.
- **Do not use `Q4E_P2P_PROBE=0` or `Q4E_P2P_CHECK=0` alone as a workaround:** they only skip
  the probes; the main engine still calls `cudaDeviceEnablePeerAccess` at `q4e.cu:2101` and
  can still fault the driver.

### 3. RUNBOOK hardening (suggested, not applied)

- Add a prerequisite check that `/proc/cmdline` contains `iommu=pt`, or require
  `Q4E_XCHG=host` in step 2.
- In step 7, replace/augment the `/v1/models` check with a real completion request or a grep
  for `failed to load` / `invalid device` in `docker logs llama-cuda`.

## Relevant files

- `tests/scream-q4e-trial/RUNBOOK.md` (step 2 launch, step 7 restore check)
- `tests/scream-q4e-trial/Scream-P100/run.sh` (execs Strata `serve/server.py`; no fault itself)
- `tests/scream-q4e-trial/Scream-P100/engine-q4e/src/q4e.cu` (`p2p_probe`, `p2p_check`, `Q4E_XCHG` handling)
- `tests/scream-q4e-trial/Scream-P100/docs/Q4E.md:496-498`, `README.md:744`
- `/mnt/fast_scratch/scream-q4e-trial/logs/run-20261223-1118.log`, `q4e.log`, `profile.json`
- `llama_router_presets/pyrite.ini`, `inventory/host_vars/pyrite.yml` (unchanged)
