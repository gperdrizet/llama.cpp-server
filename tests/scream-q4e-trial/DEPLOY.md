# DEPLOY.md — containerized q4e (Scream-P100) in the ansible stack

Status: **implemented and staged on pyrite 2026-12-23** (image built, safe converge clean,
`scream-q4e` created-not-started, litellm config on disk). Switch is owner-run — see §9.
Supersedes the manual RUNBOOK for production service; the trial evidence (README.md status
log, results/) is what this design is based on.

## Implementation log

- 2026-12-23: wired as planned. New: `containers/scream-q4e/Dockerfile` (two-stage pinned
  build: nvcc 12.8 + g++-13, sassfix on, venv pinned to the trial's set; model/tokenizer
  out of the image), `templates/scream_profile.json.j2` (validated trial profile with
  container paths, `Q4E_XCHG: host` mandatory), playbook SCREAM section (pinned clones,
  build-on-missing-tag, tokenizer install, profile template, iommu preflight, container
  with the llama-cuda exclusion via `inference_engine`, real-completion verification),
  `inference_engine`/`scream_*` flags + `Qwen4-35B-A3B` litellm entry in
  `inventory/host_vars/pyrite.yml`.
- 2026-12-23: image `scream-q4e:a12ca01` built from pinned sources and verified
  (both binaries present with zero missing libs — vision's `libcuda.so.1` is the driver
  stub injected at runtime, confirmed resolved with `--gpus all` on the host; venv
  imports ok, numpy 2.5.3; both P100s visible from the image);
  first converge runs with `inference_engine: llama` (scream deployed, stopped — zero
  behavior change) after `sudo mkdir -p /opt/scream && sudo chown siderealyear:siderealyear /opt/scream`.
- 2026-12-23: no-change dry run (`--check`) with `inference_engine: llama`: all existing
  tasks `ok` (llama-cuda, network, presets, chat template); litellm config diff = the one
  new `Qwen4-35B-A3B` entry only (router will recreate, by design); first-run changes are
  the new `/opt/scream` files + the scream-q4e container **created, not started** (verified
  `state: stopped` semantics with a probe container). Two real bugs caught and fixed by
  the dry run: task names containing `: ` broke YAML parsing, and the builder image was
  missing `git` (engine toolchain.sh hard-requires it).

Decision owner: gateway-owner. Implementation touches the ansible repo only (new files +
small edits to `playbooks/deploy_llm_stack.yml` and `inventory/host_vars/pyrite.yml`).

## 0. What we are deploying

- **Engine:** Scream-P100 `q4e`, pinned commit `a12ca01790c3176618a7e6858b3c08edcbede786`
  (2026-12-23, MIT). Engine binary + Strata server (pinned `v0.2.9` = `c62d5e3a`) +
  strata-vision + draft vocab all live **inside the image**.
- **Model:** NOT in the image. `Qwen4-35B-A3B-UD-Q4_K_XL` (2 × GGUF shards + mmproj) is
  bind-mounted from `host_models_dir/UD-Q4_K_XL` (SHA-verified on pyrite, see README).
  Tokenizer dir bind-mounted too (it is model-specific, a few MB).
- **Model served:** `Qwen4-35B-A3B` (35B-A3B MoE) — a *different model* from the
  llama-cuda Qwen3.8-27B. Switching engines is also switching models; the name in litellm
  / the openclaw catalog makes that explicit rather than hiding it behind the same label.

## 1. Trial evidence this design relies on (2026-12-23)

- Full bench suite at `Q4E_XCHG=host`: fresh 150.33 / edit_py 312.75 / edit_md 331.05 /
  long_read 2188.9 / long_write 133.5 tok/s vs their published qwen4_35b_q4e
  152.65 / 291.15 / 302.95 / 1730.9 / 127.3 (published at **125 W a card**; pyrite runs at
  stock **250 W = card max** — the power axis is closed, no higher setting exists).
- concurrent4: 4 × 256 tokens, 55–71 tok/s per conversation, ~222 aggregate.
- Engine load: **196.9 s** with warm page cache. VRAM ~31 GB of 32 GB total, ~40 GiB
  page-locked host RAM, 467 MB headroom on the cards.
- **VRAM exclusion is a hard constraint:** llama-cuda holds ~28 GB, q4e wants ~31 GB of the
  same 32 GB. **The two containers cannot run at the same time.** The playbook enforces this.
- P2P: pyrite's two P100s are PHB (no direct path) and the kernel has no `iommu=pt`, so
  peer DMA is broken (Xid 31/154, see `results/2026-12-23-q4e-p2p-iommu-cuda-failure.md`).
  `Q4E_XCHG=host` is **mandatory** in the container profile until (unless ever) `iommu=pt`
  is booted. Cost measured: ~0–5% (we beat their reference anyway).
- Strata's HTTP server accepts `--host 0.0.0.0 --port 8080` (`run.sh` flags verified), so
  the container can sit on `llm-network` exactly like llama-cuda. The `model` field of the
  OpenAI request is not strictly validated (smoke test passed with `qwen4` while the
  profile's model_name is `qwen4-35b-a3b-ud-q4_k_xl`), so the litellm label is free.

## 2. Image: `scream-q4e:<scream-sha>`

New dir in the repo: `containers/scream-q4e/` with `Dockerfile` + `build-context` notes.

Multi-stage:
- **builder** — `nvidia/cuda:12.8-devel` + g++-13 (matches the host toolchain that built the
  trial engine). Clones Scream-P100 at the pinned commit, builds `engine-q4e`
  (`BENCH=0` for the prod image — no bench binary), clones Strata at `v0.2.9`/`c62d5e3a`
  and builds strata-vision. One-time ~20–30 min + a multi-GB devel image pull.
- **runtime** — `nvidia/cuda:12.8-runtime` (or base) + `python3` for the Strata server.
  Copies: `q4e` binary, Strata tree (server.py, run.sh), strata-vision,
  `engine/data/draft_vocab_sl.bin`. Install dir `/opt/scream`.
- The profile is **not** baked in — it is templated at deploy time (section 3) so the same
  image works when the model dir or context settings change.

Tag = the Scream-P100 pinned commit short hash (`scream-q4e:a12ca01`). The playbook builds
only when the pin changes and the tag is absent (image existence check first).

## 3. Playbook changes (`playbooks/deploy_llm_stack.yml`)

Gated by new host_vars flags (below). New tasks:

1. **Fetch pinned source** — `git clone` Scream-P100 + Strata at the pinned commits into
   `/opt/scream/src` (build context), verify HEAD SHA, re-run only when the pin changes
   (same "repo is the single source of truth" pattern as the rest of the stack). The
   existing trial clone is never touched.
2. **Build image** — `community.docker.docker_image` (or `docker build` via shell), tag
   `scream-q4e:{{ scream_pinned_commit | truncate(7, true, '') }}`, skip when present.
3. **Template the profile** — `templates/scream_profile.json.j2` → `/opt/scream/profile.json`:
   container paths (`exe: /opt/scream/engine/q4e`, tokenizer/model under `/models`),
   `--max-context 786432`, slots `Q4E_SLOT_CTX=32768,8192`, the trial's full `env` block
   **plus `Q4E_XCHG: host` (mandatory — see §1)**, log dir under `/data/logs`.
4. **`docker_container scream-q4e`** —
   - `state: "{{ 'started' if inference_engine == 'scream' else 'stopped' }}"`
   - `networks: [llm-network]`, **no published ports** (litellm reaches it by container
     name, same as llama-cuda)
   - `device_requests: nvidia count -1` (both P100s; the toolkit is already installed —
     llama-cuda uses the same)
   - `ulimits: memlock:-1, as:-1` (**required**: q4e page-locks ~40 GiB), `shm_size: 2GB`,
     `ipc_mode: host`
   - `volumes: {{ host_models_dir }}/UD-Q4_K_XL → /models` (ro), tokenizer dir →
     `/models/tokenizer` (ro), a small host dir → `/data` (profile + logs)
   - `command: bash /opt/scream/run.sh /data --port 8080 --host 0.0.0.0`
   - `restart_policy: unless-stopped`
5. **llama-cuda task — the exclusion edit** (the only change to an existing task):
   `state: started` → `state: "{{ 'stopped' if inference_engine == 'scream' else 'started' }}"`.
   Both containers stay deployed; only one runs. This is what makes switching a
   config-flip + playbook run.
6. **Pre-flight assert** — `iommu=pt` in `/proc/cmdline`? If PRESENT, log a warning that
   the `Q4E_XCHG` default may be revisable (do not auto-change it). If ABSENT, `Q4E_XCHG=host`
   stays mandatory. (Carries the RUNBOOK tripwire into the stack.)
7. **Post-start verification** — wait for `http://scream-q4e:8080/health` (from a
   litellm-network probe) **and** a real `POST /v1/chat/completions` completion. The
   2026-12-23 incident proved shallow checks return green with a dead driver; the playbook
   verifies the way the RUNBOOK's hardened step 7 does.

## 4. Routing: litellm + openclaw

- `templates/litellm_config.json.j2` needs **no structural change** — it already loops over
  `managed_models`. Add one entry in `inventory/host_vars/pyrite.yml`:
  ```yaml
  - { name: "Qwen4-35B-A3B", url: "http://scream-q4e:8080/v1" }
  ```
  With the container stopped, litellm health-checks it as down; with `num_retries: 0` /
  `cooldown_time: 0` (already set) requests fail fast instead of hanging. No other model is
  affected.
- openclaw: add the model to `models.providers.promptly.models` in `openclaw.json` (hot-
  applied per the gateway hot-reload docs — no restart). It can be added **before** the
  container exists; it just 5xxs until the engine is up.
- **The switch, end to end:**
  1. Owner: `inference_engine: scream` in `host_vars/pyrite.yml`, run the playbook
     (llama-cuda stops, image build skipped, profile templated, scream-q4e starts —
     ~4 min: 197 s engine load + stop/start overhead).
  2. Owner (or agent with the hot-apply): point the gateway default model at
     `promptly/Qwen4-35B-A3B`.
  Reverse for the other direction. Expected Qwen-down window per switch: ~4–5 min.

## 5. host_vars additions (`inventory/host_vars/pyrite.yml`)

```yaml
scream_enabled: true            # build/deploy the scream-q4e container at all
inference_engine: llama         # llama | scream — which container may hold the GPUs
scream_pinned_commit: a12ca01790c3176618a7e6858b3c08edcbede786
strata_pinned_commit: c62d5e3a15b40ea51c96aae9e8d36928965f53ab
scream_max_context: 786432
scream_q4e_xchg: host           # mandatory while no iommu=pt; do not change casually
```

## 6. Interactions & risks (checked, not assumed)

- **Nightly optuna bench** (23:30 user timer): it stops `llama-cuda` to bench. If
  `inference_engine: scream` is active at night, llama-cuda is already stopped — the
  bench's "production not running" skip condition should catch it (verify the skip logic
  on the first scream-active night; the bench log records skips, not errors).
- **Xid 154 / driver poisoning** (the 2026-12-23 incident): inside a container it is the
  *same* host-level failure. `Q4E_XCHG=host` in the profile is the guard; the playbook
  pre-flight warns on any `iommu=pt` state change. A container restart does **not** clear
  Xid 154 — only a host reboot does.
- **Power:** the engine never changes power limits (their README guarantees it); cards
  stay at their 250 W stock limit. `Q4E_READ_POWER` is not set (it would raise limits and
  needs sudo — and 250 W is already the max).
- **RAM:** q4e page-locks ~40 GiB of pyrite's 251 GB; memlock ulimit is unlimited in the
  container spec (same as llama-cuda). No other service is affected at steady state.
- **GPU driver / CUDA:** image is CUDA 12.8 runtime (sm_60 dropped from CUDA 13 — the
  builder/runtime bases are pinned accordingly).
- **Not in scope for v1:** `medium`/`image` bench groups, warm-cache reruns, the 768k
  context stress (the trial's `long` test only hit 38.8k tokens), multi-host rollout
  (pyrite-only for now — it is the only box with the P100 pair).

## 7. Implementation order (on approval)

1. `containers/scream-q4e/Dockerfile` + build on pyrite, verify `scream-q4e:a12ca01`
   loads a model and serves a real completion (manual, llama-cuda down ~10 min).
2. `templates/scream_profile.json.j2` + playbook tasks §3 (1,2,3,4,6,7) behind
   `scream_enabled`.
3. The one-line llama-cuda `state` edit + `managed_models` entry + host_vars flags.
4. Full playbook run with `inference_engine: llama` (no behavior change — scream deployed
   but stopped) — the safe first converge.
5. `inference_engine: scream` switch exercise + openclaw catalog entry + end-to-end
   completion through `:8502`. Document the switch SOP in the homelab docs
   (`docs/services/inference.md`).
6. Commit + push (owner); update README status log; re-run `collect.sh`-style artifact dump.

## 8. Explicit non-goals

- No GRUB/`iommu=pt` change (the trial showed the host-exchange path costs ~0–5% and we
  beat the reference anyway — revisit only if a future run contradicts that).
- No pulling of the trial's Scream-P100 clone; the playbook clones fresh at the pin.
- No model changes: same UD-Q4_K_XL shards, same profile env block as the validated trial.
- No published host ports for scream-q4e (bridge-internal, like llama-cuda).

## 9. Manual engine-switch SOP (owner-run, works with the agent offline)

The playbook does the whole switch in one run: stopping `llama-cuda` and starting
`scream-q4e` are both tasks in `deploy_llm_stack.yml`, and the run only reports success
after the engine reports `loaded=true` **and** completes a real chat request (up to a 15 min
load budget). If the run fails midway, nothing else needs fixing — re-run the same command.

### Switch llama → scream (pyrite, as siderealyear)

```bash
cd ~/llama.cpp
# 1. Flip the active engine
sed -i 's/^inference_engine:.*/inference_engine: scream/' inventory/host_vars/pyrite.yml
# 2. Converge: llama-cuda stops, scream-q4e starts, waits for load + real completion (~4-6 min)
.venv/bin/ansible-playbook -i inventory/hosts.ini playbooks/deploy_llm_stack.yml --limit pyrite
# 3. (ONLY the first time / when litellm config changed) load the new config:
docker restart litellm-router   # ~5 s routing blip
```

> **PENDING AS OF 2026-12-23 18:1x:** step 3 has NOT been run yet. `/opt/litellm/config.json`
> already contains `Qwen4-35B-A3B`, but the running router still serves the old model list.
> Do step 3 once (any time, including during the switch window) or `Qwen4-35B-A3B` will 404
> at `:8502` even while the engine is healthy.

Then in chat: `/model promptly/Qwen4-35B-A3B` (the catalog entry was added to
`openclaw.json` on 2026-12-23; provider-model changes hot-apply, no gateway restart —
backup at `~/.openclaw/openclaw.json.bak-2026-12-23-pre-qwen4`).

### Switch scream → llama (rollback — identical shape)

```bash
cd ~/llama.cpp
sed -i 's/^inference_engine:.*/inference_engine: llama/' inventory/host_vars/pyrite.yml
.venv/bin/ansible-playbook -i inventory/hosts.ini playbooks/deploy_llm_stack.yml --limit pyrite
```

No litellm restart needed for a plain rollback (config is unchanged by the flip); the
catalog entry can stay — it just fails fast while scream is down.

### Watch/verify during or after a switch

```bash
docker ps --format '{{.Names}}\t{{.Status}}'          # exactly one of llama-cuda/scream-q4e Up
less +F /opt/scream/data/logs/q4e.log                 # engine load trace (~197 s warm)
# progress of the converge itself (llama stopped early, scream started later):
curl -s http://localhost:8502/v1/models               # router's view (after its restart)
docker logs --tail 50 llama-cuda                      # why it stopped / shutdown trace
```

### If the converge reports "engine did not report loaded=true within 15 min"

1. `tail -100 /opt/scream/data/logs/q4e.log` — load failure detail.
2. `nvidia-smi` — if you see Xid errors (31/154) or the GPUs in a poisoned state
   (`CUDA_ERROR_UNKNOWN` from any cuda app), the fix is a host **reboot** (container
   restart does NOT clear Xid 154 — see results/2026-12-23-q4e-p2p-iommu-cuda-failure.md).
   `Q4E_XCHG=host` in the profile is what prevents this; never set `Q4E_P2P_PROBE/CHECK=0`.
3. Quick manual start to isolate playbook-vs-engine problems:
   `docker start scream-q4e && tail -f /opt/scream/data/logs/q4e.log`

### Nightly bench note while scream is active

The 23:30 optuna nightly bench stops `llama-cuda` to bench; with scream active llama-cuda
is already stopped and the bench's "production not running" condition should make it skip
(logged, not an error). Verify the skip on the first scream-active night:
`cat ~/llama.cpp/tests/results/llama-server-optuna-bench/nightly/$(date +%F).status.json`.
