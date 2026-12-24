# scream-q4e: Scream-P100's q4e engine + Strata v0.2.9 server + strata-vision picture encoder.
#
# Pinned exactly to the validated 2026-12-23 pyrite trial
# (tests/scream-q4e-trial/README.md, RUNBOOK.md, DEPLOY.md):
#   Scream-P100  a12ca01790c3176618a7e6858b3c08edcbede786   (build context: src/scream-p100)
#   Strata       c62d5e3a15b40ea51c96aae9e8d36928965f53ab = v0.2.9 (build context: src/strata)
#   llama.cpp    3cf03257f219afbe7334045ff7c6a06ac68c627d   (build context: src/llama;
#                the picture encoder's ggml + gguf-py, the same commit setup.sh fetches)
#
# Model weights are NOT in this image: the playbook bind-mounts
# {{ host_models_dir }}/UD-Q4_K_XL -> /models and the tokenizer -> /tokenizer.
# profile.json is templated at deploy time by the playbook and mounted in /data.
#
# Build (the playbook does this; manual equivalent):
#   docker build -f Dockerfile -t scream-q4e:a12ca01 <build-context-with-src/>
# First build ~20-40 min (cuda devel pull + one 6-10 min single-TU nvcc compile).

FROM nvidia/cuda:12.8.0-devel-ubuntu24.04 AS builder
ARG JOBS=6
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build \
        build-essential g++-13 gcc-13 \
        python3 python3-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY src/scream-p100/ /build/scream/
COPY src/strata/      /build/strata/
COPY src/llama/       /build/llama/

# Qwen4-35B-A3B "teach-in" (Scream-P100/setup.sh, --model qwen4_35b): patches Strata's server
# (Qwen4 chat template/effort/parser/logit_bias/batch wait) and tools/vision/gguf_meta.h
# (qwen4 -> qwen35 pre-tokenizer). MUST run before building strata-vision; without it the
# encoder dies with "unknown pre-tokenizer type: 'qwen4'".
RUN python3 /build/scream/engine-q35/serve_qwen4.py /build/strata

# q4e engine: nvcc 12.8 + g++-13 (toolchain.sh picks by toolkit version, same as the
# validated host build), BENCH off (no bench binary in prod). python3 is present so the
# P100 sassfix pass runs exactly as it did in the trial.
ENV PATH=/usr/local/cuda-12.8/bin:$PATH
RUN cd /build/scream && HOSTCXX=g++-13 bash engine-q4e/build.sh

# strata-vision picture encoder: CUDA arch 60 (P100). Native build on CPUs without AVX2
# (STRATA_PORTABLE=OFF) — the same rule setup.sh applies; the validated trial was built
# with it on pyrite's non-AVX2 CPU.
RUN set -eux; \
    args="-DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/build/llama -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"; \
    if ! grep -qw avx2 /proc/cpuinfo; then args="$args -DSTRATA_PORTABLE=OFF"; fi; \
    cmake -S /build/strata/tools/vision -B /build/vision $args; \
    cmake --build /build/vision --target strata-vision -j ${JOBS}

# Strata server virtualenv, pinned to the validated trial's set (python 3.12, stdlib
# HTTP server — no web framework).
RUN python3 -m venv /build/strata/.venv && \
    /build/strata/.venv/bin/pip install --no-cache-dir \
        requests==2.34.2 numpy==2.5.3 pillow==12.3.0 Jinja2==3.1.6 psutil==7.2.2 \
        PyYAML==6.0.3 regex==2026.9.10 tqdm==4.70.1 truststore==0.10.5

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
# python3: run.sh parses the profile; numactl: run.sh interleaves host memory over both
# NUMA nodes on two-socket boards (SCREAM_NUMA, docs/Q4E.md). libgomp1 for the engine.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 numactl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# The Scream-P100 repo keeps the trial-validated layout: run.sh, engine-q4e/build/q4e,
# engine/data/draft_vocab_sl.bin.
COPY --from=builder /build/scream /opt/scream
# Strata server + its venv, with the built picture encoder in the expected place.
COPY --from=builder /build/strata /opt/strata
COPY --from=builder /build/vision /opt/strata/build-vision
RUN mkdir -p /data/logs
# /data is a host bind mount (playbook): profile.json + logs/.
# --strata points at the in-image server; port/host fixed to the llm-network convention
# (litellm reaches the container by name; no published host ports).
CMD ["bash", "/opt/scream/run.sh", "/data", "--strata", "/opt/strata", "--port", "8080", "--host", "0.0.0.0"]
