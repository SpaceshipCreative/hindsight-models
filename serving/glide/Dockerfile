FROM vllm/vllm-openai:v0.32.0

LABEL org.opencontainers.image.title="AMMiE-2B-Inference-Engine"
LABEL org.opencontainers.image.description="FastGlide custom Triton and CUDA serving container for AMMiE-2B (BF16, FP8, and NVFP4 QAD)"
LABEL org.opencontainers.image.source="https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine"

# Install flash-linear-attention + fla-core so AMMiE-2B GatedDeltaNet layers use fast GPU FLA/Triton kernels
RUN python3 -m pip install --no-cache-dir --no-deps fla-core==0.5.2 flash-linear-attention==0.5.2 \
    && python3 -c "import fla; from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; import torch; print(\"FLA OK:\", chunk_gated_delta_rule, \"CUDA:\", torch.version.cuda)"

# causal-conv1d from source for the target GPU arch (default sm_120 Blackwell; override via CUDA_ARCH_LIST)
ARG CUDA_ARCH_LIST="12.0;12.0+ptx"
RUN apt-get update && apt-get install -y --no-install-recommends git ninja-build build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir ninja packaging setuptools wheel \
    && git clone -q --depth 1 https://github.com/Dao-AILab/causal-conv1d.git /tmp/causal-conv1d \
    && python3 - <<'PY'
import pathlib
p = pathlib.Path("/tmp/causal-conv1d/setup.py")
s = p.read_text()
if "arch=compute_120,code=sm_120" not in s:
    s = s.replace('cc_flag.append("arch=compute_90,code=sm_90")',
                  'cc_flag.append("arch=compute_90,code=sm_90")\n            cc_flag.append("-gencode")\n            cc_flag.append("arch=compute_120,code=sm_120")', 1)
p.write_text(s)
assert "arch=compute_120,code=sm_120" in p.read_text(), "sm_120 gencode missing from setup.py"
print("setup.py gencode includes sm_120")
PY
RUN cd /tmp/causal-conv1d && TORCH_CUDA_ARCH_LIST="${CUDA_ARCH_LIST}" FORCE_CUDA=1 \
      python3 -m pip install --no-cache-dir --no-build-isolation --no-deps --no-binary causal-conv1d -v . \
    && python3 -c "import causal_conv1d; print(\"causal_conv1d\", causal_conv1d.__version__)" \
    && rm -rf /tmp/causal-conv1d

# Bake fast_glide fused Triton + native CUDA FP4/FP8 kernels into the container (opt-in via GLIDE_FAST_KERNELS=1).
COPY fast_glide /opt/fast_glide
COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod +x /opt/entrypoint.sh

# Optional per-process VRAM cap (CUDA_MEMORY_FRACTION) + opt-in fast_glide hook (GLIDE_FAST_KERNELS=1).
# Installed as a .pth hook in dist-packages so Ubuntu's /usr/lib/python3.12/sitecustomize.py never shadows it.
RUN cat <<'PY' > /opt/fast_glide_autoload.py
import os, sys

def _init():
    _frac = os.environ.get("CUDA_MEMORY_FRACTION")
    if _frac:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(float(_frac), 0)
        except Exception:
            pass
    if os.environ.get("GLIDE_FAST_KERNELS", "0") in ("1", "true", "TRUE", "yes"):
        for _p in ("/opt", os.environ.get("GLIDE_MODEL", "/model")):
            if _p and _p not in sys.path:
                sys.path.insert(0, _p)
        try:
            from fast_glide.hook import install_glide_hook
            install_glide_hook()
        except Exception:
            pass

_init()
PY
RUN echo 'import sys; sys.path.insert(0, "/opt") if "/opt" not in sys.path else None; import fast_glide_autoload' > /usr/local/lib/python3.12/dist-packages/fast_glide_autoload.pth

ENV PYTHONPATH=/opt
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV TRITON_CACHE_DIR=/opt/triton-cache
ENV PORT=8001

# Quantization selector and paths (BF16, FP8, NVFP4 QAD)
ENV AMMIE_QUANT=bf16
ENV AMMIE_BF16_PATH=/models/AMMiE-2B
ENV AMMIE_FP8_PATH=/models/AMMiE-2B-FP8
ENV AMMIE_NVFP4_QAD_PATH=/models/AMMiE-2B-NVFP4-QAD

ENV GLIDE_MODEL_NAME=ammie-2b
ENV GLIDE_FAST_KERNELS=1
ENV GLIDE_FAST_ARCH=auto
ENV GLIDE_MAX_BATCH=16
ENV GLIDE_TOKEN_BUDGET=16384

EXPOSE 8001
ENTRYPOINT ["/opt/entrypoint.sh"]
