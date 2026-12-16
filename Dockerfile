# syntax=docker/dockerfile:1
ARG ROCM_BASE=rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0@sha256:e0ea9a10b729573ea8598bdc073bda0ea382fe1037eec7c0761b6fa7f46baaf4
ARG TITANRL_RUNTIME_IMAGE=${ROCM_BASE}

FROM ubuntu:24.04 AS source
ARG TORCHTITAN_REF=ee84f0de7d1695b6230baaff6cc0b0b0346e27db
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
RUN git init --quiet /opt/torchtitan \
    && git -C /opt/torchtitan fetch --quiet --depth 1 https://github.com/rishisinhanj/torchtitan.git "${TORCHTITAN_REF}" \
    && git -C /opt/torchtitan checkout --quiet --detach FETCH_HEAD \
    && test "$(git -C /opt/torchtitan rev-parse HEAD)" = "${TORCHTITAN_REF}"

FROM ${ROCM_BASE} AS rocm-runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root
ARG TORCH=2.16.0.dev20261107+rocm10.1
ARG TRITON=3.9.0+gitb7ddcf86
ARG TORCHVISION=0.30.0.dev20261107+rocm10.1
ARG VLLM_VERSION=0.30.0.dev0+g9f03b510c
ARG VLLM_COMMIT=9f03b510c33575fe40c320b2d266a289e8a4b83a
ARG MONARCH_REF=v0.8.0
ARG TORCHSTORE_REF=804ae438c959dc6ae86fa749d2a7e0357d8d6509
ARG ATTN_GYM_REF=755691f3fe5da772a6e4023ea08bbb4db8173b49
ARG TORCH_REMAT_REF=6c05e8d8d6895a60dcc02674af0774b28155b5af
ARG TORCH_CHECKPOINTING_REF=5c45dc320441d62feb319ed752cdab982bef843c
ARG BATCH_INVARIANT_OPS_REF=f22b1fbe534b1fe045080f44a970a441caaf3c4f
ARG BUILD_JOBS=16

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake curl git \
       ibverbs-utils iproute2 libclang-dev libnl-3-dev libnl-route-3-dev libudev-dev \
       ninja-build numactl patch pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal \
    && curl -fsSL -o /tmp/protoc.zip https://github.com/protocolbuffers/protobuf/releases/download/v29.4/protoc-29.4-linux-x86_64.zip \
    && mkdir -p /opt/protoc \
    && python3 -m zipfile -e /tmp/protoc.zip /opt/protoc \
    && chmod +x /opt/protoc/bin/protoc \
    && rm -f /tmp/protoc.zip
ENV PATH=/root/.cargo/bin:/opt/protoc/bin:/opt/python/lib/python3.14/site-packages/_rocm_sdk_devel/bin:/opt/python/lib/python3.14/site-packages/_rocm_sdk_devel/lib/llvm/bin:/opt/python/lib/python3.14/site-packages/_rocm_sdk_core/bin:${PATH}

RUN mapfile -t device_wheels < <(python3 -m pip list --format=freeze | sed -nE 's/^(amd-torch(vision)?-device-[a-z0-9-]+)==.*/\1/p') \
    && python3 -m pip uninstall -y torch torchvision torchaudio triton triton-rocm amd-aiter vllm "${device_wheels[@]}" \
    && python3 -m pip install --no-cache-dir --pre \
       --index-url https://download.pytorch.org/whl/nightly/rocm10.1 \
       --extra-index-url https://pypi.org/simple \
       "torch==${TORCH}" "triton-rocm==${TRITON}" "torchvision==${TORCHVISION}" \
    && printf '%s\n' "torch==${TORCH}" "triton-rocm==${TRITON}" "torchvision==${TORCHVISION}" > /etc/lab-pip-constraints.txt \
    && python3 -c "import torch, torchvision; assert torch.__version__ == '${TORCH}' and torch.version.hip, (torch.__version__, torch.version.hip)"
ENV PIP_CONSTRAINT=/etc/lab-pip-constraints.txt
ENV KINETO_CONFIG=

# Keep SDK paths available when the nightly wheel uses the packaged ROCm SDK.
ENV LD_LIBRARY_PATH=/opt/python/lib/python3.14/site-packages/_rocm_sdk_core/lib/host-math/lib:/opt/python/lib/python3.14/site-packages/_rocm_sdk_devel/lib:/opt/python/lib/python3.14/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib:/opt/python/lib/python3.14/site-packages/_rocm_sdk_core/lib:/opt/python/lib/python3.14/site-packages/_rocm_sdk_core/lib/rocm_sysdeps/lib:/opt/rocm/lib:/opt/rocm/lib64
RUN python3 -c "import pathlib, sysconfig; p = pathlib.Path(sysconfig.get_paths()['purelib']); sdk = p / '_rocm_sdk_core/share/amd_smi'; (p / 'rocm_sdk_amdsmi.pth').write_text(str(sdk) + '\n') if (sdk / 'amdsmi').is_dir() else None"

COPY <<'PY' /tmp/lab-missing-requirements.py
import importlib.metadata as metadata
import sys

from packaging.requirements import Requirement

with open(sys.argv[1]) as source:
    for line in source:
        entry = line.split("#", 1)[0].strip()
        if not entry or entry.startswith("-"):
            continue
        requirement = Requirement(entry)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            print(requirement)
        else:
            if not requirement.specifier.contains(version, prereleases=True):
                print(requirement)
PY

RUN python3 -m pip install --no-cache-dir setuptools-rust 'setuptools-scm>=8' \
    && git init --quiet /opt/build-vllm \
    && git -C /opt/build-vllm fetch --quiet --depth 1 https://github.com/vllm-project/vllm.git "${VLLM_COMMIT}" \
    && git -C /opt/build-vllm checkout --quiet --detach FETCH_HEAD \
    && cd /opt/build-vllm \
    && python3 use_existing_torch.py \
    && python3 -c "from pathlib import Path; p = Path('vllm/env_override.py'); s = p.read_text(); old = '\n_maybe_promote_torch_symbols_for_rocm()\n'; assert s.count(old) == 1; p.write_text(s.replace(old, '\n'))" \
    && touch vllm/vllm-rs \
    && SETUPTOOLS_SCM_PRETEND_VERSION="${VLLM_VERSION}" PYTORCH_ROCM_ARCH=gfx950 \
       VLLM_TARGET_DEVICE=rocm MAX_JOBS="${BUILD_JOBS}" \
       python3 -m pip install --no-cache-dir --no-build-isolation --no-deps . \
    && python3 /tmp/lab-missing-requirements.py requirements/common.txt > /tmp/vllm-requirements.txt \
    && python3 -m pip install --no-cache-dir -r /tmp/vllm-requirements.txt \
    && cd / \
    && rm -rf /opt/build-vllm /tmp/vllm-requirements.txt /tmp/lab-missing-requirements.py \
    && rm -f "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/vllm/vllm-rs" \
    && python3 -c "import torch, vllm._C; assert torch.__version__ == '${TORCH}', torch.__version__"

RUN git clone --quiet --filter=blob:none --branch "${MONARCH_REF}" https://github.com/meta-pytorch/monarch.git /opt/build-monarch \
    && cd /opt/build-monarch \
    && git submodule update --init --recursive \
    && export MONARCH_GPU_PLATFORM=rocm PYTORCH_ROCM_ARCH=gfx950 PROTOC=/opt/protoc/bin/protoc \
    && export LIBCLANG_PATH="$(dirname "$(find /usr/lib -path '*/llvm-*/lib/libclang.so*' | sort -V | tail -1)")" \
    && python3 -m pip install --no-cache-dir -r build-requirements.txt \
    && python3 -m pip wheel --no-deps --no-build-isolation -w /tmp/lab-wheels . \
    && python3 -m pip install --no-cache-dir /tmp/lab-wheels/torchmonarch-*.whl \
    && cd / \
    && rm -rf /opt/build-monarch /tmp/lab-wheels

RUN python3 -m pip install --no-cache-dir \
       'grain==0.2.18' 'datasets>=5.2.0' 'pyarrow<26' tensorboard wandb \
       'tokenizers>=0.15.0' 'renderers==0.1.12' 'httpx==0.28.1' safetensors einops pillow \
       'spmd_types==0.3.1' opentelemetry-sdk opentelemetry-exporter-otlp-proto-http \
       pygtrie portpicker pyre-extensions tabulate clusterscope 'flask>=2.0' packaging \
    && python3 -m pip install --no-cache-dir --no-deps \
       "attn-gym @ git+https://github.com/meta-pytorch/attention-gym.git@${ATTN_GYM_REF}" \
       "torch_remat @ git+https://github.com/meta-pytorch/remat.git@${TORCH_REMAT_REF}" \
       "torch_checkpointing @ git+https://github.com/meta-pytorch/torch_checkpointing.git@${TORCH_CHECKPOINTING_REF}" \
       "torchstore @ git+https://github.com/meta-pytorch/torchstore.git@${TORCHSTORE_REF}" \
       "batch_invariant_ops @ git+https://github.com/thinking-machines-lab/batch_invariant_ops.git@${BATCH_INVARIANT_OPS_REF}" \
    && python3 -c "import torch, vllm._C, monarch.rdma, torchstore, attn_gym, torch_remat, torch_checkpointing; assert torch.__version__ == '${TORCH}', torch.__version__" \
    && ! python3 -m pip show --quiet triton

FROM ${TITANRL_RUNTIME_IMAGE} AS prepared
USER root
# Also remove any old checkout supplied by the runtime image.
RUN rm -rf /opt/torchtitan
COPY --from=source /opt/torchtitan /opt/torchtitan
WORKDIR /workspace
COPY . /workspace
ENV LAB_MODELS=/models LAB_RUNS=/runs \
    PYTHONPATH=/workspace:/opt/torchtitan:/opt/rocm/share/amd_smi \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python3 tools/patch_rocm.py /opt/torchtitan \
    && python3 -m pip install --no-cache-dir \
       'renderers==0.1.12' 'jupyterlab==4.7.0' 'ipykernel==7.4.0' \
       'nbclient==0.11.0' 'nbformat==5.11.1' 'matplotlib==3.11.2' \
    && python3 -c "import torch, vllm._C, monarch.rdma, torchstore; import lab.recipe; assert torch.version.hip, torch.__version__"
ENTRYPOINT []
CMD ["jupyter", "lab", "--ServerApp.ip=127.0.0.1", "--ServerApp.root_dir=/workspace", "--no-browser", "--allow-root"]

FROM rocm-runtime AS standalone
# The public base points its venv at a uv interpreter inside /root. Relocate
# just that interpreter so a host UID can run it without access to /root.
RUN prefix="$(python3 -c 'import sys; print(sys.base_prefix)')" \
    && case "$prefix" in /root/*) \
         cp -a "$prefix" /opt/lab-cpython \
         && ln -sfn "/opt/lab-cpython/bin/$(basename "$(readlink -f /opt/python/bin/python)")" /opt/python/bin/python \
         && sed -i 's|^home = .*|home = /opt/lab-cpython/bin|' /opt/python/pyvenv.cfg ;; \
       esac
RUN rm -rf /opt/torchtitan
COPY --from=source /opt/torchtitan /opt/torchtitan
WORKDIR /workspace
COPY . /workspace
ENV LAB_MODELS=/models LAB_RUNS=/runs \
    PYTHONPATH=/workspace:/opt/torchtitan:/opt/rocm/share/amd_smi \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python3 tools/patch_rocm.py /opt/torchtitan \
    && python3 -m pip install --no-cache-dir \
       'renderers==0.1.12' 'jupyterlab==4.7.0' 'ipykernel==7.4.0' \
       'nbclient==0.11.0' 'nbformat==5.11.1' 'matplotlib==3.11.2' \
    && python3 -c "import torch, vllm._C, monarch.rdma, torchstore; import lab.recipe; assert torch.version.hip, torch.__version__" \
    && ! python3 -m pip show --quiet triton
USER 65534:65534
RUN HOME=/tmp python3 -c "import sys, torch, jupyterlab; assert sys.prefix == '/opt/python' and torch.version.hip"
USER root
ENTRYPOINT []
CMD ["jupyter", "lab", "--ServerApp.ip=127.0.0.1", "--ServerApp.root_dir=/workspace", "--no-browser", "--allow-root"]
