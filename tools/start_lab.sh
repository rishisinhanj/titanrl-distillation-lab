#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: tools/start_lab.sh [start|preflight|download-models]

LAB_IMAGE          Local lab image (default: titanrl-distillation-lab:latest)
LAB_MODELS_HOST    Models directory on the Linux host (default: ./models)
LAB_RUNS_HOST      Writable run directory on the Linux host (default: ./runs)
LAB_NIC            Linux network interface (default: auto-detect)
LAB_PORT           Local JupyterLab port (default: 8888)
HELP
}

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

action="${1:-start}"
if [[ "$action" == "-h" || "$action" == "--help" ]]; then
    usage
    exit 0
fi
if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi
case "$action" in
    start|preflight|download-models) ;;
    *) usage >&2; exit 2 ;;
esac

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
image="${LAB_IMAGE:-titanrl-distillation-lab:latest}"
models="${LAB_MODELS_HOST:-$workspace/models}"
runs="${LAB_RUNS_HOST:-$workspace/runs}"
command -v docker >/dev/null || die "Docker is required on the lab host."
mkdir -p -- "$models" "$runs/.home"
models="$(cd -- "$models" && pwd -P)"
runs="$(cd -- "$runs" && pwd -P)"

common=(
    --rm --init
    --user="$(id -u):$(id -g)"
    --mount "type=bind,src=$workspace,dst=/workspace"
    --mount "type=bind,src=$runs,dst=/runs"
    --env HOME=/runs/.home
    --env HF_HOME=/runs/.home/huggingface
    --env LAB_MODELS=/models --env LAB_RUNS=/runs
    --env PYTHONPATH=/workspace:/opt/torchtitan:/opt/rocm/share/amd_smi
)
if [[ "$action" == "download-models" ]]; then
    exec docker run "${common[@]}" --mount "type=bind,src=$models,dst=/models" \
        --entrypoint python3 "$image" tools/download_models.py
fi

[[ -e /dev/kfd && -d /dev/dri ]] || die "The host needs /dev/kfd and /dev/dri for the AMD GPU runtime."
for model in Qwen3-1.7B Qwen3-8B; do
    [[ -s "$models/$model/model.safetensors.index.json" && -s "$models/$model/tokenizer.json" ]] \
        || die "Missing weights or tokenizer for $model. Run tools/start_lab.sh download-models first."
done

nic="${LAB_NIC:-}"
if [[ -z "$nic" ]]; then
    command -v ip >/dev/null || die "Install iproute2 on the host or set LAB_NIC."
    nic="$(ip -4 route show default | awk 'NR == 1 {for (i = 1; i < NF; i++) if ($i == "dev") print $(i+1)}')"
    if [[ -z "$nic" ]]; then
        nic="$(ip -o -4 addr show up scope global | awk 'NR == 1 {print $2}')"
        nic="${nic%%@*}"
    fi
fi
[[ -n "$nic" && "$nic" != "lo" && -d "/sys/class/net/$nic" ]] \
    || die "Could not identify a usable network interface. Set LAB_NIC to the host interface."

# Give the caller's container user the actual host GPU device groups.
gpu_groups=()
mapfile -t group_ids < <(find /dev/dri -maxdepth 1 -type c -printf '%G\n'; stat -c '%g' /dev/kfd)
if [[ ${#group_ids[@]} -gt 0 ]]; then
    while IFS= read -r group; do
        gpu_groups+=(--group-add "$group")
    done < <(printf '%s\n' "${group_ids[@]}" | sort -u)
fi
training=(
    --mount "type=bind,src=$models,dst=/models,readonly"
    --network host
    --device /dev/kfd --device /dev/dri
    --cap-add IPC_LOCK
    --ulimit memlock=-1:-1
    --ulimit nofile=1048576:1048576
    --shm-size 256g
    "${gpu_groups[@]}"
    --env "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-$nic}"
    --env "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$nic}"
    --env HF_HUB_OFFLINE=1
    --env TRANSFORMERS_OFFLINE=1
)
if [[ "$action" == "preflight" ]]; then
    exec docker run "${common[@]}" "${training[@]}" --entrypoint python3 "$image" -c '
import os
from pathlib import Path

import torch
import torchstore
import vllm._C

from lab.recipe import grpo, opd
from tools.download_models import verify_files
from transformers import AutoTokenizer

models = Path(os.environ["LAB_MODELS"])
student, teacher = (models / name for name in ("Qwen3-1.7B", "Qwen3-8B"))
for checkpoint in (student, teacher):
    verify_files(checkpoint)
assert torch.version.hip and torch.cuda.device_count() >= 8, (torch.version.hip, torch.cuda.device_count())
tokenizers = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (student, teacher)]
assert tokenizers[0].get_vocab() == tokenizers[1].get_vocab(), "Student and teacher tokenizer vocabularies differ"
grpo()
opd()
print(f"ROCm {torch.version.hip}; {torch.cuda.device_count()} visible GPUs; both models and recipes are ready.")
'
fi

port="${LAB_PORT:-8888}"
[[ "$port" =~ ^[0-9]{1,5}$ ]] && ((10#$port >= 1 && 10#$port <= 65535)) \
    || die "LAB_PORT must be a port number from 1 through 65535."
printf 'Starting JupyterLab on 127.0.0.1:%s using %s. Use the token printed below.\n' "$port" "$nic"
exec docker run "${common[@]}" "${training[@]}" --entrypoint jupyter "$image" lab \
    --ServerApp.ip=127.0.0.1 --ServerApp.root_dir=/workspace \
    "--ServerApp.port=$port" --ServerApp.port_retries=0 --no-browser --allow-root
