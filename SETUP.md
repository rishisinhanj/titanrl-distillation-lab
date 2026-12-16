# Set up the TitanRL Distillation Lab

Prepare the environment and checkpoints before starting the workshop clock. The notebook runs live GRPO and on-policy distillation on one Linux host with eight visible AMD Instinct MI355X GPUs. Its recipe uses two trainer GPUs and four generator GPUs for each arm. Students can use the notebook from their local browser through an SSH tunnel.

## 1. Prepare the host

- Use a Linux MI355X host with the AMD GPU driver, a rootful Docker daemon with host networking, and `iproute2` on the host. The launcher runs the container as your host user. That user needs access to `/dev/kfd` and the GPU render devices.
- Set aside at least 30 GB for the two model snapshots and additional space for run logs and checkpoint exports. The standalone source build needs substantially more disk space for ROCm, dependency sources, and intermediate build layers.
- Open a shell in the lab repository root. Run only one lab training session per allocation.

## 2. Build the lab image

Use the standalone target to build from the public AMD ROCm base. It fetches and builds the pinned PyTorch, vLLM, and Monarch stack, so do this ahead of the session.

```bash
docker build --target standalone -t titanrl-distillation-lab:latest .
```

Builders with limited memory can lower the number of compiler jobs, for example with `--build-arg BUILD_JOBS=8`. The pinned public base is the [AMD rocm/vllm image](https://hub.docker.com/r/rocm/vllm).

If a compatible, previously built TitanRL ROCm runtime is available, use the prepared target. Set `TITANRL_RUNTIME_IMAGE` to its image tag or digest.

```bash
docker build --target prepared \
  --build-arg TITANRL_RUNTIME_IMAGE="$TITANRL_RUNTIME_IMAGE" \
  -t titanrl-distillation-lab:latest .
```

The prepared runtime needs Python, ROCm PyTorch, vLLM and its compiled extensions, Monarch, TorchStore, and the TorchTitan Python dependencies compatible with the lab revision. Both targets install the notebook packages, check the runtime imports, and install [the exact TorchTitan revision](https://github.com/rishisinhanj/torchtitan/commit/ee84f0de7d1695b6230baaff6cc0b0b0346e27db) at `/opt/torchtitan`. They apply the lab ROCm attention selection patch. The recipes use TorchStore for weight synchronization and ordinary tensors for microbatches.

## 3. Download the pinned models once

```bash
tools/start_lab.sh download-models
```

The models are public. The helper downloads the following revisions into `./models` through the built environment, then checks that the index and every weight shard are present. A retry can reuse current partial downloads.

| Role | Checkpoint | Revision |
| --- | --- | --- |
| Student | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Teacher | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | `b968826d9c46dd6066d109eabc6255188de91218` |

To share prepared snapshots or put outputs on a larger drive, export `LAB_MODELS_HOST` and `LAB_RUNS_HOST` with the absolute paths on the server. The container sees them as `/models` and `/runs`. If a shared directory already contains the two validated model snapshots, skip the download command and run preflight against it. The launcher mounts the models read-only for preflight and training and writes Hugging Face caches under the run directory.

## 4. Preflight and start JupyterLab

On the AMD host, run:

```bash
tools/start_lab.sh preflight
tools/start_lab.sh
```

Preflight checks visible GPUs, SHA-256 hashes for weights and tokenizer/config files, matching teacher and student token IDs, and both recipe configs. It reads both snapshots, so a local SSD helps. The launcher mounts your current checkout at `/workspace`. Keep this checkout fixed while running a comparison. The preflight manifest records a fingerprint of the mounted source, resolved package versions and snapshot revisions. Start opens JupyterLab on `127.0.0.1:8888` with its generated token. Open `Distillation_Lab.ipynb` and execute the cells in order. Run outputs persist under `./runs` by default.

For a remote host, run the following command from your own machine. Change `USER@HOST` to your SSH destination.

```bash
ssh -N -L 8888:127.0.0.1:8888 USER@HOST
```

In your local browser, open `http://127.0.0.1:8888` and use the token printed in the host JupyterLab output. If the port is busy, set `LAB_PORT` before launch and forward the matching remote port.

The launch helper sets the Docker devices, host networking, shared memory, and limits for training. It uses the default-route interface for RCCL/NCCL and Gloo, with a fallback to an active IPv4 interface. On hosts with multiple networks, run `ip -br addr` and set `LAB_NIC` to the interface you want to use. Set `LAB_IMAGE` if you built the lab under another tag.

## Verification

Record the image digest, the TorchTitan commit, the two model revisions, and the actual elapsed time from the notebook. Preflight verifies configuration and assets. A completed GRPO run and a completed OPD run with saved evaluation output verify the live workshop path. Run that check on a fresh MI355X allocation before publishing a completion-time claim.
