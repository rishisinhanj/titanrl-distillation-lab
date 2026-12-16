# Set up the On-Policy Distillation Escape Room

Prepare the environment and checkpoints before starting the workshop clock. The notebook runs live GRPO and on-policy distillation on one Linux host with eight visible AMD Instinct MI355X GPUs. Its recipe uses two trainer GPUs and four generator GPUs for each arm. Students can use the notebook from their local browser through an SSH tunnel.

## Get the notebook

Clone the whole repository so the notebook can import its local puzzle, scoring and training code.

```bash
git clone https://github.com/rishisinhanj/titanrl-distillation-lab.git
cd titanrl-distillation-lab
```

**Playing without a GPU?** Open `Distillation_Lab.ipynb` in JupyterLab with Python 3.11 or newer. Set `RUN_GPU = False` before running the first code cell. You can skip the remaining setup. Solve the puzzle, select digits to inspect the teacher’s feedback, then predict who leads at update 60. The Prism Lock comparison uses a recorded workshop run and labels it as saved.

## 1. Prepare the host

- Use a Linux MI355X host with the AMD GPU driver, a rootful Docker daemon with host networking, and `iproute2` on the host. The launcher runs the container as your host user. That user needs access to `/dev/kfd` and the GPU render devices.
- Allow 30 GB for the two snapshots and at least 12 GiB of free space for one live notebook run. Budget separately for the container. The test host reported a standalone image size of about 121 GB. Docker also needs room for intermediate layers and build caches.
- Open a shell in the lab repository root. Run only one lab training session per allocation.

## 2. Build the lab image

Use the standalone target to build from the public AMD ROCm base. It fetches and builds the pinned PyTorch, vLLM, and Monarch stack, so do this ahead of the session.

```bash
docker build --target standalone --network=host \
  --ulimit nofile=1048576:1048576 --build-arg BUILD_JOBS=32 \
  -t titanrl-distillation-lab:latest .
```

The tested build used 32 parallel jobs. Builders with limited memory can lower the number of compiler jobs, for example with `--build-arg BUILD_JOBS=8`. The pinned public base is the [AMD rocm/vllm image](https://hub.docker.com/r/rocm/vllm).

If a compatible, previously built TitanRL ROCm runtime is available, use the prepared target. Set `TITANRL_RUNTIME_IMAGE` to its image tag or digest.

```bash
docker build --target prepared \
  --build-arg TITANRL_RUNTIME_IMAGE="$TITANRL_RUNTIME_IMAGE" \
  -t titanrl-distillation-lab:latest .
```

The prepared runtime needs Python, ROCm PyTorch, vLLM and its compiled extensions, Monarch, TorchStore, and the TorchTitan Python dependencies compatible with the lab revision. Both targets install the notebook packages, check the runtime imports, and install [the exact TorchTitan revision](https://github.com/rishisinhanj/torchtitan/commit/ee84f0de7d1695b6230baaff6cc0b0b0346e27db) at `/opt/torchtitan`. They apply the lab ROCm attention selection patch. The recipes use TorchStore for weight synchronization and ordinary tensors for microbatches.

### Runtime compatibility

The lab pins a working combination for this subset of TitanRL. It uses Python 3.14.8, PyTorch `2.16.0.dev20261107+rocm10.1`, ROCm Triton `3.9.0+gitb7ddcf86`, vLLM commit `9f03b510c`, Monarch tag `v0.8.0` and Renderers `0.1.12`. These last two pins differ from the general TorchTitan dependency lists. The recipes use a short Qwen3 chat template, TorchStore and the ROCm attention backend. The prepared image is an optional shortcut for hosts with an equivalent stack. The standalone build is the reproducible starting point for a new host.

Some upstream package metadata disagrees with this ROCm installation. In the tested image, `pip check` requests the distribution named `triton` despite the installed `triton-rocm` provider. It also flags TorchStore's Monarch pin and vLLM's Mooncake and Tensorizer requirements. The lab does not use Mooncake transfer or Tensorizer. Installing a second Triton provider can replace ROCm binaries. To verify this workflow, run preflight and a complete rehearsal with the supplied stack.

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

Run these commands on the AMD host.

```bash
tools/start_lab.sh preflight
tools/start_lab.sh
```

Preflight checks visible GPUs, SHA-256 hashes for weights and tokenizer/config files, matching teacher and student token IDs, and both recipe configs. It reads both snapshots, so a local SSD helps. The launcher mounts your current checkout at `/workspace`. Keep this checkout fixed while running a comparison. The preflight manifest records a fingerprint of the mounted source, resolved package versions and snapshot revisions. Start opens JupyterLab on `127.0.0.1:8888` with its generated token. Open `Distillation_Lab.ipynb` and use Shift+Enter one cell at a time. Try the puzzle, teacher feedback exercise and prediction before continuing to section 3 for the GPU checks and training. Run outputs persist under `./runs` by default.

For a remote host, run the following command from your own machine. Change `USER@HOST` to your SSH destination.

```bash
ssh -N -L 8888:127.0.0.1:8888 USER@HOST
```

In your local browser, open `http://127.0.0.1:8888` and use the token printed in the host JupyterLab output. If the port is busy, set `LAB_PORT` before launch and forward the matching remote port.

The launch helper sets the Docker devices, host networking, shared memory, and limits for training. It uses the default-route interface for RCCL/NCCL and Gloo, with a fallback to an active IPv4 interface. On hosts with multiple networks, run `ip -br addr` and set `LAB_NIC` to the interface you want to use. Set `LAB_IMAGE` if you built the lab under another tag.

## Verification

Run `tools/start_lab.sh rehearse` on a prepared host to execute the notebook from top to bottom with its default settings. This creates a new run and writes an executed notebook, source hash and duration under `runs/rehearsal-*`. It checks for both completed training runs and the final replay, and fails if the run exceeds 50 minutes. Leave the rest of the hour for solving puzzles and discussing the results. Prism Lock defaults to Race. To check the shorter Quick mode, use `tools/start_lab.sh rehearse --quick`. Either `--quick` or `--race` sets only `RUN_MODE` in the copy executed by the test.

The launcher starts each training arm in its own process. If a cell stops, read the last lines of its named log before retrying it. The notebook preserves the failed arm in a separate folder. Rerunning the entire setup cell creates a fresh pair. A runtime error and a completed run that falls short of the target are different outcomes.
