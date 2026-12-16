# Prism Lock · Can a small model crack the vault?

[Start the interactive lesson and train](Distillation_Lab.ipynb) · [See the short replay](results/prism-cue-300/example.ipynb) · [AMD setup](SETUP.md) · [Results](results/README.md) · [Experiment design](docs/experiment.md)

After 60 training updates, **distillation solved 71.1% of unseen locks** and **GRPO solved 46.6%**. The distilled student led in all three paired runs on AMD Instinct MI355X GPUs.

Can you beat the student? The scanner remembers which two digits belong to each pair of colors, but it lost their order. Use the five clue cards to recover the key and try a PIN.

![Prism Lock with five scrambled color-pair clues, a five-color sequence and empty PIN slots](docs/prism-lock.png)

[Open the short example](results/prism-cue-300/example.ipynb) on GitHub to see all three visuals without running a cell. To play in your browser, [download the interactive copy](docs/prism-lock.html) with GitHub’s **Download raw file** button and open it locally. No GPU or Python needed.

## What did distillation change?

We trained two copies of **Qwen3‑1.7B** to solve at least 32 of 128 unseen locks on two consecutive checks. We checked every 20 training updates. GRPO learned from puzzle scores. On-policy distillation used feedback from a frozen **Qwen3‑8B** teacher on each token the student sampled.

**Distillation met the goal in 60 updates. GRPO needed 80.** That’s **25% fewer updates** in each of the three benchmark pairs. The chart compares both students at the update where distillation first met the goal.

![After 60 updates, distillation solved 100, 82 and 91 of 128 locks across the three seeds. GRPO solved 55, 45 and 79.](results/prism-cue-300/early-learning.png)

This compares early learning at the same update count. A teacher adds work per update, and the lead can change as training continues. See the [complete curves, elapsed times and final scores](results/README.md) or the [full workshop notebook](results/prism-cue-300/full-run.ipynb).

## Try it

The full workshop runs on one prepared Linux node with eight AMD Instinct MI355X GPUs. TitanRL uses four GPUs for generation and two for training. The frozen teacher shares the training GPUs. See [setup](SETUP.md) for the pinned ROCm image build, model downloads and SSH tunnel.

From the repo root on the prepared host, start JupyterLab.

```bash
tools/start_lab.sh preflight
tools/start_lab.sh
```

Open [Distillation_Lab.ipynb](Distillation_Lab.ipynb) in JupyterLab. Use Shift+Enter one cell at a time.

1. **Play.** Solve the opening vault, enter `YOUR_ANSWER` and check which digits matched.
2. **Try GRPO.** Keep guess A fixed and let guess H open the lock. See why a three-digit match can go from above average to below average.
3. **Coach.** Answer two questions about tied guesses and teacher feedback, then predict who will solve more puzzles after 60 updates.
4. **Train.** Run the GPU checks, preview both models and train first with GRPO, then with on-policy distillation. Each run starts from the same student checkpoint.
5. **Check your prediction.** See your own update-60 scores, inspect a sampled token and try a fresh puzzle against the trained students.

Choose a mode in the first cell.

| Mode | What you can do |
| --- | --- |
| `RUN_MODE = "race"` | Train for 300 updates per student. Predict who reaches 25% first and who wins at the finish. This is the Prism Lock default. |
| `RUN_MODE = "quick"` | Train for 100 updates per student. The [earlier Quick rehearsal](results/prism-cue/workshop-quick.json) took **10 min 35 s**. A student may finish before confirming the target. |
| `RUN_GPU = False` | Play and coach in a Python 3.11+ Jupyter kernel. For Prism Lock, check your prediction against one recorded workshop run. No model downloads or training. |

Two [earlier end-to-end workshop runs](results/README.md#recorded-workshop) with the same training recipe took **17 min 54 s and 17 min 44 s** on the prepared eight-GPU node. That includes the GPU checks, both training runs, exports, token exercise and final replay. Allow extra time for your guesses and discussion. The Docker build and model downloads happen before the session.

## How the students learn

**Group Relative Policy Optimization (GRPO)** compares guesses on the same puzzle. This lab subtracts the group’s average reward from each guess’s reward. The difference is called the **advantage**. The notebook’s practice scorecard lets you change the group while holding one guess fixed.

| Guess A has 3 of 5 digits right | Reward | Group average | Advantage |
| --- | ---: | ---: | ---: |
| Original practice group | 0.200 | 0.100 | +0.100 |
| Only guess H changes to a full solve | 0.200 | 0.225 | −0.025 |
| All eight guesses have three matches | 0.200 | 0.200 | 0.000 |

A positive advantage encourages all the sampled digits in that guess, even the wrong ones. A teacher can evaluate each digit separately. [Work through the reward, advantage and clipped loss.](docs/experiment.md#where-the-signal-comes-from)

<details>
<summary>How can a teacher help when every attempt ties?</summary>

In the [visual replay](results/prism-cue-300/example.ipynb), all eight attempts in one group earned zero reward. GRPO’s relative reward signal was zero for each attempt. Look at the distilled student’s sampled PIN, `20384`.

After the prefix `20`, the student gave the next digit `3` about **43%** probability. The teacher gave it **68%**. Subtract the student’s log probability from the teacher’s and you get **+0.45**. Now try the fourth digit. The teacher assigned far less probability to the digit `8`, giving a signal of **−10.00**. One answer contains both kinds of feedback.

The example rescores actual sampled token IDs with the initial checkpoints. The live update also accounts for how old the sampled response is.

</details>

- **Exact solves** count only correct answers to the same 128 held-out puzzles. A single wrong digit keeps the vault locked.
- **GRPO** awards partial credit for digits in the correct position. When all eight attempts tie, the group gives no relative reward signal.
- **On-policy distillation** uses the difference between the teacher and student log probabilities on tokens the student sampled. The task score is still recorded, with zero weight in this update.
- **Two clocks** show learning by optimizer step and elapsed minutes. Model loading and evaluation count toward elapsed time. The teacher costs an extra forward pass, so fewer steps can still take longer.

The two live runs start from the same student weights, use the same seeded stream of training puzzles and [keep equal-reward groups in both arms](results/README.md#what-happens-when-grpo-drops-tied-groups). Asynchronous sampling can change which attempts reach each update. Both runs face the same 128 evaluation puzzles. Each model generates its own attempts. The comparison cell replays actual TitanRL evaluation responses. The final challenge uses the exported weights with Transformers, where greedy choices can differ slightly from TitanRL.

## Pick another mission

Change `TASK` in the first cell and rerun from the top, or open a linked edition with that game selected. Clone the whole repository to run the notebook. The timings above apply to Prism Lock.

| Setting | Mission | Your move |
| --- | --- | --- |
| `prism` | [Prism Lock](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/prism-lock-v1/Distillation_Lab.ipynb) | Deduce the missing color key from five scrambled pairs. |
| `keypad` | [Vault Code](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/vault-code-v2/Distillation_Lab.ipynb) | Map seven colors to a PIN with a fresh key each round. |
| `night` | [Midnight Vault](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/midnight-vault-v1/Distillation_Lab.ipynb) | Unlock a nine-digit PIN with repeated colors. |
| `loot` | [Treasure Sweep](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/treasure-sweep-v1/Distillation_Lab.ipynb) | Take the gold digits in order and skip the stone chests. |
| `monster` | [Monster Match](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/monster-match-v1/Distillation_Lab.ipynb) | Find the strongest move using a monster's weakness and the weather. |
| `vault` | [Vault Run](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/vault-run-v1/Distillation_Lab.ipynb) | Collect a key and find a route to the exit on a 5×5 board. |
| `cipher` | [Cipher Heist](https://github.com/rishisinhanj/titanrl-distillation-lab/blob/cipher-heist-v1/Distillation_Lab.ipynb) | Decode a message with a substitution, number or reversal rule. |

See [the game trials](results/DEVELOPMENT.md) for how we chose Prism Lock and an example where GRPO finished ahead. Vault Run and Cipher Heist are challenge modes. In initial calibration the teacher struggled with these, so they are useful for exploring where distillation can fail.

## Under the hood

The lab uses the [TitanRL distillation PR](https://github.com/pytorch/torchtitan/pull/6807) at [a fixed revision](https://github.com/rishisinhanj/torchtitan/commit/ee84f0de7d1695b6230baaff6cc0b0b0346e27db). Recipes, puzzles and version-checked evaluation live in [lab](lab/). Each run has a fresh folder with its launch settings, metrics, sampled responses and checkpoints. No experiment-tracking account is required.

The prediction exercise and scorecard draw on Mahdi-CV’s [vLLM Semantic Router workshop](https://github.com/Mahdi-CV/amd-gpu-workshops/blob/main/notebooks/vllm-sr-route-one-agent-v3/route-one-agent-across-two-models-v3.ipynb). The puzzle format also draws on Mahdi-CV’s [escape challenge](https://github.com/Mahdi-CV/amd-gpu-workshops/blob/main/notebooks/open-claw/challenge/escape-claw-text/README.md) and [Chatbot to Rap Bot](https://github.com/Mahdi-CV/rocm-vllm-notebooks/blob/main/chatbot2rapbot_vllm.ipynb).
