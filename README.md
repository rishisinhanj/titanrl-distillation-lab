> This edition starts with **Midnight Vault**. Use the [main workshop](https://github.com/rishisinhanj/titanrl-distillation-lab) for the original comparison. Benchmark claims below refer only to the named tasks.

# Prism Lock · Can a small model crack the vault?

[Open the notebook](Distillation_Lab.ipynb) · [Prepare an AMD node](SETUP.md) · [See a completed Race with spoilers](results/prism-cue-300/example.ipynb) · [Measured results](results/README.md) · [Experiment design](docs/experiment.md)

The vault scanner remembers which two digits belong to each pair of colors, but it lost their order. Use the five clue cards to recover the key and try a PIN. Then teach two copies of **Qwen3‑1.7B** to unlock fresh vaults. One learns from game scores with GRPO. The other samples its own answers and gets feedback on each token from a frozen **Qwen3‑8B** teacher. Which one learns the combination faster?

![Prism Lock with five scrambled color-pair clues, a five-color sequence and empty PIN slots](docs/prism-lock.png)

## Try it

The full workshop runs on one prepared Linux node with eight AMD Instinct MI355X GPUs. TitanRL uses four GPUs for generation and two for training. The frozen teacher shares the training GPUs. See [setup](SETUP.md) for the pinned ROCm image build, model downloads and SSH tunnel.

From the repo root on the prepared host, start JupyterLab.

```bash
tools/start_lab.sh preflight
tools/start_lab.sh
```

Open `Distillation_Lab.ipynb` in JupyterLab. Run the settings cell, solve the first vault, then type your guess in `YOUR_ANSWER`. Keep any leading zero. Open **Need a hint?** if you get stuck. Run the remaining cells in order to train both students, inspect a real token trace and challenge the exported students.

Choose a mode in the first cell.

| Mode | What you can do |
| --- | --- |
| `RUN_MODE = "race"` | Train for 300 updates per student. Predict who reaches 25% first and who wins at the finish. This is the Prism Lock default. |
| `RUN_MODE = "quick"` | Train for 100 updates per student. The [Quick rehearsal](results/prism-cue/workshop-quick.json) took **10 min 35 s**. A student may finish before confirming the target. |
| `RUN_GPU = False` | Play the puzzles and investigate a real set of saved answers in a Python 3.11+ Jupyter kernel. No model downloads or training. |

Two [end-to-end notebook runs](results/README.md#current-workshop) took **17 min 54 s and 17 min 44 s** on the prepared eight-GPU node. That includes the GPU checks, both training runs, exports, token exercise and final replay. Allow extra time for your guesses and discussion. The Docker build and model downloads happen before the session.

## What to watch for

Can a model **learn faster and still lose**? In the [three-seed Race benchmark](results/README.md), the distilled student confirmed 25% at update **60** every time. The GRPO student confirmed it at update **80** every time. Once we included loading and evaluation, the median lead for distillation was **9.5 seconds**. GRPO finished ahead in all three pairs, averaging **98.4%** exact solves against **93.0%** for distillation.

![Prism Lock Race. Results by optimizer update and elapsed time across three training seeds.](results/prism-cue-300/comparison.png)

Those numbers describe the matched experiment on this node. In each run we checked 128 unseen locks every 20 updates. To finish a milestone a student had to meet it **twice in a row**. One seed favored GRPO at the harder 50% milestone. A single live run may play out differently. In the two live workshop rehearsals, distillation again used 20 fewer updates to reach 25%, but **GRPO got there 4.0 and 1.2 seconds earlier**. Can you see why the two charts tell different stories?

The workshop keeps tied groups for both methods. We also [tested TitanRL’s default GRPO filter](results/README.md#what-happens-when-grpo-drops-tied-groups). The filtered Quick runs finished with higher accuracy and used more attempts. All three filtered Race runs reached both targets and later hit TitanRL’s stop rule after 10 consecutive untrainable batches.

**Bonus puzzle for developers.** A student scored zero on a Quick run. Did it get every digit wrong? Inspect the recorded attempts, change one keypad rule and see how many vaults would have opened. The retry leaves the official scores intact.

<details>
<summary>How can a teacher help when every attempt ties?</summary>

In the [saved Race](results/prism-cue-300/example.ipynb), all eight attempts in one group earned zero reward. GRPO’s relative reward signal was zero for each attempt. Look at the distilled student’s sampled PIN, `20384`.

After the prefix `20`, the student gave the next digit `3` about **43%** probability. The teacher gave it **68%**. Subtract the student’s log probability from the teacher’s and you get **+0.45**. Now try row 4. The teacher assigned far less probability to the digit `8`, giving a signal of **−10.00**. One answer contains both kinds of feedback.

The table rescores actual sampled token IDs with the initial checkpoints. The live update also accounts for how old the sampled response is.

</details>

## What the scores mean

- **Exact solves** count only correct answers to the same 128 held-out puzzles. A single wrong digit keeps the vault locked.
- **GRPO** awards partial credit for digits in the correct position. When all eight attempts tie, the group gives no relative reward signal.
- **On-policy distillation** uses the difference between the teacher and student log probabilities on tokens the student sampled. The task score is still recorded, with zero weight in this update.
- **Two clocks** show learning by optimizer step and elapsed minutes. Model loading and evaluation count toward elapsed time. The teacher costs an extra forward pass, so fewer steps can still take longer.

The two live runs start from the same student weights, use the same seeded stream of training puzzles and keep equal-reward groups in both arms. Asynchronous sampling can change which attempts reach each update. Both runs face the same 128 evaluation puzzles. Each model generates its own attempts. The comparison cell replays actual TitanRL evaluation responses. The final challenge uses the exported weights with Transformers, where greedy choices can differ slightly from TitanRL.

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

The workshop structure draws on Mahdi-CV's [escape challenge](https://github.com/Mahdi-CV/amd-gpu-workshops/blob/main/notebooks/open-claw/challenge/escape-claw-text/README.md) and [Chatbot to Rap Bot](https://github.com/Mahdi-CV/rocm-vllm-notebooks/blob/main/chatbot2rapbot_vllm.ipynb).
