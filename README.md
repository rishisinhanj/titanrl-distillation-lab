# On-Policy Distillation Escape Room

[Start the interactive lesson and train](Distillation_Lab.ipynb) · [See the short replay](results/prism-cue-300/example.ipynb) · [AMD setup](SETUP.md) · [Results](results/README.md) · [Experiment design](docs/experiment.md)

**You open the first lock. Can you teach a small model to open the exit?**

Try **on-policy distillation** with TitanRL on AMD Instinct GPUs. The student, Qwen3‑1.7B, generates its own guesses. A frozen Qwen3‑8B teacher scores each digit in context. Only the student’s weights change.

After 60 training updates, **distillation solved 71.1% of unseen locks** and **GRPO solved 46.6%** on average. The distilled student led in all three paired runs on AMD Instinct MI355X GPUs.

## First challenge · Prism Lock

The scanner remembers which two digits belong to each pair of colors, but it lost their order. Use the five clue cards to recover the key and try a PIN.

![Prism Lock with five scrambled color-pair clues, a five-color sequence and empty PIN slots](docs/prism-lock.png)

[Open the short example](results/prism-cue-300/example.ipynb) on GitHub to see all three visuals without running a cell. To play in your browser, [download the interactive copy](docs/prism-lock.html) with GitHub’s **Download raw file** button and open it locally. No GPU or Python needed.

## What did the teacher see?

On a different puzzle, the student guessed `20384`. The whole PIN earned zero points. Look at what the teacher thought of two choices inside that same guess.

| Student’s choice | Student probability | Teacher probability | Signal |
| --- | ---: | ---: | ---: |
| Pick `3` after `20` | 42.8% | 67.5% | **+0.45** · Encourage |
| Pick `8` after `203` | 77.7% | <0.1% | **−10.00** · Discourage |

**On-policy** means the student learns from guesses it generated itself. **Distillation** means it learns from a teacher’s predictions. The teacher sees the same clues and earlier digits as the student. It can encourage a choice even when the full answer is wrong.

Try selecting each digit in [the lesson](Distillation_Lab.ipynb). The bars show probabilities from rescoring a [recorded attempt](results/prism-cue-300/workshop-1.json) with the original checkpoints.

## How much did the student learn?

We compared the distilled student with a copy of the same starting model trained from game scores using GRPO. We checked every 20 updates. The goal was to solve at least 32 of 128 unseen locks twice in a row.

**Distillation confirmed the goal in 60 updates. GRPO needed 80.** That’s **25% fewer updates** in each of the three benchmark pairs. The chart compares both students at the update where distillation first met the goal.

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
2. **Inspect the teacher’s feedback.** Select a digit in the student’s PIN. Compare each model’s probability and watch how the signal changes from one digit to the next.
3. **Predict.** Will that feedback help the student solve more puzzles after 60 updates? Open the optional GRPO scorecard to see how the baseline learns.
4. **Train.** Run the GPU checks, preview both models and train first with GRPO, then with on-policy distillation. Each run starts from the same student checkpoint.
5. **Check your prediction.** See your own update-60 scores, inspect a sampled token and race the trained students to open the exit lock.

Choose a mode in the first cell.

| Mode | What you can do |
| --- | --- |
| `RUN_MODE = "race"` | Train for 300 updates per student. Predict who reaches 25% first and who wins at the finish. This is the Prism Lock default. |
| `RUN_MODE = "quick"` | Train for 100 updates per student. The [earlier Quick rehearsal](results/prism-cue/workshop-quick.json) took **10 min 35 s**. A student may finish before confirming the target. |
| `RUN_GPU = False` | Play and coach in a Python 3.11+ Jupyter kernel. For Prism Lock, check your prediction against one recorded workshop run. No model downloads or training. |

Two [earlier end-to-end workshop runs](results/README.md#recorded-workshop) with the same training recipe took **17 min 54 s and 17 min 44 s** on the prepared eight-GPU node. That includes the GPU checks, both training runs, exports, token exercise and final replay. Allow extra time for your guesses and discussion. The Docker build and model downloads happen before the session.

## How does the student update?

The [distillation recipe](lab/recipe.py) sets `kl_coef=1.0` and `reward_advantage_coef=0.0`. At each sampled token the student gets the teacher’s log probability minus its own. The game still checks exact solves so we can evaluate learning.

<details>
<summary>How does the GRPO baseline differ?</summary>

Group Relative Policy Optimization (GRPO) compares whole guesses on the same puzzle. Each sampled token in a guess shares its reward minus the group’s average reward. All eight attempts in the recorded group earned zero, so the baseline had no relative reward signal. The optional scorecard lets you change one guess and see what happens to the rest.

We [keep tied groups for both methods](results/README.md#what-happens-when-grpo-drops-tied-groups). Both runs start with the same weights and seeded puzzle stream. Each generates its own attempts, and asynchronous scheduling can change which ones reach each update.

</details>

[Follow the math](docs/experiment.md#where-the-signal-comes-from) from teacher probabilities to the clipped loss. Live evaluation uses TitanRL. The final challenge uses the exported models with Transformers, where greedy choices can differ slightly.

## Try another room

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
