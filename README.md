# Prism Lock · Can a small model crack the vault?

[Open the notebook](Distillation_Lab.ipynb) · [Prepare an AMD node](SETUP.md) · [Worked example with spoilers](results/prism/example.ipynb) · [Measured results](results/README.md) · [Experiment design](docs/experiment.md)

The vault scanner remembers which two digits belong to each pair of colors, but it lost their order. Use the five clue cards to recover the key and try a PIN. Then teach two copies of **Qwen3‑1.7B** to unlock fresh vaults. One learns from game scores with GRPO. The other samples its own answers and gets feedback on each token from a frozen **Qwen3‑8B** teacher. Which one learns the combination faster?

![Prism Lock with five scrambled color-pair clues, a five-color sequence and empty PIN slots](docs/prism-lock.png)

## Try it

The full workshop runs on one prepared Linux node with eight AMD Instinct MI355X GPUs. TitanRL uses four GPUs for generation and two for training. The frozen teacher shares the training GPUs. See [setup](SETUP.md) for the pinned ROCm image build, model downloads and SSH tunnel.

From the repo root on the prepared host, run these commands.

```bash
tools/start_lab.sh preflight
tools/start_lab.sh
```

Open `Distillation_Lab.ipynb` in JupyterLab. Run the settings cell, solve the first vault, then type your guess in `YOUR_ANSWER`. Keep any leading zero. Open **Need a hint?** if you get stuck. Run the remaining cells in order to train both students, inspect a real token trace and challenge the exported students.

**Only here to play?** Use a local Python 3.11+ Jupyter kernel and set `RUN_GPU = False`. The puzzles and interactive scoring work without model downloads. The notebook skips training and shows no simulated GPU results.

## What to look for

In the [original three-seed comparison](results/README.md), distillation reached the 25% milestone sooner in two pairs. In the third, neither model reached it and the distilled student switched to prose. Those runs used the original prompt and test suite. The [follow-up](docs/experiment.md#prism-lock-follow-up-with-a-format-cue) starts both responses with the same format cue and uses fresh test PINs.

Play first, then predict which model will solve more locks. Watch the two curves at 20, 40 and 60 updates. See how long it took to finish the initial evaluation, then compare the elapsed times at later checks. Can you find a group where the eight scores tie, even though the teacher strongly disagrees with one digit?

In the [first live Prism Lock rehearsal without the cue](results/prism/rehearsal-1.json) both starting models solved 5 of 128 held-out locks. The GRPO student finished at 10, and the distilled student finished at 74. The [worked example](results/prism/example.ipynb) preserves that 100-update run from before the mode selector and cue were added, including its training curves and final replay. Results vary between runs.

<details>
<summary>Try the math from the worked example</summary>

In one group, all eight attempts earned the same game reward, 0.20. Their relative reward advantages were zero. Look at row 3 of the token table. After the same prefix, the original student gave the sampled digit a probability of about 99.96%. The teacher gave it about 0.0014%.

The difference between their log probabilities is about −11.20. The teacher provided a strong signal against that digit even when the game could not rank the eight attempts. This is an offline rescore of an actual student attempt. The training loss also accounts for how old a sampled response is.

</details>

## What the scores mean

- **Exact solves** count only correct answers to the same 128 held-out puzzles. A single wrong digit keeps the vault locked.
- **GRPO** awards partial credit for digits in the correct position. When all eight attempts tie, the group gives no relative reward signal.
- **On-policy distillation** uses the difference between the teacher and student log probabilities on tokens the student sampled. The task score is still recorded, with zero weight in this update.
- **Two clocks** show learning by optimizer step and elapsed minutes. Model loading and evaluation count toward elapsed time. The teacher costs an extra forward pass, so fewer steps can still take longer.

The two live runs start from the same student weights, use the same seeded stream of training puzzles and keep equal-reward groups in both arms. Asynchronous sampling can change which attempts reach each update. Both runs face the same 128 evaluation puzzles. Each model generates its own attempts. The comparison cell replays actual TitanRL evaluation responses. The final challenge uses the exported weights with Transformers, where greedy choices can differ slightly from TitanRL.

## Pick another mission

Change `TASK` in the first cell, then rerun from the top.

| Setting | Mission | Your move |
| --- | --- | --- |
| `prism` | Prism Lock | Deduce the missing color key from five scrambled pairs. |
| `keypad` | Vault Code | Map seven colors to a PIN with a fresh key each round. |
| `night` | Midnight Vault | Unlock a nine-digit PIN with repeated colors. |
| `loot` | Treasure Sweep | Take the gold digits in order and skip the stone chests. |
| `monster` | Monster Match | Find the strongest move using a monster's weakness and the weather. |
| `vault` | Vault Run | Collect a key and find a route to the exit on a 5×5 board. |
| `cipher` | Cipher Heist | Decode a message with a substitution, number or reversal rule. |

See [the game trials](results/DEVELOPMENT.md) for how we chose Prism Lock and an example where GRPO finished ahead. Vault Run and Cipher Heist are challenge modes. In initial calibration the teacher struggled with these, so they are useful for exploring where distillation can fail.

## Under the hood

The lab uses the [TitanRL distillation PR](https://github.com/pytorch/torchtitan/pull/6807) at [a fixed revision](https://github.com/rishisinhanj/torchtitan/tree/ee84f0de7d1695b6230baaff6cc0b0b0346e27db). Recipes, puzzles and version-checked evaluation live in [lab](lab/). Each run has a fresh folder with its launch settings, metrics, sampled responses and checkpoints. No experiment-tracking account is required.

The workshop structure draws on Mahdi-CV's [escape challenge](https://github.com/Mahdi-CV/amd-gpu-workshops/blob/main/notebooks/open-claw/challenge/escape-claw-text/README.md) and [Chatbot to Rap Bot](https://github.com/Mahdi-CV/rocm-vllm-notebooks/blob/main/chatbot2rapbot_vllm.ipynb).
