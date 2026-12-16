# What happened on AMD GPUs

We tested two copies of Qwen3‑1.7B on a single AMD Instinct MI355X node. GRPO used puzzle scores, including credit for matching digits. On-policy distillation used token feedback from a frozen Qwen3‑8B. We compared the time it took to solve at least 32 of 128 held-out locks at two consecutive evaluations. The clock stops at the second qualifying evaluation and includes model loading and evaluation.

## Prism Lock · Race with the format cue

**Distillation confirmed 25% in 60 updates in all three pairs. GRPO needed 80 updates in all three.** At update 60, the distilled students solved 100, 82 and 91 of 128 locks (71.1% on average). GRPO solved 55, 45 and 79 (46.6%). The median paired wall-clock lead was 9.5 seconds, with individual differences of 20.8, 4.6 and 9.5 seconds. GRPO finished with a higher solve rate in every pair. The headline comparison retains equal-reward groups in both methods.

| Seed | GRPO start → end | Distillation start → end | Seconds to 25%, GRPO / distillation | Seconds to 50%, GRPO / distillation |
| --- | ---: | ---: | ---: | ---: |
| [42](prism-cue-300/seed-42.json) | 4 → 126 | 4 → 123 | 226.9 / 206.2 | 248.2 / 228.9 |
| [43](prism-cue-300/seed-43.json) | 4 → 124 | 4 → 121 | 210.1 / 205.5 | 231.5 / 228.8 |
| [44](prism-cue-300/seed-44.json) | 4 → 128 | 3 → 113 | 212.7 / 203.2 | 212.7 / 226.8 |

At 50%, distillation got there first twice. The median paired lead was 2.6 seconds. In seed 44 GRPO confirmed both targets at update 80 and reached 50% first by 14.1 seconds. At the last check, mean exact solves were **98.4% for GRPO and 93.0% for distillation**. All counts are out of 128. Initial solve flags differed on 0, 0 and 1 puzzles.

Each run used 9,600 training samples and logged 9,696 attempts. The clock includes model startup, so the improvement in wall time is smaller than the 25% reduction in updates to the first target. We checked every 20 updates. The table gives observed confirmation times and does not estimate what happened between checks. Three training seeds on one test suite give a demonstration of this particular setup. They cannot establish a general speedup.

![Race solve rates for three paired seeds on AMD Instinct MI355X](prism-cue-300/comparison.png)

The [recorded answers](prism-cue-300/answers.json) and [separate formatting checks](prism-cue-300/spacing.json) cover all six runs at every evaluation. For the meaning of the extra check, see the Quick experiment below. We chose Race as the workshop default after both methods confirmed both targets across all three seeds.

## Prism Lock · Quick with the format cue

After a student switched to prose in the original study, we gave **both** methods the words `Final PIN: ` as prompt context and reserved a fresh set of 128 PINs. The cue passed our [development check](DEVELOPMENT.md#teaching-the-student-how-to-enter-an-answer). The held-out study below exposed another way to miss the format.

| Seed | GRPO start → end | Distillation start → end | GRPO time to 25% | Distillation time to 25% | What happened |
| --- | ---: | ---: | ---: | ---: | --- |
| [42](prism-cue/seed-42.json) | 3 → 65 | 4 → 103 | 225.5 s | 207.1 s | Distillation by 18.4 s |
| [43](prism-cue/seed-43.json) | 4 → 25 | 4 → 0 | Unconfirmed | Unconfirmed | Distillation used spaces |
| [44](prism-cue/seed-44.json) | 4 → 27 | 4 → 93 | Unconfirmed | 202.6 s | Distillation alone confirmed |

Mean final exact solves were **30.5% for GRPO and 51.0% for distillation**. Only one pair supplied both finish times. Distillation confirmed 50% in seeds 42 and 44 at 230.4 and 226.5 seconds respectively. No GRPO arm confirmed 50% here. Initial solve flags differed on 1, 0 and 0 puzzles. Each arm used 3,200 training samples and recorded 3,296 attempts. The seed 43 distilled student generated 32,044 logged output tokens, versus 19,832 for its GRPO counterpart.

![Quick comparison with the cue. One distillation run drops to zero.](prism-cue/comparison.png)

### Could a student solve the puzzle and still score zero?

In seed 43 every distilled answer from update 20 onward was five digits separated by spaces. For example, the last check started with `'5 8 4 2 7'` when the vault expected `'58427'`. The verifier requires consecutive digits. Both its exact score and its partial reward were zero. In pure distillation that reward has zero weight, so this penalty cannot directly teach the model to remove spaces.

After seeing this failure, we retried the recorded replies from both methods at every check. For **exactly five ASCII digits separated by four single spaces** we removed those spaces. All other replies used the original scorer unchanged. At update 100, **88/128** of the failed student's guesses had the right digits in order. The official result stays **0/128**. None of the other five final scores changed. This exercise cannot tell us what training with a different reward would have done.

Try the optional keypad exercise in the notebook or run `python -m results.spacing` from the repo root. It reconstructs all puzzle answers from the [recorded replies](prism-cue/answers.json) and the test seed, verifies every strict solve mask and computes [separate retry masks](prism-cue/spacing.json). No retry scores enter the plots or the time comparisons.

## What happens when GRPO drops tied groups?

TitanRL normally drops groups that contain no reward variation. The matched runs keep them in both methods to compare students at the same number of training samples with similar numbers of recorded attempts. For these separate controls we restored the default filter for GRPO. This changes which rollouts reach the optimizer and how many attempts are generated. All controls ran after the paired benchmark, so their absolute times can also reflect launch order and system conditions.

### Quick controls

Each arm still used 3,200 training samples. Average final GRPO accuracy rose from **30.5%** in the matched runs to **58.6%** with filtering. The filtered runs logged between 5,920 and 7,808 attempts. The corresponding matched GRPO runs logged 3,296 each. The primary study and the controls answer different questions. The filtered result also exceeded the 51.0% mean of the three Quick distillation runs, which includes the spacing failure.

| Training seed | GRPO final solves, matched → filtered | Filtered attempts | Filtered seconds to 25% | Filtered seconds to 50% |
| --- | ---: | ---: | ---: | ---: |
| [42](prism-cue/filtered/seed-42.json) | 65 → 90 | 7,808 | 206.5 | 228.4 |
| [43](prism-cue/filtered/seed-43.json) | 25 → 61 | 5,920 | 230.6 | Unconfirmed |
| [44](prism-cue/filtered/seed-44.json) | 27 → 74 | 7,472 | 228.3 | 249.7 |

### Race controls

**All three filtered runs stopped early.** Each reported 10 consecutive untrainable batches covering 40 rollout groups. The last completed evaluations still show both thresholds had been confirmed. We kept those observed times and the number of optimizer updates logged. The last observed solve count is not a 300-update result.

| Seed | Updates logged | Last check | Last solves | Attempts logged | Seconds to 25% | Seconds to 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [42](prism-cue-300/filtered/seed-42.json) | 107 | 100 | 102/128 | 10,536 | 231.3 | 255.4 |
| [43](prism-cue-300/filtered/seed-43.json) | 108 | 100 | 102/128 | 9,360 | 226.4 | 248.5 |
| [44](prism-cue-300/filtered/seed-44.json) | 97 | 80 | 107/128 | 11,504 | 206.0 | 228.1 |

For comparison, the complete matched GRPO runs logged 9,696 attempts each across 300 updates. Raw attempt counts include asynchronous generation ahead of the trainer. The early stops are specific to this filter and configuration. They do not imply that all GRPO implementations stop on this puzzle.

## Live notebook rehearsals

Each rehearsal runs the notebook in order on a prepared node, including preflight, both model previews, training, validation, both exports, token inspection and the final challenge. The automated run leaves the human answer cells blank. Add time for your own attempts and discussion. Building the environment and staging weights happen before the workshop. All rehearsals below use training seed 42, so they illustrate variability and are separate from the benchmark.

### Recorded workshop

These timings and outputs come from [workshop-v1](https://github.com/rishisinhanj/titanrl-distillation-lab/tree/workshop-v1). The [current notebook](../Distillation_Lab.ipynb) adds a CPU-only coaching lesson and a prediction before training. It uses the same training recipes. We have not timed the revised lesson on GPUs.

The [visual replay](prism-cue-300/example.ipynb) uses the first Race rehearsal for the opening puzzle and five token scores. Its chart compares all three matched benchmark pairs at update 60, when distillation first confirmed the primary target in each pair. The [full executed notebook](prism-cue-300/full-run.ipynb) preserves the first Race rehearsal, including the optional keypad exercise. [The run record](prism-cue-300/workshop-1.json) includes the environment, timings, per-puzzle flags, token trace and final challenge. Both exported students opened the fresh vault.

| Run | Runtime | Seconds to 25%, GRPO / distillation | Final solves, GRPO / distillation |
| --- | ---: | ---: | ---: |
| [Race 1](prism-cue-300/workshop-1.json) | 17 min 54 s | 205.1 / 209.1 | 128 / 116 |
| [Race 2](prism-cue-300/workshop-2.json) | 17 min 44 s | 205.7 / 206.9 | 125 / 112 |
| [Quick](prism-cue/workshop-quick.json) | 10 min 35 s | 208.8 / 213.1 | 71 / 106 |

Both Race rehearsals produced the same 60 versus 80 update result as the repeated benchmark at 25%. On the clock, GRPO confirmed 25% first by 4.0 and 1.2 seconds. The 50% target also took distillation fewer updates in both rehearsals, 80 instead of 100, while GRPO finished 6.3 and 3.0 seconds earlier. This is why the workshop asks learners to explain both charts. **The update advantage repeated. Wall-clock leadership changed.**

To try a PIN without training, open the replay in Jupyter from a clone of the repository. Enter five digits in `replay.board(pin="")` and run that cell. [The renderer](prism-cue-300/replay.py) uses the README image, the first workshop record and the three benchmark files. Replaying the notebook needs IPython and Matplotlib. The embedded images are already present when you open it on GitHub.

### Before the optional keypad exercise

These [study-v2](https://github.com/rishisinhanj/titanrl-distillation-lab/tree/study-v2) runs used the same training recipes and format cue. Quick was still selected at launch.

| Mode | Runtime | Seconds to 25%, GRPO / distillation | Final solves, GRPO / distillation |
| --- | ---: | ---: | ---: |
| [Quick 1](prism-cue/rehearsal-1.json) | 10 min 51 s | 208.0 / 230.2 | 72 / 95 |
| [Quick 2](prism-cue/rehearsal-2.json) | 10 min 21 s | 229.6 / 207.6 | 52 / 98 |
| [Race](prism-cue-300/rehearsal-1.json) | 17 min 41 s | 205.1 / 206.5 | 124 / 125 |

In the Race rehearsal, the distilled student reached 25% in 60 updates and GRPO took 80. On the clock GRPO led by 1.4 seconds. Distillation finished ahead by a single solve. The two Quick rehearsals also gave different timing winners.

## Prism Lock · Original 100-update comparison

**Distillation reached 25% sooner in two of the three pairs. Neither student confirmed 25% in the third.** There is no measured three-seed speedup. The table links to the individual records, including a solve flag per puzzle at each check.

| Training seed | GRPO start → end | Distillation start → end | GRPO time to 25% | Distillation time to 25% | Earlier finish |
| --- | ---: | ---: | ---: | ---: | --- |
| [42](prism/seed-42.json) | 6 → 21 | 6 → 0 | Unconfirmed | Unconfirmed | Neither |
| [43](prism/seed-43.json) | 6 → 42 | 5 → 68 | 231.4 s | 202.7 s | Distillation by 28.7 s |
| [44](prism/seed-44.json) | 6 → 49 | 5 → 75 | 233.7 s | 226.4 s | Distillation by 7.4 s |

All counts are out of 128. Mean final solve rates were 29.2% for GRPO and 37.2% for distillation. Only the distilled student in seed 44 confirmed the secondary 50% target, at 249.5 seconds. Initial solve flags differed on 0, 1 and 1 puzzles respectively. Each arm consumed 3,200 training samples and recorded 3,296 attempts, including sampling ahead of the trainer.

![Exact solves by optimizer update and elapsed time, including the failed seed](prism/comparison.png)

### Why did the first pair diverge?

The distilled student switched to prose. At step zero, 127 of its 128 attempts were well-formed PINs. At step 20, none were. From update 40 through 100, every prompt produced the same unfinished opening sentence. The 16-token limit cut off the answer. [The format audit](prism/format-observations.json) reports the number of valid PINs, distinct responses and most common invalid reply for every check. This describes the observed failure without assigning a cause.

The [worked notebook](prism/example.ipynb) is a different live run with exports enabled. It used seed 42 and finished at 10/128 for GRPO and 74/128 for distillation. The repeated study disabled checkpoint export in both arms. Sampling and training overlap, and a fixed seed does not ensure identical distributed runs. The [second rehearsal](prism/rehearsal-2.json) finished at 3/128 for GRPO and 80/128 for distillation. Both finished in under 11 minutes on the prepared host, including export and replay. Neither rehearsal supplied a paired time to 25% because GRPO never confirmed it.

### What if GRPO drops tied groups?

In the separate [seed 42 filter control](prism/filter-control.json), GRPO dropped groups with no reward variance, restoring TitanRL's default filter. It finished at **59/128** and confirmed 25% in 225.7 seconds. The corresponding matched GRPO run finished at 21/128. Both used 3,200 training samples, but the filtered arm logged 6,336 attempts versus 3,296 without the filter. This is one control run. It shows why changing the GRPO sampling policy can change the comparison.

### What if GRPO gets more time?

We specified a separate 300-update recipe after the development pilot. Both methods restart from the same base weights, and the learning rate decays over 300 updates. In [one development pair](prism/development-300.json), distillation confirmed 25% in 200.2 seconds and GRPO in 308.1 seconds. GRPO eventually overtook distillation and finished at 125/128 versus 107/128. This is development evidence, separate from both the held-out table and the notebook clock.

## Prism Lock · Original 300-update race

**Both students confirmed both targets in all three pairs.** Distillation reached the primary 25% target first in seeds 42 and 44. GRPO got there first in seed 43. The median paired difference favored distillation by 25.4 seconds at 25%. At 50% the median favored GRPO by just 0.5 seconds, too small to interpret as a reliable advantage.

| Seed | GRPO start → end | Distillation start → end | Seconds to 25%, GRPO / distillation | Seconds to 50%, GRPO / distillation |
| --- | ---: | ---: | ---: | ---: |
| [42](prism-300/seed-42.json) | 5 → 119 | 6 → 97 | 248.0 / 207.1 | 290.7 / 230.3 |
| [43](prism-300/seed-43.json) | 6 → 121 | 6 → 103 | 187.9 / 224.2 | 229.8 / 247.2 |
| [44](prism-300/seed-44.json) | 5 → 121 | 6 → 116 | 229.4 / 204.0 | 250.3 / 250.8 |

GRPO finished with more exact solves in all three pairs, averaging **94.0%** against **82.3%** for distillation. Initial solve flags differed on 1, 0 and 1 puzzles. Each run consumed 9,600 training samples and recorded 9,696 attempts. These are fresh 300-update runs with the original prompt and a slower learning-rate decay. The 100-update runs above remain a separate experiment.

![Prism Lock with the original prompt and 300 updates. The distilled student learns earlier on average, and GRPO finishes higher.](prism-300/comparison.png)

### Try the race with the original prompt

The [saved Race notebook](prism-300/example.ipynb) shows a separate [live rehearsal](prism-300/rehearsal-1.json) with checkpoint exports, the token exercise and a final challenge. It took **17 min 44 s** on the prepared node. In this run distillation confirmed both milestones 42 seconds earlier. GRPO finished at 127/128 against 102/128 and solved the last play puzzle. The [Quick rehearsal with the same selector](prism/rehearsal-3.json) took 10 min 42 s and finished at 38/128 and 72/128 respectively.

To replay that lesson, use the [original Race snapshot](https://github.com/rishisinhanj/titanrl-distillation-lab/tree/race-original-v1) and change `RUN_MODE` to `"race"`. These notebook rehearsals used training seed 42. Their results are separate from the three-seed benchmark, which disables export.

## Vault Code · A simpler lookup puzzle

This game gives the player the full key. It makes the difference between learning in fewer updates and learning in less time easy to see. **GRPO reached 25% sooner in all three pairs. Distillation reached 50% sooner in all three.** The median lead was 9.1 seconds for GRPO at the first target and 9.1 seconds for distillation at the second. These small gaps include model startup and can be sensitive to runtime variability.

| Seed | GRPO start → end | Distillation start → end | Seconds to 25%, GRPO / distillation | Seconds to 50%, GRPO / distillation |
| --- | ---: | ---: | ---: | ---: |
| [42](keypad/seed-42.json) | 17 → 121 | 17 → 126 | 173.0 / 174.7 | 190.8 / 174.7 |
| [43](keypad/seed-43.json) | 17 → 102 | 17 → 128 | 160.4 / 171.6 | 196.2 / 191.1 |
| [44](keypad/seed-44.json) | 16 → 99 | 17 → 126 | 160.8 / 169.9 | 179.0 / 169.9 |

All counts are out of 128. The mean final exact-solve rates were 83.9% for GRPO and 99.0% for distillation. In seed 42 distillation confirmed 25% in 40 steps and GRPO took 60, yet GRPO reached the target 1.7 seconds earlier on the clock. To see why the clock matters, start counting **after each initial evaluation** for this pair only. The remaining time to the same milestone is 70.8 seconds for GRPO and 53.9 seconds for distillation. That diagnostic omits startup and the first evaluation. The table includes both.

![Vault Code solve rates by update and elapsed time](keypad/comparison.png)

The separate [filtered GRPO control](keypad/filter-incomplete.json) stopped after logging 22 optimizer updates. TitanRL reported 10 consecutive untrainable batches covering 40 rollout groups. Its two completed evaluations were 17 and 83 solves out of 128. That leaves only one check above either threshold and no final score. This interrupted control is excluded from the matched comparison.

## Reproduce or audit

The [cue study snapshot](https://github.com/rishisinhanj/titanrl-distillation-lab/tree/study-v2) fixes the follow-up benchmark. The [original study snapshot](https://github.com/rishisinhanj/titanrl-distillation-lab/tree/study-v1) fixes the original code and recipe. See the [protocol](../docs/experiment.md) for the training budget, seed order, scoring and control. All three training seeds use the same suite and hardware. They do not establish a general ranking across tasks, student models or GPU systems.

From the repository root, run the following command with Python 3.11 or newer to recompute solve counts, both milestones and paired time differences. Add the optional flag to rebuild the figure with Matplotlib.

~~~bash
python results/report.py --folder results/prism-cue-300 --plot
python results/report.py --folder results/prism-cue
python results/report.py --folder results/prism
python results/report.py --folder results/prism-300 --plot
python results/report.py --folder results/keypad
~~~
