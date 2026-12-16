# How we chose the game

A useful teaching puzzle needs two things. Players should have a rule to discover, and the larger model should solve enough examples to provide useful feedback. We used development puzzles to choose a game and kept them separate from the repeated held-out comparison.

## The moment of discovery

A card lists **red and blue** with the digits **{3, 8}**. A second lists **blue and gold** with **{8, 5}**. The digits on a single card could go either way. Together the cards show that blue must be 8. That fixes red and gold too.

Prism Lock gives players five shuffled cards like these. The player and the models see the same clues. A player can also open a hint. Each color appears on two different cards, and each digit belongs to one color. The tests parse the text and independently enumerate possible mappings. Every tested puzzle has one valid key.

## What happened during development

These are individual development runs on the specified hardware. Each cell shows **initial → final exact solves**. The two students begin with the same weights. Distributed execution can still produce different greedy answers. All rows use TitanRL for evaluation.

| Game | Updates | Puzzles | GRPO | Distillation | What we learned |
| --- | ---: | ---: | ---: | ---: | --- |
| Prism Lock | 100 | 128 | 4 → 9 | 4 → 83 | A real deduction for a player and a large training gap |
| Vault Code | 100 | 128 | 15 → 94 | 12 → 123 | Easy to explain, mostly transcription for a human |
| Treasure Sweep | 100 | 128 | 62 → 121 | 62 → 128 | The original student already solved almost half |
| Monster Match | 80 | 96 | 30 → 73 | 31 → 63 | Reward-only training won on this single-action task |

These runs informed game selection. Use them to understand the choices, and use the repeated test runs to judge timing. The dev runs used the same node while setup work and some calibration ran in parallel. Avoid comparing absolute runtimes across these pilots. The 80-update Monster Match pilot also had a different horizon and suite size.

We also tried more elaborate puzzles, including reconstructing a timeline, a safe with correct and misplaced digit counts, and navigation with changing directions. Many answers began with a long explanation and ran out of the 16-token budget. A teacher that cannot complete a task is a poor fit for this particular lesson. Those results do not tell us how the model would do with a longer reasoning budget.

[Development counts and solve masks](development.json) include the original greedy Transformers screen for seven games and TitanRL validation for the four paired pilots. The screen used the same decoding limit, with thinking disabled. [The protocol](../docs/experiment.md) explains the reward, thresholds and how the test puzzles stay separate.

## Teaching the student how to enter an answer

One of the [original Prism Lock test runs](README.md#why-did-the-first-pair-diverge) switched to prose and never recovered. We went back to the development split. In a [screen of 17 prompt variants](prism-cue/format-screen.json), the original prompt produced 95 valid student responses and 92 valid teacher responses on 96 puzzles. The student solved 3 and the teacher solved 57. With the constant assistant prefix `Final PIN: `, both returned 96 valid PINs. The student solved 2 and the teacher solved 68. Every digit still had to be generated. That made the cue a candidate for training.

We then ran the [planned four 100-update pairs](../docs/experiment.md#development-decision). All eight runs started at 3 exact solves out of 128. Here are the results on the same development suite, including a repeat with reversed launch order.

| Trial | First method | GRPO final solves | Distillation final solves | GRPO seconds to 25% | Distillation seconds to 25% |
| --- | --- | ---: | ---: | ---: | ---: |
| [42](prism-cue/dev/pair-1/dev.json) | GRPO | 55 | 108 | 225.8 | 205.9 |
| [43](prism-cue/dev/pair-2/dev.json) | Distillation | 76 | 94 | 209.8 | 203.3 |
| [44](prism-cue/dev/pair-3/dev.json) | GRPO | 77 | 98 | 209.1 | 201.7 |
| [42 repeated](prism-cue/dev/pair-4/dev.json) | Distillation | 49 | 106 | 231.0 | 202.4 |

The cue passed the development check. The lowest final valid count was 127/128. Distillation confirmed 25% in all four runs. The closest call was the second pair. At step 20 only **48** of 128 distilled responses were valid. One invalid guess included spaces between digits. The valid count recovered to 119 by step 40 and 128 by step 80. No run had two consecutive checks with fewer than 64 valid PINs.

Use `python -m results.check_format` to verify the decision on CPU. These four pairs determined whether to advance the recipe to fresh held-out PINs. Keep them separate from the final benchmark.
