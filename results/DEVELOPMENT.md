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
