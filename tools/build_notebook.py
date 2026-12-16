"""Build the distributable lab notebook without requiring Jupyter."""

import argparse
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TITLE = "On-Policy Distillation Escape Room"


def markdown(cell_id, source):
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(cell_id, source):
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


MISSIONS = {
    "prism": "Prism Lock",
    "keypad": "Vault Code",
    "night": "Midnight Vault",
    "loot": "Treasure Sweep",
    "vault": "Vault Run",
    "monster": "Monster Match",
    "cipher": "Cipher Heist",
}


def make_notebook(task="prism"):
    default_mode = "race" if task == "prism" else "quick"
    cells = [
        markdown(
            "start",
            f"""
            # {TITLE}

            **You open the first lock. Can you teach a small model to open the exit?**

            In **on-policy distillation**, the student (Qwen3-1.7B) tries its own
            answers. A larger teacher (Qwen3-8B) scores each token in context. Only
            the student’s weights change. Inspect the feedback on a wrong PIN,
            then train the student with TitanRL on AMD GPUs.

            **Run one cell at a time with Shift+Enter.** The lesson uses no GPUs.
            On a laptop, set `RUN_GPU = False` for offline play and a saved Prism Lock
            comparison. [Set up the AMD host](SETUP.md) before the live session.

            ## 1. First challenge · {MISSIONS[task]}

            Try the puzzle before opening the hint. Type your guess into `YOUR_ANSWER`
            in the second code cell. Keep any leading zero. Change `PUZZLE_INDEX` for a new puzzle.
            """,
        ),
        code(
            "settings",
            f"""
            from lab.tasks import make_puzzle
            from lab.visuals import display_round

            TASK = "{task}"
            SEED = 42
            PUZZLE_INDEX = 0
            RUN_GPU = True  # False for the lesson and a recorded comparison.
            RUN_MODE = "{default_mode}"  # "race" for 300 updates, "quick" for 100.

            if RUN_MODE not in ("quick", "race"):
                raise ValueError('Choose "quick" or "race".')
            UPDATES = 100 if RUN_MODE == "quick" else 300
            puzzle = make_puzzle(TASK, "play", PUZZLE_INDEX, SEED)
            display_round(puzzle)
            """,
        ),
        code(
            "play-answer",
            """
            YOUR_ANSWER = ""  # Paste your answer between the quotes.

            if YOUR_ANSWER.strip():
                display_round(puzzle, YOUR_ANSWER)
            else:
                print("Enter your answer in YOUR_ANSWER, then run this cell again.")
            """,
        ),
        markdown(
            "coach-intro",
            """
            ## 2. How distillation works on a wrong PIN

            On a different lock, the student tried `20384` and scored zero.
            Which digit would you encourage it to try again?

            1. **The student guesses.** It picks each digit using the clues and what
               it has already written. This is *on-policy* because the student
               practices on its own attempts.
            2. **The teacher scores those choices.** Both models see the same clues
               and preceding digits. The teacher stays frozen, so its weights never change.
            3. **The student learns.** A digit the teacher considers more likely than
               the student gets a positive signal. A less likely one gets a negative
               signal. Only the student updates its weights.

            Run the cell. Start with **3** after `20`. Before selecting **8** after
            `203`, predict whether the teacher will still encourage the student.
            """,
        ),
        code(
            "coach",
            """
            from lab.lesson import coach

            coach()
            """,
        ),
        markdown(
            "predict",
            """
            ### One PIN, two different lessons

            After `20`, the teacher assigned **67.5%** to `3` and the student assigned
            **42.8%**. After `203`, the student was confident about `8` but the
            teacher gave it **less than 0.1%**. We rescored the recorded guess using
            the original model weights.

            **Teacher signal** = `ln(teacher probability / student probability)`

            The natural log turns equal probabilities into zero. For `3` the signal
            was **+0.45**. For `8` it was **−10.00**. This is how one wrong answer can
            tell the student which choices to repeat and which to reconsider.

            **Compare with GRPO.** Group Relative Policy Optimization uses the game
            reward minus the group average in this lab. All eight attempts scored
            zero, so that difference was zero for every digit. Open the optional
            scorecard above to try a group with different scores.

            **Predict the result.** Will the distilled student solve more of the
            128 unseen puzzles after 60 updates? Enter `"distillation"`, `"grpo"`
            or `"tie"` below.
            """,
        ),
        code(
            "prediction",
            """
            PREDICTION = ""  # "distillation", "grpo" or "tie"
            """,
        ),
        markdown(
            "preflight",
            """
            ## 3. Train with a teacher on AMD GPUs

            With `RUN_GPU = True`, the next cell checks the AMD host. Then watch
            the original student and teacher try your puzzle. In Prism Lock, both
            receive the same `Final PIN: ` prefix and supply all five digits.
            With `RUN_GPU = False`, skip ahead to **Check your prediction** after
            running the setup cell.

            To measure what the teacher adds, run the reward-only baseline first.
            Then start distillation from the same original weights. Both runs use
            the same puzzle stream and budget. Race runs 300 updates per student.
            Quick runs 100 with a shorter learning-rate schedule.
            """,
        ),
        code(
            "gpu-setup",
            """
            lab = None
            if RUN_GPU:
                from lab.workshop import Workshop

                lab = Workshop(task=TASK, seed=SEED, steps=UPDATES)
                lab.preflight()
            else:
                print("GPU cells are paused. Set RUN_GPU = True to train on AMD GPUs.")
            """,
        ),
        code(
            "preview",
            """
            if lab is not None:
                lab.preview(puzzle)
            """,
        ),
        markdown(
            "grpo",
            """
            ### Establish the GRPO baseline

            Train without the teacher. For a matched budget both runs keep tied
            groups, which TitanRL usually drops for GRPO.
            """,
        ),
        code(
            "grpo-train",
            """
            if lab is not None:
                lab.train("grpo")
            """,
        ),
        markdown(
            "opd",
            """
            ### Train the student with on-policy distillation

            Each sampled token now gets its own teacher signal in place of the
            game-based advantage. The clipped loss uses that signal to guide the
            student’s update. The [recipe](lab/recipe.py) sets `kl_coef=1.0` for
            the teacher and `reward_advantage_coef=0.0` for the game score.
            We still measure exact solves to see what the student learned.
            """,
        ),
        code(
            "opd-train",
            """
            if lab is not None:
                lab.train("opd")
            """,
        ),
        markdown(
            "compare",
            """
            ## 4. Check your prediction

            Compare exact solves at update 60. Then look at the live curves. Did the
            same student lead by elapsed time? The teacher adds work to each update.

            For Prism Lock, the first goal is **32 of 128 solves twice in a row**.
            We check every 20 updates. The clock includes startup and evaluation.
            """,
        ),
        code(
            "comparison",
            """
            from lab.lesson import check_prediction

            if lab is not None:
                check_prediction(PREDICTION, lab.rows)
                lab.compare()
                tokens = lab.explain_tokens()
            elif TASK == "prism":
                check_prediction(PREDICTION)
            else:
                print("The saved comparison is for Prism Lock. Train to check this game.")
            """,
        ),
        markdown(
            "try-one-token",
            """
            ### Find a teacher signal in your own run

            Pick a token from the table above and predict the sign before changing
            `ROW`. Can you find a guess where the teacher encouraged one token and
            discouraged another, as it did for `20384`? The table rescores your samples
            with the original checkpoints. Live training also accounts for how old
            each sample is. [See the update math](docs/experiment.md#where-the-signal-comes-from).
            """,
        ),
        code(
            "token-math",
            """
            ROW = 1  # 1 = first displayed token. Try 2 or 3 as well.

            if lab is not None:
                from math import exp

                if 1 <= ROW <= len(tokens):
                    token = tokens[ROW - 1]
                    student = token["student_logprob"]
                    teacher = token["teacher_logprob"]
                    print(
                        f"Token {token['text']!r} at position {token['position']} · {len(tokens)} rows available"
                    )
                    print(f"Student {exp(student):.2%}   Teacher {exp(teacher):.2%}")
                    print(
                        f"Teacher signal = {teacher:.4f} − ({student:.4f}) = {teacher - student:+.4f}"
                    )
                else:
                    print(f"Choose a row from 1 to {len(tokens)}.")
            """,
        ),
        markdown(
            "challenge",
            """
            ## 5. Open the exit lock

            The exit has a fresh puzzle. Solve it yourself, then see whether the
            distilled student can escape. Compare its answer with the baseline.
            Change `CHALLENGE_INDEX` to try another puzzle.
            """,
        ),
        code(
            "new-puzzle",
            """
            CHALLENGE_INDEX = PUZZLE_INDEX + 1
            challenge = make_puzzle(TASK, "play", CHALLENGE_INDEX, SEED)
            display_round(challenge, label="Exit challenge")
            """,
        ),
        code(
            "new-answer",
            """
            CHALLENGE_ANSWER = ""  # Try the new puzzle before running the models.

            if CHALLENGE_ANSWER.strip():
                display_round(challenge, CHALLENGE_ANSWER, label="Your replay")
            else:
                print("Enter your answer in CHALLENGE_ANSWER, then run this cell again.")
            """,
        ),
        code(
            "model-replay",
            """
            if lab is not None:
                lab.challenge(challenge)
            """,
        ),
        markdown(
            "bonus",
            """
            ### Bonus for Prism Lock · Would the vault open?

            In a separate Quick run, the first reply at the last check was
            `'5 8 4 2 7'`. The vault expected `'58427'`. How many of the 128
            puzzles would it have solved if the keypad ignored the four spaces?

            Make a prediction. Run the next cell to replay saved answers from that
            experiment, then try `ATTEMPT = 3`. Does the same fix still work?

            Only five digits separated by single spaces qualify. Official scores stay unchanged.
            """,
        ),
        code(
            "keypad-retry",
            """
            if TASK == "prism":
                from lab.spacing import inspect_spacing

                ATTEMPT = 1  # Pick a saved answer from 1 to 128.
                inspect_spacing(lab.rows if lab is not None else None, attempt=ATTEMPT)
            """,
        ),
        markdown(
            "more-games",
            """
            ## Try another room

            Change `CHALLENGE_INDEX` above to play again with both trained students.
            To try a different game, set `TASK` at the top and rerun from there.
            Set `RUN_GPU = False` to try all the games without more training.

            | Setting | Mission |
            | --- | --- |
            | `prism` | **Prism Lock** · Deduce a five-digit key from scrambled pairs |
            | `keypad` | **Vault Code** · Match seven colors to digits using a visible key |
            | `night` | **Midnight Vault** · Track a nine-digit sequence with repeats |
            | `loot` | **Treasure Sweep** · Collect the digits on the gold chests |
            | `monster` | **Monster Match** · Choose the strongest move |
            | `vault` | **Vault Run** · Collect a key and escape a maze |
            | `cipher` | **Cipher Heist** · Decode a secret message |

            Vault Run and Cipher Heist challenge even the teacher. Try them to explore
            what happens when the mentor also struggles.
            """,
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "title": TITLE,
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "file_extension": ".py"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=MISSIONS, default="prism")
    path = ROOT / "Distillation_Lab.ipynb"
    path.write_text(
        json.dumps(
            make_notebook(parser.parse_args().task), indent=1, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
