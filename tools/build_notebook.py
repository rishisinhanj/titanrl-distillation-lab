"""Build the distributable lab notebook without requiring Jupyter."""

import argparse
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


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


def make_notebook(task="monster"):
    default_mode = "race" if task == "prism" else "quick"
    cells = [
        markdown(
            "start",
            f"""
            # Can you beat the student?

            Your mission is **{MISSIONS[task]}**. Solve a puzzle yourself, then watch two
            copies of the same small model learn to solve it on AMD GPUs. One gets
            game scores. One gets advice from a larger model on each token it tries.

            **Start here.** Run the settings cell and the **Play a round** cell with
            Shift+Enter. Type your guess into `YOUR_ANSWER` and run the cell to check it.

            For puzzle play alone, set `RUN_GPU = False`. For the training workshop,
            choose one mode before you start.

            - **Race** gives each student 300 updates. Which student reaches
              32 of 128 exact solves at two consecutive checks first? Does it still lead at the end?
            - **Quick** gives each student 100 updates. Look for early learning.
              One or both students might finish before confirming the target.

            For live training, follow the repository's AMD setup instructions and
            select the Python kernel from that environment.
            """,
        ),
        code(
            "settings",
            f"""
            from lab.tasks import make_puzzle
            from lab.visuals import display_lab_header, display_round

            # Change these settings here, then rerun the cells below.
            # Prism Lock ("prism"), Vault Code ("keypad"), Midnight Vault ("night"),
            # Treasure Sweep ("loot"), Vault Run ("vault"), Monster Match ("monster"),
            # or Cipher Heist ("cipher").
            TASK = "{task}"
            RUN_MODE = "{default_mode}"  # "race" for 300 updates, "quick" for 100.
            SEED = 42
            PUZZLE_INDEX = 0
            RUN_GPU = True  # Set False to play without launching GPU training.

            if RUN_MODE not in ("quick", "race"):
                raise ValueError('Choose "quick" or "race".')
            UPDATES = 100 if RUN_MODE == "quick" else 300
            display_lab_header()
            """,
        ),
        markdown(
            "play",
            """
            ## 1. Play a round

            Follow the mission brief in the next cell. In Prism Lock, try to solve it
            before opening the hint. Keep any leading zero when you enter a PIN.

            For another round, change `PUZZLE_INDEX` and rerun the settings and puzzle cells.
            """,
        ),
        code(
            "play-display",
            """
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
            "preflight",
            """
            ## 2. Check the AMD GPU setup

            With the AMD environment prepared, use `RUN_GPU = True` in settings,
            then run preflight. The preview shows how the original student and
            teacher tackle your puzzle. For Prism Lock, both models start their
            response after the same words, `Final PIN: `. This cue gives them the
            format. They must supply every digit themselves.

            Run the two training cells in order. The pair uses the same initial
            student checkpoint, task, seed, and planned rollout budget. Each arm
            produces its own checkpoint for replay. You can retry a failed training
            cell without rerunning the other method.

            Both modes start fresh. Race spreads the learning-rate decay across 300
            updates, so the first 100 updates can differ from a Quick run.

            The preview and final challenge use Transformers. The training chart
            uses live TitanRL generation throughout. Greedy outputs can differ
            slightly between the two runtimes.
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
            ## 3. Train with task rewards

            In GRPO, the game scores each complete attempt. An attempt above its
            group’s average reward gets a positive reward advantage. A group
            whose rewards are all equal supplies zero reward advantage.

            In the PIN games, GRPO gets partial credit for matching digits.
            In Prism Lock, a PIN with four correct digits earns the same reward
            regardless of which digit was wrong. The chart counts only exact solves.
            Can you predict what happens if all eight attempts tie?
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
            ## 4. Train with a frozen teacher

            In on-policy distillation, the student samples its own attempts and a
            frozen teacher scores each chosen token in context. If the teacher
            assigns that token a higher probability than the student, the teacher
            signal is positive. That gives the student feedback even when every
            attempt in a group earns the same task reward.

            This run uses pure distillation. The game still records scores for
            comparison, but its reward has zero weight in the update. The teacher
            never supplies a solution for the student to copy.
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
            ## 5. Compare the runs

            Compare exact solves for the original student and both trained students
            on the same held-out puzzles. In Prism Lock and Vault Code, the first
            milestone is 25% (32 of 128). The second is 50% (64 of 128).
            Each needs two qualifying checks in a row. The time shown is the second
            check and includes model startup and evaluation.

            Compare how soon each student hit the milestone with how many locks
            it opened at the end. If a student never confirmed a milestone, its
            finish time is unknown. **Valid after** counts answers in the required
            format at the last check. How many were valid but wrong? Then pick
            a token in the table below. Would the teacher encourage it or discourage it?

            The trace replays the sampled token IDs with the original student and
            teacher. It illustrates the calculation. The live trainer can be a few
            updates ahead of the model that generated the attempt. The reward
            advantages shown here have zero weight in the distillation run.
            """,
        ),
        code(
            "comparison",
            """
            if lab is not None:
                lab.compare()
                tokens = lab.explain_tokens()
            """,
        ),
        markdown(
            "try-one-token",
            """
            ### Zoom in on one decision

            Pick a row from the sampled tokens above. Imagine the student and teacher
            each had 100 tries to predict the next token after that same prefix.
            Which one would pick the displayed token more often?

            Change `ROW` below and run this cell again. A log probability is just a
            probability on a different scale. `exp` turns it back into a probability.
            Subtracting the two log probabilities gives the signed teacher signal.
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
            "bonus",
            """
            ### Bonus for Prism Lock · Would the vault open?

            A distilled student got **zero** exact solves on its final check. Its first reply there was
            `'5 8 4 2 7'`. The vault expected `'58427'`. How many of the 128
            puzzles would it have solved if the keypad ignored the four spaces?

            Make a prediction. Run the next cell to replay saved answers from that
            experiment, then try `ATTEMPT = 3`. Does the same fix still work?

            This retry accepts exactly five digits separated by single spaces.
            It leaves other formats alone. We added it after seeing the failure.
            Training, official scores and milestone times stay unchanged.
            If you trained your own models, their results appear separately.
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
            "challenge",
            """
            ## 6. Try a fresh puzzle

            Run the next cell to reveal a fresh puzzle. Try an answer before you
            compare it with the two trained students. Change `CHALLENGE_INDEX` to swap puzzles.
            """,
        ),
        code(
            "new-puzzle",
            """
            CHALLENGE_INDEX = 1
            challenge = make_puzzle(TASK, "play", CHALLENGE_INDEX, SEED)
            display_round(challenge, label="Final challenge")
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
            "more-games",
            """
            ## Want another round?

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
    parser.add_argument("--task", choices=MISSIONS, default="monster")
    path = ROOT / "Distillation_Lab.ipynb"
    path.write_text(
        json.dumps(
            make_notebook(parser.parse_args().task), indent=1, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
