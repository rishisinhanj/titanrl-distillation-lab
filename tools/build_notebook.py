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


def make_notebook(task="prism"):
    default_mode = "race" if task == "prism" else "quick"
    cells = [
        markdown(
            "start",
            f"""
            # {MISSIONS[task]} · Can you beat the student?

            First, solve a puzzle and coach a small model. Then train two copies of
            Qwen3-1.7B on AMD GPUs and see which one learns faster.

            **Run one cell at a time with Shift+Enter.** The lesson uses no GPUs.
            On a laptop, set `RUN_GPU = False` for offline play and a saved Prism Lock
            comparison. [Set up the AMD host](SETUP.md) before the live session.

            ## 1. Play a round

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
            ## 2. Can a wrong answer teach the student anything?

            Run the next cell and pick an answer to each question. We took a guess
            from another Prism Lock puzzle and rescored it with the original student
            and teacher. These are saved probabilities. No model is running yet.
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
            **Why the difference?** GRPO ranks whole guesses by game score.
            On-policy distillation lets the student try a PIN, then asks a frozen
            Qwen3-8B teacher to score each digit. If the teacher gives a digit higher
            probability than the student, the signal is positive. The teacher can
            encourage one digit and discourage another in the same wrong PIN.

            **Make a prediction.** Who will solve more of the 128 unseen puzzles after
            60 training updates? Enter `"distillation"`, `"grpo"` or `"tie"` below.
            You’ll check your pick against the results.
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
            ## 3. Start the AMD workshop

            With `RUN_GPU = True`, the next cell checks the AMD host. Then watch
            the original student and teacher try your puzzle. In Prism Lock, both
            receive the same `Final PIN: ` prefix and supply all five digits.
            With `RUN_GPU = False`, skip ahead to **Check your prediction** after
            running the setup cell.

            Train both students in order. They start from the same weights with the
            same puzzle stream and update budget. Race runs 300 updates per student.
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
            ### Train the first student with GRPO

            The game rewards exact solves. PIN games also give partial credit for
            matching digits. A guess above the group average gets a positive advantage.
            This comparison keeps tied groups for both methods. TitanRL normally
            drops them for GRPO.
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
            ### Train a fresh student with on-policy distillation

            The student samples its own guesses. This time the teacher’s feedback
            drives the update. We still record game scores, but they have zero
            weight in training. The teacher stays frozen throughout.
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
            ### Try the same calculation on your live run

            Change `ROW` to inspect a token above. The table rescores your student’s
            actual guesses with the original checkpoints. The signal is the teacher’s
            log probability minus the student’s. A positive sign encourages the token.
            The live trainer also accounts for how old the guess is.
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
            ## 5. Try a fresh puzzle

            Run the next cell to reveal a fresh puzzle. Try an answer before you
            compare it with the two trained students. Change `CHALLENGE_INDEX` to swap puzzles.
            """,
        ),
        code(
            "new-puzzle",
            """
            CHALLENGE_INDEX = PUZZLE_INDEX + 1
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
    parser.add_argument("--task", choices=MISSIONS, default="prism")
    path = ROOT / "Distillation_Lab.ipynb"
    path.write_text(
        json.dumps(
            make_notebook(parser.parse_args().task), indent=1, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
