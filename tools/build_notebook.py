"""Build the distributable lab notebook without requiring Jupyter."""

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


def make_notebook():
    cells = [
        markdown(
            "start",
            """
            # Distillation Lab

            Decode a vault PIN yourself. Then train the same starting student twice
            on AMD GPUs and see what changes when it learns from a teacher.

            **Start here.** Run the settings cell and the **Play a round** cell with
            Shift+Enter. Vault Code is already selected. Type your answer into
            `YOUR_ANSWER` and run that cell to see what worked.

            For live training, follow the repository's AMD setup instructions and
            select the Python kernel from that environment.
            """,
        ),
        code(
            "settings",
            """
            from lab.tasks import make_puzzle
            from lab.visuals import display_lab_header, display_round

            # Change these settings here, then rerun the cells below.
            # Vault Code ("keypad"), Treasure Sweep ("loot"), Vault Run ("vault"),
            # Monster Match ("monster"), or Cipher Heist ("cipher").
            TASK = "keypad"
            SEED = 42
            PUZZLE_INDEX = 0
            RUN_GPU = True  # Set False to play without launching GPU training.

            display_lab_header()
            """,
        ),
        markdown(
            "play",
            """
            ## 1. Play a round

            | Game | What to enter |
            | --- | --- |
            | **Vault Code** | Look up the digit for each color and enter all seven digits in order |
            | **Treasure Sweep** | Keep the digits on GOLD chests in order and skip STONE chests |
            | **Vault Run** | A string of U, D, L, and R moves within the budget |
            | **Monster Match** | One letter from A to D |
            | **Cipher Heist** | The exact decoded phrase. Generated phrases can sound unusual. |

            Follow the mission brief, submit an answer, and use the feedback to try again.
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
            teacher tackle your puzzle.

            Run the two training cells in order. The pair uses the same initial
            student checkpoint, task, seed, and planned rollout budget. Each arm
            produces its own checkpoint for replay. You can retry a failed training
            cell without rerunning the other method.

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

                lab = Workshop(task=TASK, seed=SEED)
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

            In the two PIN games, GRPO gets partial credit for matching digits.
            A valid code with six correct digits earns the same reward regardless
            of which digit was wrong. The chart counts only exact solves.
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
            on the same held-out puzzles. Then inspect the token feedback. Can you
            find a token the teacher would boost and one it would discourage?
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
                lab.explain_tokens()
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
    path = ROOT / "Distillation_Lab.ipynb"
    path.write_text(
        json.dumps(make_notebook(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
