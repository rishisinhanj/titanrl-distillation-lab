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

            Can a smaller model learn to crack a puzzle by getting feedback on each token?
            You'll solve a puzzle yourself, then use TitanRL to train and compare two runs
            of the same student, one with task rewards and one with a frozen teacher.

            For the AMD GPU run, follow the repository's setup instructions before
            you open the notebook. The game cells run locally with Python and Jupyter.
            """,
        ),
        code(
            "settings",
            """
            from lab.tasks import make_puzzle
            from lab.visuals import display_lab_header, display_round

            TASK = "vault"  # "vault", "monster", or "cipher"
            SEED = 42
            PUZZLE_INDEX = 0
            RUN_GPU = False  # Set True after provisioning the AMD GPU environment.

            display_lab_header()
            """,
        ),
        markdown(
            "play",
            """
            ## 1. Play a round

            **Vault Run** asks for moves that collect a key and reach the exit.
            **Monster Type** asks you to choose the strongest move given the battle rules.
            **Cipher Lock** asks you to decode a phrase using the clue.

            Run the next cell to reveal your puzzle. Enter your answer using the format
            in the mission brief. Change `PUZZLE_INDEX` in the settings cell for a fresh round.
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

            Set `RUN_GPU = True` in the settings cell and run that cell again. The
            preflight prepares your session and checks the prerequisites for the
            training cells. Run the remaining cells in order.

            Preview the puzzle with the original models to see what the student
            and teacher can already do.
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

            In GRPO, each sampled answer gets a task reward. A better answer
            than the other attempts in its group produces a positive advantage.
            If all answers in the group get the same reward, the group supplies
            zero reward advantage.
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

            In on-policy distillation, the student generates its own attempts.
            The teacher scores the tokens the student chose. When the teacher
            assigns a sampled token higher probability than the student does,
            that token receives a positive advantage contribution.

            Both runs start from the same student checkpoint.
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

            Read the original student and the two live runs on the same held-out
            puzzles. Compare how many each model solves and look for changes in
            the kinds of mistakes the two students make.

            In the token explanation, find a token the teacher would boost and a
            token it would discourage. What task reward would the whole answer get?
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

            Pick another puzzle number using `CHALLENGE_INDEX`. Try it yourself
            and see how the trained students handle the same prompt.
            """,
        ),
        code(
            "new-puzzle",
            """
            CHALLENGE_INDEX = 1
            challenge = make_puzzle(TASK, "play", CHALLENGE_INDEX, SEED)
            display_round(challenge, label="Final challenge")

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
    path.write_text(json.dumps(make_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
