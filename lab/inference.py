"""Short greedy previews and calibration, isolated from each TitanRL process."""

import argparse
import json
import time
from pathlib import Path

from lab.tasks import PRISM_PREFILL, TASKS, make_puzzle, score


def rendered_prompt(tokenizer, puzzle):
    message = [{"role": "user", "content": puzzle["prompt"]}]
    prefix = tokenizer.apply_chat_template(
        message, tokenize=False, enable_thinking=False, add_generation_prompt=True
    )
    return prefix + (PRISM_PREFILL if puzzle["task"] == "prism" else "")


def predict(path, puzzles, limit=64, batch_size=32):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=limit,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.inference_mode():
        for start in range(0, len(puzzles), batch_size):
            batch = puzzles[start : start + batch_size]
            prompts = [rendered_prompt(tokenizer, puzzle) for puzzle in batch]
            inputs = tokenizer(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            ids = model.generate(**inputs, generation_config=config)
            replies = tokenizer.batch_decode(
                ids[:, inputs.input_ids.size(1) :], skip_special_tokens=True
            )
            for puzzle, reply in zip(batch, replies, strict=True):
                yield {"id": puzzle["id"], "response": reply, **score(puzzle, reply)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--input",
        type=Path,
        help="JSON list of puzzles. Otherwise run dev calibration.",
    )
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    start = time.monotonic()
    puzzles = (
        json.loads(args.input.read_text())
        if args.input
        else [
            make_puzzle(task, "dev", i, args.seed)
            for task in args.tasks
            for i in range(args.count)
        ]
    )
    with args.output.open("w") as out:
        for row in predict(args.model, puzzles, args.limit):
            print(json.dumps(row), file=out, flush=True)
    results = [json.loads(x) for x in args.output.read_text().splitlines()]
    for task in args.tasks:
        rows = [r for r in results if r["id"].startswith(task + "-")]
        if rows:
            print(
                task,
                sum(r["solved"] for r in rows),
                "/",
                len(rows),
                "solved,",
                sum(r["valid"] for r in rows),
                "valid",
                flush=True,
            )
    print(f"Greedy preview took {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
