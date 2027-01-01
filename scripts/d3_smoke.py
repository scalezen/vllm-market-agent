"""Smoke test: test if D3 model runs locally.?

    hf download vllm-sr/d3-edge
    python scripts/d3_smoke.py
    python scripts/d3_smoke.py --model vllm-sr/d3-lite --device cpu

Read the model's .py files in the Hugging Face cache before the first run:
trust_remote_code executes them.
"""

import argparse
import json
import statistics
import time
from typing import Any

import torch
from transformers import AutoModel

QUERIES = [
    "Amazon shares rise after AWS revenue beats estimates",
    "What is the overall sentiment about Alphabet across this week's headlines?",
]

QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "How should this query be handled?",
        "criteria": {
            "classify": "a label can be picked directly, e.g. which company a headline is about",
            "reason": "needs reading and judgement, e.g. overall sentiment across many headlines",
        },
    },
    "company": {
        "type": "choice",
        "instructions": "Which company is this about?",
        "criteria": {"GOOGL": "Alphabet / Google", "AMZN": "Amazon", "other": None},
    },
}


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="vllm-sr/d3-edge")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    model: Any = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = model.to(args.device).eval()
    sync(args.device)
    print(f"{args.model}: loaded in {time.perf_counter() - t0:.1f} s, dtype {model.dtype}, device {model.device}")
    if args.device == "mps":
        print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 2**30:.2f} GB")

    for query in QUERIES:
        with torch.inference_mode():
            result = model.system_one(state=query, questions=QUESTIONS)
            times = []
            for _ in range(args.runs):
                start = time.perf_counter()
                model.system_one(state=query, questions=QUESTIONS)
                sync(args.device)
                times.append(time.perf_counter() - start)
        print(f"\n{query}")
        print(json.dumps(result["answers"], indent=2))
        print(f"input tokens: {result.get('usage', {}).get('input_tokens')}")
        print(f"system_one: min {min(times) * 1e3:.1f} ms, median {statistics.median(times) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
