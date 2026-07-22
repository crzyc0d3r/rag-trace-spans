"""Run a traced RAG session: two grounded queries and one off-corpus
query, then show how the trace data pinpoints the failure.

Usage:
    python demo.py                 # prints span trees + summary, writes traces.json
    python demo.py --out my.json   # custom export path
"""
from __future__ import annotations

import argparse

from ragdemo import RagPipeline
from tracing import Tracer, print_trace, summarize

QUERIES = [
    "How does the KV cache speed up decoding?",
    "What does speculative decoding do to latency?",
    "What is the best sourdough starter for high-altitude baking?",  # off-corpus
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="traces.json")
    args = ap.parse_args()

    tracer = Tracer()
    rag = RagPipeline(tracer, top_k=3)

    for i, q in enumerate(QUERIES):
        answer, trace = rag.answer(q, session_id=f"sess-{i:03d}")
        print_trace(trace)
        print(f"   answer: {answer[:90]}")

    summarize(tracer.traces)
    tracer.export_json(args.out)
    print(f"\nexported {len(tracer.traces)} traces -> {args.out}")
    print("open the JSON to see exactly what a collector/UI would ingest.")


if __name__ == "__main__":
    main()
