"""A deliberately small RAG pipeline, fully instrumented with spans.

No external services: embeddings are hashed bag-of-words vectors,
retrieval is cosine top-k over an in-memory corpus, and the "LLM" is a
deterministic template. Latencies are simulated. The point is the
instrumentation pattern, which transfers 1:1 to a real stack — every
stage runs inside a span and records the attributes you will want when
(not if) a request goes wrong.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, List, Tuple

from tracing import SpanKind, Trace, Tracer

EMBED_DIM = 256
PRICE_IN_PER_1K = 0.0005   # imaginary $/1k input tokens
PRICE_OUT_PER_1K = 0.0015  # imaginary $/1k output tokens

# Tiny stopword list so hashed similarity reflects content words, not glue.
STOPWORDS = frozenset(
    "the a an is are was to of for in on and or does do how what with "
    "that it so its up best".split()
)

CORPUS: Dict[str, str] = {
    "kv-cache": "The KV cache stores attention keys and values of previous tokens "
                "so decoding reuses them instead of recomputing attention each step.",
    "paged-attention": "Paged attention allocates the KV cache in fixed-size blocks, "
                       "reducing memory fragmentation and enabling higher batch sizes.",
    "speculative": "Speculative decoding drafts several tokens with a small model and "
                   "verifies them in one pass with the large model to cut latency.",
    "quantization": "Quantization compresses model weights to low-bit integers, "
                    "trading a little accuracy for large memory and bandwidth savings.",
    "lora": "LoRA fine-tunes low-rank adapter matrices while freezing base weights, "
            "which makes training cheap and adapters easy to swap.",
    "rag-basics": "Retrieval augmented generation fetches relevant documents and adds "
                  "them to the prompt so the model can ground its answer in evidence.",
    "chunking": "Chunk size controls retrieval granularity: chunks too large dilute "
                "relevance, chunks too small lose the surrounding context.",
    "reranking": "A cross-encoder reranker rescores the retriever's candidates jointly "
                 "with the query, usually lifting precision at the top ranks.",
}

SYSTEM_PROMPT = "Answer using ONLY the provided context. Cite chunk ids."


def _tokens(text: str) -> int:
    return max(1, len(text.split()))


def embed(text: str) -> List[float]:
    """Deterministic hashed bag-of-words embedding (stands in for an API call)."""
    vec = [0.0] * EMBED_DIM
    for word in text.lower().replace("?", "").replace(",", "").split():
        if word in STOPWORDS:
            continue
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % EMBED_DIM] += 1.0 if (h >> 8) % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class RagPipeline:
    def __init__(self, tracer: Tracer, top_k: int = 3):
        self.tracer = tracer
        self.top_k = top_k
        self.doc_vecs = {doc_id: embed(text) for doc_id, text in CORPUS.items()}

    # each stage is a method so the span placement is easy to see -----------

    def _embed_query(self, trace: Trace, query: str) -> List[float]:
        with trace.span(SpanKind.EMBEDDING, "embed-query") as s:
            time.sleep(0.004)  # simulated embedding-API latency
            vec = embed(query)
            s.set(model="hash-bow-64", token_count=_tokens(query),
                  rate_limited=False)
        return vec

    def _retrieve(self, trace: Trace, qvec: List[float]) -> List[Tuple[str, float]]:
        with trace.span(SpanKind.RETRIEVAL, "cosine-top-k") as s:
            time.sleep(0.002)
            scored = sorted(
                ((doc_id, cosine(qvec, dvec)) for doc_id, dvec in self.doc_vecs.items()),
                key=lambda p: p[1], reverse=True,
            )[: self.top_k]
            s.set(top_k=self.top_k,
                  chunk_ids=[d for d, _ in scored],
                  relevance_scores=[round(sc, 3) for _, sc in scored],
                  index_size=len(CORPUS))
        return scored

    def _build_context(self, trace: Trace, hits: List[Tuple[str, float]]) -> str:
        with trace.span(SpanKind.CONTEXT, "assemble-prompt") as s:
            chunks = [f"[{doc_id}] {CORPUS[doc_id]}" for doc_id, _ in hits]
            context = SYSTEM_PROMPT + "\n\n" + "\n".join(chunks)
            s.set(num_chunks=len(chunks), context_chars=len(context),
                  context_tokens=_tokens(context), system_prompt=SYSTEM_PROMPT[:40])
        return context

    def _generate(self, trace: Trace, context: str, query: str) -> str:
        with trace.span(SpanKind.GENERATION, "mock-llm") as s:
            time.sleep(0.008)  # simulated decode time
            top_chunk = context.split("\n")[2] if context.count("\n") >= 2 else ""
            answer = (f"Based on {top_chunk.split(']')[0].strip('[')}: "
                      f"{top_chunk.split(']')[-1].strip()}" if top_chunk
                      else "I could not find grounded evidence to answer that.")
            tin, tout = _tokens(context) + _tokens(query), _tokens(answer)
            s.set(model="mock-llm-v0", input_tokens=tin, output_tokens=tout,
                  cost_usd=round(tin / 1000 * PRICE_IN_PER_1K
                                 + tout / 1000 * PRICE_OUT_PER_1K, 6))
        return answer

    def answer(self, query: str, session_id: str) -> Tuple[str, Trace]:
        """One user request -> one trace with the five-span taxonomy."""
        trace = self.tracer.start_trace(query[:48])
        with trace.span(SpanKind.QUERY, "user-request") as s:
            s.set(raw_input=query, session_id=session_id,
                  received_at=time.time())
            qvec = self._embed_query(trace, query)
            hits = self._retrieve(trace, qvec)
            context = self._build_context(trace, hits)
            answer = self._generate(trace, context, query)
            s.set(answer_preview=answer[:60])
        return answer, trace
