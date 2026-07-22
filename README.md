# rag-trace-spans

A minimal, dependency-free trace/span observability layer for RAG pipelines, built around a five-span taxonomy — **query, embedding, retrieval, context, generation** — plus a toy-but-fully-instrumented RAG pipeline that shows the model catching a real failure mode.

## What this is and why

A RAG request that returns a bad answer tells you nothing about *which stage* failed: was the query malformed, the embedding rate-limited, the retrieval irrelevant, the context assembled wrong, or the generation hallucinated? Logs scattered across stages can't answer that, because they don't share an identity.

Traces and spans fix the attribution problem. One user request = one **trace** with a unique trace ID. Every pipeline stage = one **span** carrying that trace ID, its own timing, status, and stage-specific attributes:

| Span | Records | Typical bugs it exposes |
|---|---|---|
| **query** | raw input, timestamp, session id | malformed/empty inputs, session mixups |
| **embedding** | model, token count, latency, rate-limit flags | provider latency spikes, throttling |
| **retrieval** | chunk ids, relevance scores, top-k, index size | bad chunks, low relevance, wrong k — *where most RAG problems hide* |
| **context** | number of chunks, context length, system prompt | overstuffed/truncated prompts |
| **generation** | input/output tokens, latency, cost | cost blowups, slow decodes |

Because every span carries the trace ID, you can debug attribution (walk one request end-to-end), track cost (sum span costs per request/session), and detect drift (aggregate span attributes over time). The demo shows the payoff: an off-corpus question produces a confident-looking answer, and the retrieval span's low relevance scores are what expose it as ungrounded.

## Code map

| File | Responsibility |
|---|---|
| `tracing/spans.py` | The data model: `SpanKind` (five-stage taxonomy), `Span`, `Trace` (context-manager span API, nesting via a span stack, error capture), `Tracer` (session collection + JSON export). |
| `tracing/viewer.py` | Console tree renderer per trace, session summary (latency by span kind, total cost), and `flag_anomalies` (low-relevance retrievals, errored spans). |
| `ragdemo/pipeline.py` | Toy RAG pipeline: hashed bag-of-words embeddings, cosine top-k over an in-memory corpus, prompt assembly, deterministic mock LLM with simulated latency/cost — every stage wrapped in its span. |
| `demo.py` | Runs two grounded queries + one off-corpus query, prints span trees, flags the anomaly, exports `traces.json`. |

How the pieces fit: `ragdemo` knows nothing about rendering and `tracing` knows nothing about RAG — the pipeline just opens spans and sets attributes; the viewer and exporter consume whatever was collected.

```mermaid
flowchart LR
    U[user query] --> Q
    subgraph trace [one Trace - shared trace_id]
        Q[query span] --> E[embedding span]
        E --> R[retrieval span]
        R --> C[context span]
        C --> G[generation span]
    end
    G --> A[answer]
    trace -->|spans + attributes| T[Tracer]
    T --> V[console viewer<br/>+ anomaly flags]
    T --> J[traces.json<br/>collector-ready]
```

## Run it

```bash
python demo.py            # no dependencies; Python 3.9+
```

You'll see one span tree per query, a session summary with per-stage latency and total cost, an `ANOMALIES` block flagging the off-corpus query's low-relevance retrieval, and a `traces.json` export showing exactly what an observability backend would ingest.

## References (upstream implementation)

This repo is a from-scratch teaching version of the pattern. For production use, the open-source [Opik](https://github.com/comet-ml/opik) project implements the same trace/span model with a full backend and UI — `pip install opik`, then decorate pipeline functions with `@track` to get nested traces automatically.
