"""Minimal trace/span model for AI pipelines.

One user request = one Trace, identified by a trace_id that every span
shares. Each pipeline stage = one Span with its own timing, attributes,
and status. That's the whole model — it is deliberately tiny so the
taxonomy (which span records what) stays the star of the show.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class SpanKind(str, Enum):
    """The five-stage taxonomy for a RAG request."""

    QUERY = "query"            # raw input, timestamp, session info
    EMBEDDING = "embedding"    # token count, latency, rate limits
    RETRIEVAL = "retrieval"    # chunks, relevance scores, top-k  <- most RAG bugs live here
    CONTEXT = "context"        # prompt assembly, context length
    GENERATION = "generation"  # in/out tokens, latency, cost


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    kind: SpanKind
    name: str
    start: float = 0.0
    end: float = 0.0
    status: str = "ok"
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) * 1000.0

    def set(self, **attrs: Any) -> "Span":
        self.attributes.update(attrs)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "kind": self.kind.value,
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "attributes": self.attributes,
        }


@dataclass
class Trace:
    name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    spans: List[Span] = field(default_factory=list)
    _stack: List[str] = field(default_factory=list, repr=False)

    @contextmanager
    def span(self, kind: SpanKind, name: str, **attrs: Any):
        s = Span(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:12],
            parent_id=self._stack[-1] if self._stack else None,
            kind=kind,
            name=name,
            attributes=dict(attrs),
        )
        self.spans.append(s)
        self._stack.append(s.span_id)
        s.start = time.perf_counter()
        try:
            yield s
        except Exception as exc:  # record, then re-raise: traces must not eat errors
            s.status = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            s.end = time.perf_counter()
            self._stack.pop()

    # -- accounting ---------------------------------------------------------

    def total_ms(self) -> float:
        roots = [s for s in self.spans if s.parent_id is None]
        return sum(s.duration_ms for s in roots)

    def cost_usd(self) -> float:
        return sum(float(s.attributes.get("cost_usd", 0.0)) for s in self.spans)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "total_ms": round(self.total_ms(), 3),
            "cost_usd": round(self.cost_usd(), 6),
            "spans": [s.to_dict() for s in self.spans],
        }


class Tracer:
    """Collects traces and exports them as JSON (one file per session)."""

    def __init__(self) -> None:
        self.traces: List[Trace] = []

    def start_trace(self, name: str) -> Trace:
        t = Trace(name=name)
        self.traces.append(t)
        return t

    def export_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump([t.to_dict() for t in self.traces], f, indent=2)
