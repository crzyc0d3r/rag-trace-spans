"""Console rendering + anomaly flagging for collected traces."""
from __future__ import annotations

from collections import defaultdict
from typing import List

from .spans import SpanKind, Trace

LOW_RELEVANCE_THRESHOLD = 0.25


def print_trace(trace: Trace) -> None:
    print(f"\nTRACE {trace.trace_id}  \"{trace.name}\"  "
          f"total={trace.total_ms():.1f} ms  cost=${trace.cost_usd():.6f}")
    by_parent = defaultdict(list)
    for s in trace.spans:
        by_parent[s.parent_id].append(s)

    def walk(parent_id, depth):
        for s in by_parent.get(parent_id, []):
            marker = "!" if s.status != "ok" else " "
            keys = ", ".join(
                f"{k}={_short(v)}" for k, v in list(s.attributes.items())[:4]
            )
            print(f" {marker}{'  ' * depth}[{s.kind.value:<10}] {s.name:<22} "
                  f"{s.duration_ms:7.1f} ms  {keys}")
            walk(s.span_id, depth + 1)

    walk(None, 0)


def _short(v, n: int = 42):
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def flag_anomalies(traces: List[Trace]) -> List[str]:
    """The checks that catch the classic silent RAG failures."""
    flags = []
    for t in traces:
        for s in t.spans:
            if s.kind is SpanKind.RETRIEVAL:
                scores = s.attributes.get("relevance_scores", [])
                if scores and max(scores) < LOW_RELEVANCE_THRESHOLD:
                    flags.append(
                        f"trace {t.trace_id} \"{t.name}\": retrieval max relevance "
                        f"{max(scores):.2f} < {LOW_RELEVANCE_THRESHOLD} "
                        f"(top-k={s.attributes.get('top_k')}) -> answer likely ungrounded"
                    )
            if s.status != "ok":
                flags.append(f"trace {t.trace_id}: span {s.kind.value} status={s.status}")
    return flags


def summarize(traces: List[Trace]) -> None:
    print("\n" + "=" * 74)
    print(f"SESSION SUMMARY  ({len(traces)} traces)")
    print("=" * 74)
    lat = defaultdict(list)
    for t in traces:
        for s in t.spans:
            lat[s.kind].append(s.duration_ms)
    for kind in SpanKind:
        vals = lat.get(kind, [])
        if vals:
            print(f"  {kind.value:<10} avg {sum(vals)/len(vals):7.1f} ms   "
                  f"max {max(vals):7.1f} ms   n={len(vals)}")
    total_cost = sum(t.cost_usd() for t in traces)
    print(f"  total session cost: ${total_cost:.6f}")

    flags = flag_anomalies(traces)
    if flags:
        print("\n  ANOMALIES:")
        for f in flags:
            print(f"   ! {f}")
    else:
        print("\n  no anomalies flagged")
