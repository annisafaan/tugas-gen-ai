# 20.3 Request Tracing
import time
import uuid
import json
import logging
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Any

log = logging.getLogger("tracer")


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"  # "ok" | "error"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs,
    ):
        tid = trace_id or str(uuid.uuid4())[:8]
        span = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", str(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            extra_data = {("span_name" if k == "name" else k): v for k, v in span.to_dict().items()}
            log.info("Span completed", extra=extra_data)

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]


tracer = Tracer()  # module-level singleton


# Usage in a RAG request:
def traced_rag_query(question: str, retriever, generator) -> dict:
    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, question=question[:80]) as root:
        with tracer.span("retrieve", trace_id=tid, parent_id=root.span_id) as ret:
            chunks = retriever.retrieve(question, k=5)
            ret.set("chunks_returned", len(chunks))
            ret.set("top_score", chunks[0].score if chunks else 0)

        with tracer.span("generate", trace_id=tid, parent_id=root.span_id) as gen:
            answer = generator(question, chunks)
            gen.set("answer_chars", len(answer))

        root.set("total_chunks", len(chunks))
        return {"answer": answer, "trace_id": tid}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    class DummyChunk:
        score = 0.91

    class DummyRetriever:
        def retrieve(self, q, k=5):
            time.sleep(0.02)
            return [DummyChunk()]

    res = traced_rag_query("What is tracing?", DummyRetriever(), lambda q, c: "Tracing tracks spans across steps.")
    print("Trace spans:", [s.to_dict() for s in tracer.get_trace(res["trace_id"])])
