"""Deterministic answers from a hash of the request: useful for client development and tests."""
import hashlib
import json

from ..schema import SystemOneRequest
from .base import Backend


def _probs(seed: str, n: int) -> list[float]:
    h = hashlib.sha256(seed.encode()).digest()
    raw = [h[i % len(h)] + 1 for i in range(n)]
    t = sum(raw)
    return [round(x / t, 4) for x in raw]


class MockBackend(Backend):
    kind = "mock"

    async def decide(self, req: SystemOneRequest) -> dict:
        state = json.dumps(req.state, sort_keys=True, default=str)
        answers = {}
        for qid, q in req.questions.items():
            seed = f"{state}|{qid}"
            if q.type == "noul":
                answers[qid] = {"type": "noul", "noul": _probs(seed, 2)[1]}
            elif q.type == "choice":
                keys = list(q.criteria)
                p = _probs(seed, len(keys))
                best = max(range(len(p)), key=p.__getitem__)
                k = len(p)
                conf = 1.0 if k == 1 else (p[best] - 1 / k) / (1 - 1 / k)
                answers[qid] = {"type": "choice", "choice": keys[best], "confidence": round(conf, 4),
                                "probabilities": dict(zip(keys, p))}
            else:
                p = _probs(seed, len(q.criteria))
                answers[qid] = {"type": "score", "score": round(sum(i * x for i, x in enumerate(p)), 4),
                                "legend": {str(i): str(c) for i, c in enumerate(q.criteria)},
                                "probabilities": {str(i): x for i, x in enumerate(p)}}
        return {"model": self.name, "answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}, "latency_ms": 0.0}
