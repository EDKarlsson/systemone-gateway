"""A stand-in for knowline_mlx.KnowLine: same interface, no weights. Imports a sibling module like the real one."""
import toy_sibling


class Toy:
    @classmethod
    def from_pretrained(cls, path):
        if path == "fail":
            raise RuntimeError("no weights")
        return cls()

    def decide(self, state, questions, images=None):
        if state == "invalid":
            raise ValueError("too many questions")
        out = {}
        for qid, q in questions.items():
            if q["type"] == "noul":
                out[qid] = {"type": "noul", "noul": toy_sibling.P}
            elif q["type"] == "choice":
                k = list(q["criteria"])
                out[qid] = {"type": "choice", "choice": k[-1], "probabilities": {x: float(x == k[-1]) for x in k}, "confidence": 1.0}
            else:
                out[qid] = {"type": "score", "score": 0.0, "probabilities": {"0": 1.0}}
        return out
