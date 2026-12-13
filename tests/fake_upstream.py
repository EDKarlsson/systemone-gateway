"""A tiny System One server (stdlib only) that stands in for kev.serve in tests.

usage: python fake_upstream.py PORT [--slow-start SECONDS]
Answers every choice with its first option, every noul with 0.7, every score with level 0.
A request whose state is "reject me" gets a 422, like kev's input gate.
A state "sleep:N" waits N seconds before answering. POST /models/unload records the model (llama-server router
shape); GET /unloaded lists what was unloaded.
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


UNLOADED: list[str] = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, {"models": [{"name": "kev-latest"}]})
        elif self.path == "/unloaded":
            self._send(200, {"unloaded": UNLOADED})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path.startswith("/models/unload"):
            UNLOADED.append(req["model"])
            return self._send(200, {"success": True})
        if isinstance(req.get("state"), str) and req["state"].startswith("sleep:"):
            time.sleep(float(req["state"].split(":", 1)[1]))
        if req.get("state") == "reject me":
            return self._send(422, {"detail": "state refused by upstream"})
        if req.get("state") == "bad400":                      # llama-server's shape for invalid input
            return self._send(400, {"error": {"code": 400, "message": "bad request", "type": "invalid_request_error"}})
        if req.get("model") == "absent":                      # llama-server router, model not in its list
            return self._send(400, {"error": {"code": 400, "message": "model 'absent' not found", "type": "invalid_request_error"}})
        if req.get("model") == "textmodel":                   # llama-server: not a decision model
            return self._send(501, {"error": {"code": 501, "message": "not a decision model"}})
        answers = {}
        for qid, q in req["questions"].items():
            if q["type"] == "choice":
                keys = list(q["criteria"])
                answers[qid] = {"type": "choice", "choice": keys[0], "confidence": 1.0,
                                "probabilities": {k: float(i == 0) for i, k in enumerate(keys)}}
            elif q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.7}
            else:
                answers[qid] = {"type": "score", "score": 0.0, "probabilities": {"0": 1.0}}
        self._send(200, {"model": req["model"], "answers": answers, "upstream_saw_model": req["model"],
                         "upstream_saw_auth": self.headers.get("authorization"),
                         "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": 1.0})


if __name__ == "__main__":
    port = int(sys.argv[1])
    if "--slow-start" in sys.argv:
        time.sleep(float(sys.argv[sys.argv.index("--slow-start") + 1]))
    print(f"fake upstream listening on {port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
