"""System One request shapes (TypeSafe-compatible), mirroring kev/api.py in github.com/jaredpalmer/kev.

The gateway validates requests here before routing, so every backend sees well-formed input.
Responses are validated loosely (answers keyed by question id, each with a matching `type`) and
otherwise passed through, so backend-specific extras survive.
"""
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, model_validator

JSONContent = Union[str, dict, list, int, float, bool, None]
MAX_OPTIONS = 255


class Noul(BaseModel):
    type: Literal["noul"]
    instructions: JSONContent = None
    criteria: dict[str, JSONContent] | None = None


class Choice(BaseModel):
    type: Literal["choice"]
    instructions: JSONContent = None
    criteria: dict[str, JSONContent]

    @model_validator(mode="after")
    def _check(self):
        if not 1 <= len(self.criteria) <= MAX_OPTIONS:
            raise ValueError(f"criteria must have 1..{MAX_OPTIONS} options")
        return self


class Score(BaseModel):
    type: Literal["score"]
    instructions: JSONContent = None
    criteria: list[JSONContent] = Field(min_length=1, max_length=MAX_OPTIONS)


Question = Union[Noul, Choice, Score]


class SystemOneRequest(BaseModel):
    state: JSONContent
    model: str | None = None
    questions: dict[str, Question] = Field(min_length=1)


class BadBackendResponse(ValueError):
    """The backend answered, but not with a System One body."""


def check_response(body: Any, req: SystemOneRequest) -> dict:
    """Raise BadBackendResponse unless `body` answers every question with the right type."""
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        raise BadBackendResponse("response has no `answers` object")
    for qid, q in req.questions.items():
        a = body["answers"].get(qid)
        if not isinstance(a, dict):
            raise BadBackendResponse(f"no answer for question {qid!r}")
        if a.get("type") != q.type:
            raise BadBackendResponse(f"answer {qid!r} has type {a.get('type')!r}, expected {q.type!r}")
    return body
