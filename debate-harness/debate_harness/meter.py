"""Counting what each model call uses: the provider's own count where it arrives, an estimate where it can't.

A provider sends its count at the very end of a streamed answer, so a call that is cut short (a turn past its word
limit, a round stopped mid-sentence) never brings one, though what was read and written is still charged for. Those are
estimated from the text, and marked so. Debate(on_usage=...) is told of every call: turns, judges, and each retry.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

CHARS_PER_TOKEN = 4         # English prose, near enough; only for calls whose real count never came


def tokens(chars: int) -> int:
    return -(-chars // CHARS_PER_TOKEN)


def usage(asked: int, wrote: int, counted: dict | None = None, whole: bool = True) -> dict:
    """One call's tokens. `asked` and `wrote` are its characters; `counted` is the provider's count, which is the last
    word only if the call ran to its end (`whole`): some send a first part of it as the answer begins."""
    counted = counted or {}
    read, out = counted.get("input_tokens"), counted.get("output_tokens")
    exact = whole and read is not None and out is not None
    return {"input": read if read is not None else tokens(asked),
            "cached": (counted.get("input_token_details") or {}).get("cache_read") or 0,
            "output": out if exact else max(out or 0, tokens(wrote)), "estimated": not exact}


def status_of(e: BaseException) -> int | None:
    """The HTTP status an error carries, if the provider answered with one."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    if status is None and isinstance(getattr(e, "code", None), int):        # Google's API errors
        status = e.code
    return status if isinstance(status, int) else None


class Meter(BaseCallbackHandler):
    """Watches one seat's chat model. A call the provider refused outright (429, 500…) costs nothing; any other that
    failed or was hung up on is charged as far as it got."""

    def __init__(self, seat: str, told: Callable[[str, dict], None]):
        self.seat, self.told = seat, told
        self.asked: dict[Any, int] = {}
        self.lock = threading.Lock()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        with self.lock:
            self.asked[run_id] = sum(len(str(m.content)) for batch in messages for m in batch)

    def _asked(self, run_id) -> int:
        with self.lock:
            return self.asked.pop(run_id, 0)

    @staticmethod
    def _message(response):
        return next((getattr(g, "message", None) for batch in getattr(response, "generations", None) or [] for g in batch
                     if getattr(g, "message", None) is not None), None)

    def _tell(self, run_id, response, whole: bool):
        m = self._message(response)
        self.told(self.seat, usage(self._asked(run_id), len(str(m.content)) if m is not None else 0,
                                   getattr(m, "usage_metadata", None), whole))

    def on_llm_end(self, response, *, run_id, **kw):
        self._tell(run_id, response, True)

    def on_llm_error(self, error, *, run_id, response=None, **kw):
        if status_of(error) is not None:
            self._asked(run_id)
            return
        self._tell(run_id, response, False)


def metered(model: Any, seat: str, told: Callable[[str, dict], None] | None) -> Any:
    """A chat model whose calls are counted for `seat`: a copy, sharing its connections. Anything else (a function, a
    program, a person) is returned as it is: Debate estimates those itself."""
    if told is None or not isinstance(model, BaseChatModel):
        return model
    own = model.callbacks
    if own is None or isinstance(own, list):
        callbacks: Any = [*(own or []), Meter(seat, told)]
    else:
        callbacks = own.copy()
        callbacks.add_handler(Meter(seat, told))
    return model.model_copy(update={"callbacks": callbacks})
