"""Any model, as a LangChain Runnable.

  ollama:qwen3:8b                        ChatOllama
  https://host/v1?key=MY_KEY_VAR#model   ChatOpenAI pointed at any OpenAI-compatible server
  anthropic:claude-opus-5-5, ...         init_chat_model, so any LangChain provider package you install
  py:module:name                         a LangChain model or Runnable, or a function from text to text
  cmd:some program                       a program that reads the prompt on stdin and prints its answer
  human                                  a person: the debate graph pauses (a LangGraph interrupt) for them
"""
from __future__ import annotations
import importlib, os, re, shlex, subprocess, sys
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit, urlunsplit
from langchain_core.runnables import Runnable, RunnableLambda

TIMEOUT = 600               # seconds for one answer
OLLAMA_CONTEXT = 16384      # Ollama quietly drops the start of longer prompts; a Public Forum round is ~8k tokens


class Human:
    """A seat filled by a person."""
    def __repr__(self) -> str:
        return "human"


HUMAN = Human()


class NoAnswer(Exception):
    """The model said nothing usable. Worth another try."""


def resolve(model: Any) -> Runnable | Human:
    if isinstance(model, Human) or model == "human":
        return HUMAN
    if isinstance(model, Runnable):
        return model
    if callable(model):
        return RunnableLambda(lambda prompt: model(prompt.to_string()), name=label(model))
    if not isinstance(model, str):
        raise TypeError(f"Can't use {model!r} as a model: give a name, a function or a LangChain model")
    kind, _, rest = model.partition(":")
    if kind in ("http", "https"):
        return openai_compatible(model)
    if kind == "cmd" and rest:
        return RunnableLambda(program(rest), name=model)
    if kind == "py" and rest:
        module, _, name = rest.partition(":")
        if not name:
            raise ValueError(f"'{model}' should look like py:module:name")
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        return resolve(getattr(importlib.import_module(module), name))
    if not rest:
        raise ValueError(f"'{model}' doesn't say where the model is: try ollama:{model} or <provider>:{model}")
    if kind == "ollama":
        from langchain_ollama import ChatOllama
        # reasoning=False: a thinking model's private reasoning would cost minutes per speech and isn't spoken.
        return ChatOllama(model=rest, num_ctx=OLLAMA_CONTEXT, reasoning=False, client_kwargs={"timeout": TIMEOUT})
    try:
        from langchain.chat_models import init_chat_model
        return init_chat_model(model, timeout=TIMEOUT)
    except ImportError as e:
        raise ValueError(f"'{model}' needs its LangChain package: pip install langchain-{kind.replace('_', '-')} ({e})") from None


def openai_compatible(spec: str) -> Runnable:
    from langchain_openai import ChatOpenAI
    u = urlsplit(spec)
    if not u.fragment:
        raise ValueError(f"'{spec}' needs a model name after a #, like https://host/v1#model")
    key_var = parse_qs(u.query).get("key", [None])[0]
    if key_var and not os.environ.get(key_var):
        raise ValueError(f"'{spec}' needs the environment variable {key_var}, which isn't set")
    # Always pass a key: otherwise ChatOpenAI would send OPENAI_API_KEY to whatever server this is.
    return ChatOpenAI(model=u.fragment, base_url=urlunsplit((u.scheme, u.netloc, u.path, "", "")),
                      api_key=os.environ[key_var] if key_var else "none", timeout=TIMEOUT, max_retries=1,
                      use_responses_api=False)


def program(command: str) -> Callable:
    def run(prompt: Any) -> str:
        text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        p = subprocess.run(shlex.split(command), input=text, capture_output=True, text=True, timeout=TIMEOUT)
        if p.returncode:
            raise RuntimeError(f"'{command}' failed ({p.returncode}): {p.stderr.strip()[:300]}")
        return p.stdout
    return run


def label(model: Any) -> str:
    """A model's name, for the results. Debaters and judges are never told it."""
    if isinstance(model, (str, Human)):
        return str(model)
    return next((v for a in ("model", "model_name", "name", "__name__") if isinstance(v := getattr(model, a, None), str) and v),
                type(model).__name__)


def transient(e: Exception) -> bool:
    """Worth retrying: an empty answer, a dropped connection, a timeout, a busy or failing server."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    return (isinstance(e, (NoAnswer, ConnectionError, TimeoutError)) or status in (408, 409, 429)
            or (isinstance(status, int) and status >= 500) or any(w in type(e).__name__ for w in ("Connection", "Timeout")))


def text_of(out: Any) -> str:
    """The words a model said, without its private reasoning."""
    s = out if isinstance(out, str) else str(out.text) if hasattr(out, "text") else str(out)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return s.split("</think>")[-1].split("<think>")[0].strip()


# A line that starts a new turn in the transcript's own style: [PRO 2 rebuttal], [grand crossfire: CON 1 asks PRO 2]
TURN = re.compile(r"^[ *#>]*\[[^\]\n]*\b(?:PRO|CON) \d[^\]\n]*\][ *:]*$|^[ *#>]*\[(?:PRO|CON)\b[^\]\n]*\][ *:]*$"
                  r"|^\W*</?(?:transcript|notes)>\W*$|^\W*transcript:?\W*$", re.M | re.I)


def speech_of(out: Any) -> str:
    """One turn, and only one: a model that carries on as its opponent, in the transcript's style,
    must not put words in anyone else's mouth."""
    s = next((part.strip() for part in TURN.split(text_of(out)) if part.strip()), "")
    if not s:
        raise NoAnswer("the model returned no speech")
    return s


def fit(text: str, words: int) -> tuple[str, bool]:
    """Stop at the word limit, at the end of a sentence if there is one. -> (text, was it cut?)"""
    found = list(re.finditer(r"\S+", text))
    if len(found) <= words:
        return text, False
    text = text[:found[words - 1].end()]
    ends = list(re.finditer(r"(?<!^\d)(?<!^\d\d)[.!?][\"')\]]*(?=\s|$)", text, re.M))     # "4." alone is a list number
    return (text[:ends[-1].end()] if ends else text + "…"), True
