"""A LangChain and LangGraph harness for debates between any AI models, and people.

    from debate_harness import Debate
    result = Debate(pro=["ollama:qwen3:8b", my_chat_model], con="anthropic:claude-opus-5-5",
                    judges=["ollama:qwen3:8b"], format="pf").invoke("We should ban homework")
"""
from .formats import FORMATS, Crossfire, Format, Huddle, Speech
from .graph import Ballot, Cancelled, Debate, read_ballot, render
from .models import HUMAN, fit, label, resolve, speech_of, text_of
from .output import markdown, save, verdict
from .tournament import standings, tournament

__all__ = ["FORMATS", "Ballot", "Cancelled", "Crossfire", "Debate", "Format", "HUMAN", "Huddle", "Speech", "fit", "label", "markdown",
           "read_ballot", "render", "resolve", "save", "speech_of", "standings", "text_of", "tournament", "verdict"]
