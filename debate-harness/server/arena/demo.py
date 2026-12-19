"""Demo models, for working on the page without a GPU: DEBATE_DEMO=1 adds three canned debaters and a judge that
write their words out a few at a time, as a model streams, quoting the surveillance cards. Nothing else changes, and
they are off unless asked for."""
import json
import re
import time

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

PRO = ("Mass surveillance treats every citizen as a suspect. Card [#941] warns that it could lead to "
       "“a surveillance state, an electronic police state, or a totalitarian state”. That is not a risk worth taking. "
       "Once the machinery exists, it is used: card [#193] shows that after September 11 “mass surveillance capabilities "
       "grew immensely”. Ban it, and keep targeted warrants for real suspects.")
CON = ("Banning mass surveillance throws away a tool that keeps people safe. The answer to abuse is oversight, not a ban. "
       "Card [#1011] reminds us that the data already exists: “many aspects of life are now captured and stored in digital form”. "
       "Courts and legislatures can watch the watchers.")
ASK = "If oversight works, why did card [#193] say “the power to bypass the FISA Court” was granted?"
ANSWER = "Because the law was badly written. Rewrite it; don't throw away the tool."


class Canned(GenericFakeChatModel):
    """Writes its answer word by word, a little at a time."""
    side: str = "pro"
    pace: float = 0.04

    def _generate(self, messages, stop=None, run_manager=None, **kw):        # judges are asked with invoke()
        text = "".join(c.message.content for c in self._stream(messages, stop, run_manager, **kw))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(self, messages, stop=None, run_manager=None, **kw):
        prompt = messages[-1].content if messages else ""
        turn = prompt.rsplit("Your turn:", 1)[-1]
        if "you are the judge" in turn:
            text = json.dumps({"reason": "PRO tied its harms to the cards; CON never showed oversight working.",
                               "pro_on_side": True, "con_on_side": True, "points": [], "winner": "pro"})
        elif re.search(r"Ask .* question", turn):
            text = ASK
        elif "has just asked you a question" in turn:
            text = ANSWER
        else:
            text = PRO if self.side == "pro" else CON
        for word in re.findall(r"\S+\s*", text):
            time.sleep(self.pace)
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))


def models() -> dict:
    return {"demo:pro": Canned(messages=iter([]), side="pro"), "demo:con": Canned(messages=iter([]), side="con"),
            "demo:judge": Canned(messages=iter([]), side="pro", pace=0.0)}
