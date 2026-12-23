"""Request bodies."""
from typing import Annotated, Literal

from ninja import Schema
from pydantic import Field, field_validator

from debate_harness.formats import FORMATS

Spec = Field(min_length=1, max_length=120)


class DebateIn(Schema):
    motion: str = Field(min_length=3, max_length=1000)
    format: str = "ld"
    pro: list[str] = Field(min_length=1, max_length=2)       # per seat: "human", or a model from GET /api/models
    con: list[str] = Field(min_length=1, max_length=2)
    judges: list[str] = Field(default_factory=list, max_length=5)
    first: Literal["pro", "con"] = "pro"
    cards: str | None = Field(None, max_length=120)          # a card set from GET /api/cards
    card_limit: int = Field(40, ge=1, le=120)                # the cards most relevant to the motion: the round's pool
    per_turn: int = Field(4, ge=0, le=12)                    # each turn gets this many from the pool; 0: all, every turn
    speak: bool = True                                       # read the models' turns aloud
    listen: bool = True                                      # people speak their turns
    voice_speed: float = Field(1.0, ge=0.6, le=1.8)
    sound: bool = True                                       # the page starting it plays sound (it isn't muted)

    @field_validator("format")
    @classmethod
    def known_format(cls, v: str) -> str:
        if v not in FORMATS:
            raise ValueError(f"no format {v!r}: one of {', '.join(FORMATS)}")
        return v


class TeamCard(Schema):
    """A card as a team's server sends it: its words exactly, since every quote in the round is checked against them."""
    id: int = Field(ge=1)
    title: str = Field("", max_length=4_000)
    cite: str = Field("", max_length=4_000)
    text: str = Field(min_length=1, max_length=100_000)
    file: str | None = Field(None, max_length=300)           # "Aff …" or "Neg …" says whose card it is
    block: str | None = Field(None, max_length=300)


class TeamRoundIn(Schema):
    motion: str = Field(min_length=3, max_length=1000)
    format: str = "ld"
    side: Literal["pro", "con"]                              # the member's; the other is this server's model
    first: Literal["pro", "con"] = "pro"
    judge: bool = False
    speak: bool = True
    listen: bool = True
    cards: list[TeamCard] = Field(default_factory=list, max_length=60)

    known_format = field_validator("format")(DebateIn.known_format.__func__)


class AnswerIn(Schema):
    text: str = Field(max_length=20_000)
    turn_id: int | None = Field(None, ge=0)                  # the your_turn event this answers: a late or second send is refused


class PlayedIn(Schema):
    n: int = Field(ge=0)
    ago: float = Field(0.0, ge=0, le=600)                    # seconds since it began
    before: list[tuple[int, Annotated[float, Field(ge=0, le=600)]]] = Field(default_factory=list, max_length=200)    # those before it, not yet told of


class SoundIn(Schema):
    page: str = Field(min_length=1, max_length=40)           # a name the page gave itself
    on: bool
