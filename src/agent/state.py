"""Durable chat state, metadata events and duplicate-message protection.

Each chat has a database owner token across awaits, including payment creation.
Tokens have no automatic expiry: a killed process requires explicit recovery
and payment reconciliation, rather than automatically repeating a charge.
Receipt contacts are private SQLite data; never serialize FlowData to LLM/logs.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.db import Database

logger = logging.getLogger(__name__)


class State(StrEnum):
    SALES = "SALES"
    AWAITING_ORDER = "AWAITING_ORDER"
    VERIFYING = "VERIFYING"
    AWAITING_PHOTO = "AWAITING_PHOTO"
    PHOTO_TRIAGE = "PHOTO_TRIAGE"
    AWAITING_CONSENT = "AWAITING_CONSENT"
    AWAITING_CONTACT = "AWAITING_CONTACT"
    AWAITING_MANAGER_EXCHANGE = "AWAITING_MANAGER_EXCHANGE"
    PAYMENT_CREATING = "PAYMENT_CREATING"
    AWAITING_PAYMENT = "AWAITING_PAYMENT"
    AWAITING_FULFILLMENT = "AWAITING_FULFILLMENT"
    MANAGER_REVIEW = "MANAGER_REVIEW"


def agent_for(state: State) -> Literal["sales", "returns_manager"]:
    return "sales" if state == State.SALES else "returns_manager"


class FlowData(BaseModel):
    state: State = State.SALES
    case_id: str | None = None
    order_id: str | None = None
    photo_id: str | None = None
    original_amount: str | None = None
    original_payment_id: str | None = Field(default=None, repr=False)
    verified: bool = False
    is_demo: bool = False
    refund_count: int = 0
    verdict: dict[str, object] | None = None
    replacement_sku: str | None = None
    quote_id: str | None = None
    top_up: str | None = None
    replacement_total: str | None = None
    customer_consented: bool = False
    manager_approved: bool = False
    contact: dict[str, str] = Field(default_factory=dict, repr=False)
    payment_id: str | None = Field(default=None, repr=False)
    payment_url: str | None = Field(default=None, repr=False)
    reason: str | None = None


class Choice(BaseModel):
    label: str
    action: str
    value: str = ""


class FlowReply(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str = Field(repr=False)
    state: State
    agent: Literal["sales", "returns_manager"]
    case_id: str | None = None
    options: tuple[Choice, ...] = ()
    payment_url: str | None = Field(default=None, repr=False)
    replayed: bool = False


@dataclass(frozen=True)
class AgentEvent:
    id: int
    case_id: str | None
    kind: str
    state: str
    from_agent: str
    to_agent: str


@dataclass
class Turn:
    shop_id: str
    customer_id: str
    message_id: str
    token: str
    data: FlowData


class FlowStore:
    def __init__(
        self, database: Database, *, event_sink: Callable[[AgentEvent], None] | None = None
    ) -> None:
        self.database = database
        self._event_sink = event_sink

    async def claim(self, shop_id: str, customer_id: str, message_id: str) -> Turn | FlowReply:
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            async with connection.execute(
                "SELECT reply_json FROM routed_messages "
                "WHERE shop_id=? AND customer_id=? AND message_id=?",
                (shop_id, customer_id, message_id),
            ) as cursor:
                previous = await cursor.fetchone()
            if previous:
                return FlowReply.model_validate_json(previous[0]).model_copy(
                    update={"replayed": True}
                )
            await connection.execute(
                "INSERT INTO sessions(shop_id,customer_id) VALUES (?,?) ON CONFLICT DO NOTHING",
                (shop_id, customer_id),
            )
            await connection.execute(
                "INSERT INTO return_flows(shop_id,customer_id,context_json) "
                "VALUES (?,?,?) ON CONFLICT DO NOTHING",
                (shop_id, customer_id, FlowData().model_dump_json()),
            )
            async with connection.execute(
                "SELECT context_json,owner_token FROM return_flows "
                "WHERE shop_id=? AND customer_id=?",
                (shop_id, customer_id),
            ) as cursor:
                row = await cursor.fetchone()
            assert row is not None
            data = FlowData.model_validate_json(row[0])
            if row[1] is not None:
                return FlowReply(
                    text="Заявка уже обрабатывается. Подождите ответа; "
                    "при длительном ожидании обратитесь к менеджеру.",
                    state=data.state,
                    agent=agent_for(data.state),
                    case_id=data.case_id,
                )
            token = uuid4().hex
            await connection.execute(
                "UPDATE return_flows SET owner_token=? WHERE shop_id=? AND customer_id=?",
                (token, shop_id, customer_id),
            )
        return Turn(shop_id, customer_id, message_id, token, data)

    async def save(self, turn: Turn, state: State | None = None) -> None:
        data = turn.data
        if state is not None:
            data.state = state
        event: AgentEvent | None = None
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            async with connection.execute(
                "SELECT current_agent,state FROM sessions WHERE shop_id=? AND customer_id=?",
                (turn.shop_id, turn.customer_id),
            ) as cursor:
                before = await cursor.fetchone()
            async with connection.execute(
                "UPDATE return_flows SET context_json=? "
                "WHERE shop_id=? AND customer_id=? AND owner_token=?",
                (data.model_dump_json(), turn.shop_id, turn.customer_id, turn.token),
            ) as cursor:
                if cursor.rowcount != 1:
                    raise RuntimeError("Conversation ownership lost")
            await connection.execute(
                "UPDATE sessions SET current_agent=?,state=?,updated_at=CURRENT_TIMESTAMP "
                "WHERE shop_id=? AND customer_id=?",
                (agent_for(data.state), data.state.value, turn.shop_id, turn.customer_id),
            )
            if before and before[1] != data.state.value:
                kind = "HANDOFF" if before[0] != agent_for(data.state) else "STATE"
                async with connection.execute(
                    "INSERT INTO agent_events"
                    "(shop_id,customer_id,case_id,kind,state,from_agent,to_agent) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        turn.shop_id,
                        turn.customer_id,
                        data.case_id,
                        kind,
                        data.state.value,
                        before[0],
                        agent_for(data.state),
                    ),
                ) as cursor:
                    assert cursor.lastrowid is not None
                    event = AgentEvent(
                        cursor.lastrowid,
                        data.case_id,
                        kind,
                        data.state.value,
                        before[0],
                        agent_for(data.state),
                    )
        if event and self._event_sink:
            try:
                self._event_sink(event)
            except Exception:
                logger.warning("Agent event sink failed; persisted state is preserved")

    async def finish(self, turn: Turn, reply: FlowReply) -> FlowReply:
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            async with connection.execute(
                "UPDATE return_flows SET owner_token=NULL "
                "WHERE shop_id=? AND customer_id=? AND owner_token=?",
                (turn.shop_id, turn.customer_id, turn.token),
            ) as cursor:
                if cursor.rowcount != 1:
                    raise RuntimeError("Conversation ownership lost")
            await connection.execute(
                "INSERT INTO routed_messages(shop_id,customer_id,message_id,reply_json) "
                "VALUES (?,?,?,?)",
                (turn.shop_id, turn.customer_id, turn.message_id, reply.model_dump_json()),
            )
        return reply

    async def release(self, turn: Turn) -> None:
        async with self.database.connect() as connection:
            await connection.execute(
                "UPDATE return_flows SET owner_token=NULL "
                "WHERE shop_id=? AND customer_id=? AND owner_token=?",
                (turn.shop_id, turn.customer_id, turn.token),
            )
