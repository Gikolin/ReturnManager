"""Single-chat SALES/RETURNS router. Scope and control callbacks come from adapters.

Only the sales responder sees a redacted text string. Payment clients, private
receipt contacts, manager callbacks and photo storage are never given to it.
Telegram/webhook adapters must authenticate actors before calling control APIs.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from uuid import uuid4

from src.agent.llm import PhotoTriage
from src.agent.orchestrator import (
    ChatMessage,
    Payments,
    PhotoSource,
    ReturnsOrchestrator,
    capture_contact,
)
from src.agent.state import AgentEvent, FlowData, FlowReply, FlowStore, State, Turn
from src.compliance.pii import redact_text
from src.db import Database

_RETURN_INTENT = re.compile(
    r"\b(?:возврат\w*|вернуть|верните|обмен\w*|поменять|не\s+подош[её]л\w*|"
    r"не\s+подошла|приш[её]л\s+брак|refund|exchange)\b",
    re.I,
)


async def basic_sales_reply(_text: str) -> str:
    """Local fallback; CRM can inject its own AI seller through the same interface."""
    return (
        "Подскажу по товарам и оформлению заказа. "
        "Если нужен возврат или обмен, напишите об этом здесь."
    )


class SingleChatRouter:
    def __init__(
        self,
        database: Database,
        payments: Payments,
        triage: PhotoTriage,
        *,
        sales: Callable[[str], Awaitable[str]] = basic_sales_reply,
        photos: PhotoSource | None = None,
        allow_demo: bool = False,
        event_sink: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        self._database, self._sales = database, sales
        self._store = FlowStore(database, event_sink=event_sink)
        self._returns = ReturnsOrchestrator(
            database, payments, triage, self._store, photos=photos, allow_demo=allow_demo
        )
        self._ready = False

    async def initialize(self) -> None:
        if not self._ready:
            await self._database.initialize()
            self._ready = True

    async def _run(
        self,
        shop_id: str,
        customer_id: str,
        message_id: str,
        handler: Callable[[Turn], Awaitable[FlowReply]],
    ) -> FlowReply:
        if not all(
            isinstance(value, str) and 0 < len(value) <= 128
            for value in (shop_id, customer_id, message_id)
        ):
            raise ValueError("Укажите идентификаторы аутентифицированной сессии и сообщения.")
        await self.initialize()
        claimed = await self._store.claim(shop_id, customer_id, message_id)
        if isinstance(claimed, FlowReply):
            return claimed
        turn = claimed
        try:
            reply = await handler(turn)
            await self._store.save(turn)
            return await self._store.finish(turn, reply)
        except asyncio.CancelledError:
            reason = (
                "payment_uncertain" if turn.data.state == State.PAYMENT_CREATING else "interrupted"
            )

            async def clean_up() -> None:
                reply = await self._returns.manager(turn, reason)
                await self._store.finish(turn, reply)

            await asyncio.shield(clean_up())
            raise
        except Exception:
            reason = (
                "payment_uncertain"
                if turn.data.state == State.PAYMENT_CREATING
                else "processing_failed"
            )
            reply = await self._returns.manager(turn, reason)
            return await self._store.finish(turn, reply)
        finally:
            await self._store.release(turn)

    async def handle_message(self, message: ChatMessage) -> FlowReply:
        """Process a customer event once; repeated events return replayed=True."""
        if not isinstance(message.text, str) or len(message.text) > 10000:
            raise ValueError("Уменьшите длину сообщения.")

        async def route(turn: Turn) -> FlowReply:
            data = turn.data
            if message.photo is not None:
                photo_id = uuid4().hex
                await self._returns.photos.put(
                    turn.shop_id, turn.customer_id, photo_id, message.photo
                )
                data.photo_id = photo_id
            try:
                contact = capture_contact(message)
            except ValueError:
                contact = None
            if contact:
                data.contact = contact
            if data.state == State.SALES:
                if message.action == "begin_return" or _RETURN_INTENT.search(message.text):
                    turn.data = FlowData(
                        case_id=uuid4().hex, photo_id=data.photo_id, contact=data.contact
                    )
                    await self._store.save(turn, State.AWAITING_ORDER)
                else:
                    text = redact_text(message.text, known_names=message.known_names)
                    try:
                        response = await asyncio.wait_for(self._sales(text), timeout=20)
                    except Exception:
                        response = (
                            "Магазину нужно уточнить ответ. "
                            "С возвратом или обменом помогу в этом чате."
                        )
                    return self._returns.reply(
                        turn, redact_text(response, known_names=message.known_names)[:4000]
                    )
            if message.action == "cancel_return" and turn.data.state in {
                State.AWAITING_ORDER,
                State.AWAITING_PHOTO,
                State.AWAITING_CONSENT,
                State.AWAITING_CONTACT,
                State.AWAITING_MANAGER_EXCHANGE,
            }:
                turn.data = FlowData(case_id=turn.data.case_id)
                await self._store.save(turn, State.SALES)
                return self._returns.reply(
                    turn, "Обращение отменено. Продолжим общение с магазином здесь."
                )
            return await self._returns.handle_return_message(turn, message)

        return await self._run(message.shop_id, message.customer_id, message.message_id, route)

    async def approve_exchange(
        self, shop_id: str, customer_id: str, *, case_id: str, manager_id: int, event_id: str,
        quote_id: str | None = None,
    ) -> FlowReply:
        return await self._run(
            shop_id,
            customer_id,
            f"approve:{manager_id}:{event_id}",
            lambda turn: self._returns.approve_exchange(
                turn, case_id, manager_id, quote_id=quote_id,
            ),
        )

    async def confirm_payment(
        self, shop_id: str, customer_id: str, *, case_id: str, event_id: str
    ) -> FlowReply:
        return await self._run(
            shop_id,
            customer_id,
            "payment:" + event_id,
            lambda turn: self._returns.confirm_payment(turn, case_id),
        )

    async def close_case(
        self,
        shop_id: str,
        customer_id: str,
        *,
        case_id: str,
        manager_id: int,
        event_id: str,
        rejected: bool = False,
    ) -> FlowReply:
        return await self._run(
            shop_id,
            customer_id,
            f"close:{manager_id}:{event_id}",
            lambda turn: self._returns.close_case(turn, case_id, manager_id, rejected=rejected),
        )
