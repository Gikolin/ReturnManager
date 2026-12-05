"""Deterministic return workflow. Chat text never supplies prices or approvals.

Payment creation is checkpointed before sending and is never replayed after an
ambiguous result. Refund execution, webhook transport and logistics belong to
later adapters. Manager notifications are represented by persisted dossiers.
"""

import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol
from urllib.parse import urlsplit
from uuid import uuid4

from src.agent.llm import PhotoTriage, PhotoVerdict
from src.agent.state import Choice, FlowData, FlowReply, FlowStore, State, Turn, agent_for
from src.compliance.vat_54fz import (
    ReceiptCustomer,
    ReceiptItem,
    advance_vat_code,
    build_receipt,
    money,
)
from src.db import Database
from src.mcp_client.yookassa_mcp import MCPResult
from src.mcp_server.server import PhotoInput, ReturnDomain

type Payload = dict[str, Any]
_DECLINE = re.compile(r"не\s+(?:хочу|нужен|нужна)\s+обмен|только\s+возврат|верните\s+деньги", re.I)
_DEFECT = re.compile(r"\b(?:брак\w*|дефект\w*|порван\w*)\b", re.I)
_ACCEPT = re.compile(
    r"^(?:да|согласен|согласна|давайте|подтверждаю|хочу обмен)(?:[\s!,.].*)?$", re.I
)


class Payments(Protocol):
    async def get_payments_list(self, **arguments: Any) -> MCPResult: ...
    async def get_payment(self, **arguments: Any) -> MCPResult: ...
    async def get_refunds_list(self, **arguments: Any) -> MCPResult: ...
    async def create_payment(self, **arguments: Any) -> MCPResult: ...
    async def get_receipts(self, **arguments: Any) -> MCPResult: ...


@dataclass(frozen=True)
class ChatMessage:
    shop_id: str
    customer_id: str
    message_id: str
    text: str = field(default="", repr=False)
    order_id: str | None = None
    photo: PhotoInput | None = field(default=None, repr=False)
    replacement_sku: str | None = None
    action: str | None = None
    quote_id: str | None = None
    receipt_customer: ReceiptCustomer | None = field(default=None, repr=False)
    known_names: tuple[str, ...] = field(default=(), repr=False)


class PhotoSource(Protocol):
    async def put(
        self, shop_id: str, customer_id: str, photo_id: str, photo: PhotoInput
    ) -> None: ...
    async def get(self, shop_id: str, customer_id: str, photo_id: str) -> PhotoInput | None: ...


class MemoryPhotos:
    """Default bounded store; Telegram/CRM adapters can replace it with durable retrieval."""

    def __init__(self) -> None:
        self._data: OrderedDict[tuple[str, str, str], PhotoInput] = OrderedDict()

    async def put(self, shop_id: str, customer_id: str, photo_id: str, photo: PhotoInput) -> None:
        self._data[(shop_id, customer_id, photo_id)] = photo
        while len(self._data) > 128:
            self._data.popitem(last=False)

    async def get(self, shop_id: str, customer_id: str, photo_id: str) -> PhotoInput | None:
        return self._data.get((shop_id, customer_id, photo_id))


class WorkflowError(ValueError):
    pass


def unpack(result: MCPResult) -> Payload:
    """Decode the MCP result envelope without ever logging its potentially private body."""
    if not result.ok or not isinstance(result.data, dict):
        raise WorkflowError("provider_failure")
    data = result.data
    if isinstance(data.get("structuredContent"), dict):
        return dict(data["structuredContent"])
    if "content" in data:
        texts = [
            part["text"]
            for part in data["content"]
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
        if len(texts) != 1:
            raise WorkflowError("invalid_response")
        decoded = json.loads(texts[0])
        if not isinstance(decoded, dict):
            raise WorkflowError("invalid_response")
        return decoded
    return data


def payment_amount(payload: Payload) -> Decimal:
    amount = payload.get("amount", {})
    if (
        not isinstance(amount, dict)
        or amount.get("currency") != "RUB"
        or not isinstance(amount.get("value"), str)
    ):
        raise WorkflowError("invalid_amount")
    result = money(Decimal(amount["value"]))
    if result <= 0:
        raise WorkflowError("invalid_amount")
    return result


def capture_contact(message: ChatMessage) -> dict[str, str] | None:
    if message.receipt_customer is not None:
        return message.receipt_customer.to_payload()
    emails = re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", message.text)
    if len(emails) == 1:
        return ReceiptCustomer(email=emails[0]).to_payload()
    raw = message.text.strip()
    if re.fullmatch(r"\+?[0-9() .-]{7,30}", raw):
        digits = re.sub(r"\D", "", raw)
        if len(digits) == 11 and digits.startswith("8"):
            digits = "7" + digits[1:]
        return ReceiptCustomer(phone=digits).to_payload()
    return None


class ReturnsOrchestrator:
    def __init__(
        self,
        database: Database,
        payments: Payments,
        triage: PhotoTriage,
        store: FlowStore,
        *,
        photos: PhotoSource | None = None,
        allow_demo: bool = False,
    ) -> None:
        self.database, self.payments, self.triage, self.store = database, payments, triage, store
        self.photos = photos if photos is not None else MemoryPhotos()
        self.allow_demo = allow_demo

    def reply(self, turn: Turn, text: str, *, options: tuple[Choice, ...] = ()) -> FlowReply:
        data = turn.data
        return FlowReply(
            text=text,
            state=data.state,
            agent=agent_for(data.state),
            case_id=data.case_id,
            options=options,
            payment_url=data.payment_url if data.state == State.AWAITING_PAYMENT else None,
        )

    async def domain(self, turn: Turn, message: ChatMessage) -> ReturnDomain:
        data = turn.data
        photo = (
            await self.photos.get(turn.shop_id, turn.customer_id, data.photo_id)
            if data.photo_id
            else None
        )
        return ReturnDomain(
            self.database,
            shop_id=turn.shop_id,
            customer_id=turn.customer_id,
            triage=self.triage,
            photos={(data.order_id, data.photo_id): photo}
            if data.order_id and data.photo_id and photo
            else {},
            known_names=message.known_names,
        )

    async def manager(self, turn: Turn, reason: str) -> FlowReply:
        data = turn.data
        data.reason = reason
        if data.order_id and data.original_amount and data.case_id:
            async with self.database.connect() as connection:
                await connection.execute(
                    """INSERT INTO return_requests
                       (shop_id,id,order_id,customer_id,requested_amount_rub,idempotency_key,status)
                       VALUES (?,?,?,?,?,?,?) ON CONFLICT(shop_id,id) DO NOTHING""",
                    (
                        turn.shop_id,
                        data.case_id,
                        data.order_id,
                        turn.customer_id,
                        data.original_amount,
                        data.case_id,
                        "needs_reconciliation"
                        if reason == "payment_uncertain"
                        else "pending_manager",
                    ),
                )
        await self.store.save(turn, State.MANAGER_REVIEW)
        return self.reply(
            turn, "Заявка передана менеджеру для уточнения. Он поможет с возвратом или обменом."
        )

    async def _choose_order(self, turn: Turn, message: ChatMessage) -> bool:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT id FROM orders WHERE shop_id=? AND customer_id=? "
                "ORDER BY created_at DESC,id LIMIT 21",
                (turn.shop_id, turn.customer_id),
            ) as cursor:
                ids = [str(row[0]) for row in await cursor.fetchall()]
        candidate = message.order_id or (
            message.text.strip() if message.text.strip() in ids else None
        )
        if candidate is None and len(ids) == 1:
            candidate = ids[0]
        if candidate not in ids:
            await self.store.save(turn, State.AWAITING_ORDER)
            return False
        turn.data.order_id = candidate
        return True

    async def _verify(self, turn: Turn) -> None:
        data = turn.data
        await self.store.save(turn, State.VERIFYING)
        async with self.database.connect() as connection:
            async with connection.execute(
                """SELECT o.total_rub,o.payment_id,o.payment_status,s.is_demo FROM orders o
                   JOIN shops s ON s.id=o.shop_id
                   WHERE o.shop_id=? AND o.customer_id=? AND o.id=?""",
                (turn.shop_id, turn.customer_id, data.order_id),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            raise WorkflowError("order_not_found")
        original = money(Decimal(str(row[0])))
        data.original_amount, data.original_payment_id = format(original, ".2f"), row[1]
        if self.allow_demo and row[2] == "demo" and row[3]:
            data.is_demo, data.verified = True, True
            return
        if row[2] == "demo" or not row[1]:
            raise WorkflowError("payment_not_verified")
        listed = unpack(await self.payments.get_payments_list(limit=100))
        if not isinstance(listed.get("items"), list):
            raise WorkflowError("invalid_payment_list")
        payment = unpack(await self.payments.get_payment(payment_id=row[1]))
        if (
            payment.get("id") != row[1]
            or payment.get("status") != "succeeded"
            or payment_amount(payment) != original
        ):
            raise WorkflowError("payment_not_verified")
        payment_ids = await self.database.get_customer_payment_ids(turn.shop_id, turn.customer_id)
        if len(payment_ids) > 20 or row[1] not in payment_ids:
            raise WorkflowError("payment_history_too_large")
        seen: set[tuple[str, str]] = set()
        count = 0
        for payment_id in payment_ids:
            cursor_value: str | None = None
            cursors: set[str] = set()
            for _ in range(20):
                args: Payload = {"payment_id": payment_id, "limit": 100}
                if cursor_value:
                    args["cursor"] = cursor_value
                refunds = unpack(await self.payments.get_refunds_list(**args))
                if not isinstance(refunds.get("items"), list):
                    raise WorkflowError("invalid_refund_list")
                for refund in refunds["items"]:
                    if (
                        not isinstance(refund, dict)
                        or refund.get("payment_id") != payment_id
                        or not isinstance(refund.get("id"), str)
                    ):
                        raise WorkflowError("invalid_refund_list")
                    key = (payment_id, refund["id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    if refund.get("status") not in {"pending", "succeeded", "canceled"}:
                        raise WorkflowError("invalid_refund_status")
                    if refund.get("status") == "succeeded":
                        count += 1
                        data.refund_count = count
                    if payment_id == row[1] and refund.get("status") in {"pending", "succeeded"}:
                        raise WorkflowError("original_already_refunded")
                cursor_value = refunds.get("next_cursor")
                if cursor_value is None:
                    break
                if not isinstance(cursor_value, str) or not cursor_value or cursor_value in cursors:
                    raise WorkflowError("invalid_refund_pagination")
                cursors.add(cursor_value)
            else:
                raise WorkflowError("payment_history_too_large")
        data.refund_count, data.verified = count, True
        async with self.database.connect() as connection:
            await connection.execute(
                "UPDATE orders SET payment_status='succeeded' "
                "WHERE shop_id=? AND customer_id=? AND id=?",
                (turn.shop_id, turn.customer_id, data.order_id),
            )

    async def _offer(self, turn: Turn, message: ChatMessage) -> FlowReply:
        data = turn.data
        assert data.order_id is not None
        domain = await self.domain(turn, message)
        found = await domain.find_order_and_alternatives(data.order_id)
        alternatives = found["alternatives"]
        if not alternatives:
            return await self.manager(turn, "no_alternative")
        sku = message.replacement_sku or data.replacement_sku or alternatives[0]["sku"]
        if sku not in {item["sku"] for item in alternatives}:
            raise WorkflowError("replacement_not_available")
        quote = await domain.calculate_exchange_delta(data.order_id, sku)
        if Decimal(quote["refund_due_rub"]) > 0:
            return await self.manager(turn, "refund_difference")
        data.replacement_sku, data.top_up = sku, quote["top_up_rub"]
        data.replacement_total = quote["replacement_total_rub"]
        data.quote_id, data.customer_consented, data.manager_approved = uuid4().hex, False, False
        await self.store.save(turn, State.AWAITING_CONSENT)
        return self.reply(
            turn,
            ("Демо: " if data.is_demo else "")
            + f"Можем обменять на {sku}. Доплата {data.top_up} ₽. Согласны?",
            options=(
                Choice(label="Согласен на обмен", action="accept_exchange", value=data.quote_id),
                Choice(label="Хочу возврат", action="decline_exchange"),
            ),
        )

    async def _accept(self, turn: Turn, message: ChatMessage) -> FlowReply:
        data = turn.data
        assert data.order_id and data.replacement_sku
        quote = await (await self.domain(turn, message)).calculate_exchange_delta(
            data.order_id, data.replacement_sku
        )
        if (
            quote["top_up_rub"] != data.top_up
            or quote["replacement_total_rub"] != data.replacement_total
        ):
            return await self._offer(turn, message)
        data.customer_consented = True
        if not data.contact and not data.is_demo and Decimal(data.top_up or "0") > 0:
            await self.store.save(turn, State.AWAITING_CONTACT)
            return self.reply(turn, "Пришлите email или телефон для чека по доплате.")
        if quote["requires_manager"] and not data.manager_approved:
            await self.store.save(turn, State.AWAITING_MANAGER_EXCHANGE)
            return self.reply(
                turn,
                "Согласие на обмен принято. Перед ссылкой на доплату обмен подтвердит менеджер.",
            )
        if data.is_demo:
            await self.store.save(turn, State.AWAITING_FULFILLMENT)
            return self.reply(
                turn, "Демо: обмен согласован. Настоящий платёж и отправка товара не создавались."
            )
        # Consent or manager approval may arrive much later than the photo.
        # Recheck ownership/payment/refunds before allocating original purchase credit.
        try:
            await self._verify(turn)
        except Exception:
            return await self.manager(turn, "verification_failed")
        amount = Decimal(data.top_up or "0")
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT vat_code,tax_system_code,trust_mode FROM shops WHERE id=?", (turn.shop_id,)
            ) as cursor:
                shop = await cursor.fetchone()
        assert shop is not None
        if shop[2] == "cautious" and not data.manager_approved:
            await self.store.save(turn, State.AWAITING_MANAGER_EXCHANGE)
            return self.reply(turn, "Режим магазина изменился: перед оформлением нужен менеджер.")
        if amount == 0:
            await self.store.save(turn, State.AWAITING_FULFILLMENT)
            return self.reply(
                turn, "Обмен согласован без доплаты. Магазин подготовит возвратный трек."
            )
        customer = ReceiptCustomer(email=data.contact.get("email"), phone=data.contact.get("phone"))
        receipt = build_receipt(
            customer=customer,
            amount=amount,
            tax_system_code=shop[1],
            items=[
                ReceiptItem(
                    "Аванс за обмен товара",
                    amount,
                    advance_vat_code(shop[0]),
                    payment_subject="payment",
                    payment_mode="advance",
                )
            ],
        )
        await self.store.save(turn, State.PAYMENT_CREATING)
        try:
            payment = unpack(
                await self.payments.create_payment(
                    amount={"value": format(amount, ".2f"), "currency": "RUB"},
                    receipt=receipt,
                    description="Доплата за обмен товара",
                )
            )
            if (
                not isinstance(payment.get("id"), str)
                or not payment["id"]
                or payment_amount(payment) != amount
            ):
                raise WorkflowError("invalid_payment_response")
            data.payment_id = payment["id"]
            confirmation = payment.get("confirmation", {})
            url = confirmation.get("confirmation_url") if isinstance(confirmation, dict) else None
            if not isinstance(url, str):
                raise WorkflowError("missing_payment_url")
            parts = urlsplit(url)
            if (
                parts.scheme != "https"
                or parts.username
                or parts.password
                or not parts.hostname
                or not any(
                    parts.hostname == host or parts.hostname.endswith("." + host)
                    for host in ("yookassa.ru", "yoomoney.ru")
                )
            ):
                raise WorkflowError("invalid_payment_url")
            data.payment_url = url
        except Exception:
            return await self.manager(turn, "payment_uncertain")
        await self.store.save(turn, State.AWAITING_PAYMENT)
        return self.reply(
            turn, f"Согласованный обмен: доплата {data.top_up} ₽. Оплатите её по ссылке ЮKassa."
        )

    async def handle_return_message(self, turn: Turn, message: ChatMessage) -> FlowReply:
        data = turn.data
        if data.state in {
            State.AWAITING_PAYMENT,
            State.AWAITING_FULFILLMENT,
            State.AWAITING_MANAGER_EXCHANGE,
        } and (
            _DECLINE.search(message.text)
            or _DEFECT.search(message.text)
            or message.action == "decline_exchange"
        ):
            return await self.manager(
                turn, "payment_uncertain" if data.payment_id else "exchange_declined"
            )
        if data.state == State.MANAGER_REVIEW:
            return self.reply(turn, "Заявка у менеджера. Его решение появится в этом чате.")
        if data.state == State.AWAITING_MANAGER_EXCHANGE:
            return self.reply(
                turn,
                "Обмен ждёт подтверждения менеджера. "
                "Сообщение покупателя не заменяет его одобрение.",
            )
        if data.state == State.AWAITING_PAYMENT:
            return self.reply(
                turn,
                "Ожидаем подтверждение доплаты от ЮKassa. "
                "Сообщение «оплачено» не подтверждает платёж.",
            )
        if data.state == State.AWAITING_FULFILLMENT:
            return self.reply(
                turn, "Обмен передан магазину. Новую вещь отправят после приёмки старой."
            )
        if data.state in {State.PAYMENT_CREATING, State.VERIFYING, State.PHOTO_TRIAGE}:
            return await self.manager(
                turn, "payment_uncertain" if data.state == State.PAYMENT_CREATING else "interrupted"
            )
        if _DECLINE.search(message.text) or message.action == "decline_exchange":
            data.reason = "exchange_declined"
        elif _DEFECT.search(message.text):
            data.reason = "reported_defect"
        if data.order_id is None and not await self._choose_order(turn, message):
            return self.reply(turn, "Уточните номер своего заказа для возврата или обмена.")
        if not data.verified:
            try:
                await self._verify(turn)
            except Exception:
                return await self.manager(turn, "verification_failed")
        if data.reason in {"exchange_declined", "reported_defect"}:
            return await self.manager(turn, data.reason)
        if data.state == State.AWAITING_CONTACT:
            if not data.contact:
                return self.reply(turn, "Для чека нужен email или телефон в международном формате.")
            return await self._accept(turn, message)
        if data.state == State.AWAITING_CONSENT and message.photo is None:
            if message.replacement_sku:
                return await self._offer(turn, message)
            accepted = (
                message.action == "accept_exchange"
                and message.quote_id == data.quote_id
                or message.action is None
                and bool(_ACCEPT.fullmatch(message.text.strip()))
            )
            if accepted:
                return await self._accept(turn, message)
            return self.reply(
                turn,
                "Подтвердите текущий обмен или выберите возврат через менеджера.",
                options=(
                    Choice(
                        label="Согласен на обмен",
                        action="accept_exchange",
                        value=data.quote_id or "",
                    ),
                ),
            )
        if not data.photo_id:
            await self.store.save(turn, State.AWAITING_PHOTO)
            return self.reply(
                turn,
                "Пришлите фото вещи и бирки. Если фото уже было в чате, магазин использует его.",
            )
        await self.store.save(turn, State.PHOTO_TRIAGE)
        result = await (await self.domain(turn, message)).inspect_return_photo(
            data.order_id or "", data.photo_id
        )
        if not result.get("ok") or not isinstance(result.get("verdict"), dict):
            return await self.manager(turn, "photo_unavailable")
        verdict = PhotoVerdict.model_validate(result["verdict"])
        data.verdict = verdict.model_dump()
        if verdict.requires_manager:
            return await self.manager(turn, "photo_review")
        return await self._offer(turn, message)

    async def authorize_manager(self, turn: Turn, manager_id: int) -> bool:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT manager_telegram_id FROM shops WHERE id=?", (turn.shop_id,)
            ) as cursor:
                row = await cursor.fetchone()
        return (
            type(manager_id) is int
            and row is not None
            and row[0] is not None
            and row[0] == manager_id
        )

    async def approve_exchange(
        self, turn: Turn, case_id: str, manager_id: int, *, quote_id: str | None = None,
    ) -> FlowReply:
        if (
            not await self.authorize_manager(turn, manager_id)
            or turn.data.case_id != case_id
            or turn.data.state != State.AWAITING_MANAGER_EXCHANGE
            or not turn.data.customer_consented
            or (quote_id is not None and turn.data.quote_id != quote_id)
        ):
            return self.reply(
                turn, "Подтверждение не принято. Проверьте менеджера и актуальную заявку."
            )
        turn.data.manager_approved = True
        return await self._accept(
            turn, ChatMessage(turn.shop_id, turn.customer_id, turn.message_id)
        )

    async def confirm_payment(self, turn: Turn, case_id: str) -> FlowReply:
        """Trusted webhook/poll adapter entry point; rechecks provider data, never chat claims."""
        data = turn.data
        if data.case_id != case_id or data.state != State.AWAITING_PAYMENT or not data.payment_id:
            return self.reply(turn, "Подтверждение не относится к ожидаемой доплате.")
        payment = unpack(await self.payments.get_payment(payment_id=data.payment_id))
        if (
            payment.get("id") != data.payment_id
            or payment.get("status") != "succeeded"
            or payment_amount(payment) != Decimal(data.top_up or "0")
        ):
            return self.reply(turn, "Доплата ещё не подтверждена ЮKassa.")
        receipts = unpack(await self.payments.get_receipts(payment_id=data.payment_id))
        if not any(
            isinstance(item, dict)
            and item.get("payment_id") == data.payment_id
            and item.get("status") == "succeeded"
            and item.get("type") == "payment"
            for item in receipts.get("items", [])
        ):
            return self.reply(turn, "Оплата получена; ждём подтверждения фискального чека.")
        await self.store.save(turn, State.AWAITING_FULFILLMENT)
        return self.reply(
            turn,
            "Доплата и чек подтверждены. Магазин подготовит возвратный трек; "
            "отправка замены — после приёмки старой вещи.",
        )

    async def close_case(
        self, turn: Turn, case_id: str, manager_id: int, *, rejected: bool
    ) -> FlowReply:
        """Administrative closure after the trusted executor/manager resolves the case.

        This entry point does not claim that a refund, label or shipment occurred.
        Step 9 must call it only after its refund/receipt checks or rejection.
        """
        if (
            not await self.authorize_manager(turn, manager_id)
            or turn.data.case_id != case_id
            or turn.data.state not in {State.MANAGER_REVIEW, State.AWAITING_FULFILLMENT}
            or turn.data.reason == "payment_uncertain"
        ):
            return self.reply(
                turn, "Заявку пока нельзя закрыть. Нужна проверка менеджера и состояния операции."
            )
        async with self.database.connect() as connection:
            await connection.execute(
                "UPDATE return_requests SET status=? WHERE shop_id=? AND id=?",
                ("rejected" if rejected else "manager_closed", turn.shop_id, case_id),
            )
        turn.data = FlowData(case_id=case_id)
        await self.store.save(turn, State.SALES)
        return self.reply(
            turn, "Менеджер закрыл заявку. Можем продолжить общение с магазином в этом чате."
        )
