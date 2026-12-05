"""Private manager dossiers and one-shot refunds. Never exposed as LLM tools.

Creating/unknown operations require manual reconciliation after an ambiguous
failure. Only saved refund IDs are polled; refund creation is never retried.
"""

import asyncio
import logging
import re
from decimal import Decimal
from secrets import token_urlsafe
from typing import Any, Protocol, cast

from aiogram import Bot
from aiogram.types import BufferedInputFile, InlineKeyboardButton, InlineKeyboardMarkup

from src.agent.orchestrator import payment_amount, unpack
from src.agent.router import SingleChatRouter
from src.agent.state import FlowData, FlowReply, FlowStore, State, Turn
from src.bot.storage import TelegramStore
from src.compliance.pii import redact_text
from src.compliance.vat_54fz import (
    PaymentMode,
    PaymentSubject,
    ReceiptCustomer,
    ReceiptItem,
    build_refund_receipt,
)
from src.mcp_client.yookassa_mcp import MCPResult

logger = logging.getLogger(__name__)
type Payload = dict[str, Any]
SCHEMA = """
CREATE TABLE IF NOT EXISTS manager_cards (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    version TEXT NOT NULL,
    manager_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    keyboard_json TEXT NOT NULL,
    photo_id TEXT,
    sent_message_id INTEGER,
    PRIMARY KEY (shop_id,customer_id,case_id,version)
) STRICT;
CREATE TABLE IF NOT EXISTS manager_buttons (
    token TEXT PRIMARY KEY,
    shop_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    version TEXT NOT NULL,
    manager_id INTEGER NOT NULL,
    action TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS manager_operations (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    manager_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    refund_id TEXT,
    PRIMARY KEY (shop_id,customer_id,case_id)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS one_refund_per_order
ON manager_operations(shop_id,order_id) WHERE action='refund';
"""


class RefundGateway(Protocol):
    async def get_payment(self, **arguments: Any) -> MCPResult: ...
    async def get_refunds_list(self, **arguments: Any) -> MCPResult: ...
    async def get_receipts(self, **arguments: Any) -> MCPResult: ...
    async def create_refund(self, **arguments: Any) -> MCPResult: ...
    async def get_refund(self, **arguments: Any) -> MCPResult: ...


def version(data: FlowData) -> str:
    return (
        "exchange:" + (data.quote_id or "")
        if (data.state == State.AWAITING_MANAGER_EXCHANGE)
        else "review"
    )


def dossier(data: FlowData) -> str:
    verdict = data.verdict or {}
    risk = (
        data.reason in {"photo_review", "photo_unavailable", "verification_failed"}
        or verdict.get("defect_detected") is True
        or verdict.get("wear_signs") is True
        or verdict.get("has_tag") is False
        or not verdict
        or float(str(verdict.get("confidence", 0))) < 0.75
    )
    return redact_text(
        ("🚩 Требуется проверка\n" if risk else "Заявка на согласование\n")
        + f"Сумма: {data.original_amount or 'не подтверждена'} ₽\n"
        + f"Причина: {data.reason or 'подтверждение обмена'}\n"
        + f"Прошлых возвратов: {data.refund_count}\n"
        + f"Бирка: {verdict.get('has_tag', 'нет данных')}; "
        + f"брак: {verdict.get('defect_detected', 'нет данных')}; "
        + f"носка: {verdict.get('wear_signs', 'нет данных')}\n"
        + f"Уверенность: {verdict.get('confidence', 'нет данных')}\n"
        + f"Вердикт: {verdict.get('summary', 'Нужна ручная оценка фото')}\n"
        + (
            f"Обмен: {data.replacement_sku}; доплата: {data.top_up} ₽\n"
            if data.state == State.AWAITING_MANAGER_EXCHANGE
            else ""
        )
        + "Возврат требует исходного чека и контакта покупателя. "
        + "При неопределённой оплате сначала выполните сверку."
    )[:1000]


class ManagerApproval:
    def __init__(
        self,
        bot: Bot,
        router: SingleChatRouter,
        store: TelegramStore,
        payments: RefundGateway,
        *,
        shop_id: str,
    ) -> None:
        self.bot, self.router, self.store, self.payments = bot, router, store, payments
        self.database, self.shop_id = store.database, shop_id
        self.flows = FlowStore(self.database)
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self.database.connect() as connection:
            await connection.executescript(SCHEMA)

    async def _cards(self) -> None:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT f.customer_id,f.context_json,s.manager_telegram_id "
                "FROM return_flows f JOIN shops s ON s.id=f.shop_id WHERE f.shop_id=? "
                "AND f.owner_token IS NULL AND s.manager_telegram_id>0 "
                "AND json_extract(f.context_json,'$.state') IN "
                "('MANAGER_REVIEW','AWAITING_MANAGER_EXCHANGE') LIMIT 50",
                (self.shop_id,),
            ) as cursor:
                cases = await cursor.fetchall()
        for row in cases:
            data = FlowData.model_validate_json(row[1])
            if not data.case_id:
                continue
            key = (self.shop_id, row[0], data.case_id, version(data))
            async with self.database.connect() as connection:
                await connection.execute("BEGIN IMMEDIATE")
                async with connection.execute(
                    "SELECT manager_id FROM manager_cards WHERE shop_id=? AND customer_id=? "
                    "AND case_id=? AND version=?",
                    key,
                ) as cursor:
                    previous = await cursor.fetchone()
                    if previous and previous[0] == row[2]:
                        continue
                if previous:
                    for table in ("manager_cards", "manager_buttons"):
                        await connection.execute(
                            f"DELETE FROM {table} WHERE shop_id=? AND customer_id=? "
                            "AND case_id=? AND version=?",
                            key,
                        )
                actions = (
                    (("Подтвердить обмен", "exchange"), ("❌ Отклонить", "reject"))
                    if data.state == State.AWAITING_MANAGER_EXCHANGE
                    else (("✅ Одобрить возврат", "refund"), ("❌ Отклонить", "reject"))
                )
                buttons = []
                for label, action in actions:
                    token = token_urlsafe(18)
                    await connection.execute(
                        "INSERT INTO manager_buttons VALUES (?,?,?,?,?,?,?)",
                        (token, *key, row[2], action),
                    )
                    buttons.append([InlineKeyboardButton(text=label, callback_data="m:" + token)])
                keyboard = InlineKeyboardMarkup(inline_keyboard=buttons)
                await connection.execute(
                    "INSERT INTO manager_cards "
                    "(shop_id,customer_id,case_id,version,manager_id,text,keyboard_json,photo_id) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (*key, row[2], dossier(data), keyboard.model_dump_json(), data.photo_id),
                )
            # The table is a durable outbox; sends can be retried without executing actions.
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT c.* FROM manager_cards c JOIN return_flows f "
                "ON f.shop_id=c.shop_id AND f.customer_id=c.customer_id "
                "JOIN shops s ON s.id=c.shop_id WHERE c.shop_id=? "
                "AND c.sent_message_id IS NULL AND c.manager_id=s.manager_telegram_id "
                "AND c.case_id=json_extract(f.context_json,'$.case_id') "
                "AND ((c.version='review' AND json_extract(f.context_json,'$.state')="
                "'MANAGER_REVIEW') OR (c.version='exchange:'||"
                "json_extract(f.context_json,'$.quote_id') AND "
                "json_extract(f.context_json,'$.state')='AWAITING_MANAGER_EXCHANGE')) LIMIT 50",
                (self.shop_id,),
            ) as cursor:
                pending = await cursor.fetchall()
        for card in pending:
            keyboard = InlineKeyboardMarkup.model_validate_json(card["keyboard_json"])
            photo = (
                await self.store.get(self.shop_id, card["customer_id"], card["photo_id"])
                if card["photo_id"]
                else None
            )
            try:
                if photo:
                    sent = await self.bot.send_photo(
                        card["manager_id"],
                        BufferedInputFile(photo.data, filename="return.jpg"),
                        caption=card["text"],
                        reply_markup=keyboard,
                        parse_mode=None,
                    )
                else:
                    sent = await self.bot.send_message(
                        card["manager_id"],
                        card["text"],
                        reply_markup=keyboard,
                        parse_mode=None,
                    )
            except Exception:
                logger.warning("Manager dossier delivery deferred")
                continue
            async with self.database.connect() as connection:
                await connection.execute(
                    "UPDATE manager_cards SET sent_message_id=? WHERE shop_id=? "
                    "AND customer_id=? AND case_id=? AND version=?",
                    (
                        sent.message_id,
                        self.shop_id,
                        card["customer_id"],
                        card["case_id"],
                        card["version"],
                    ),
                )

    async def _set(
        self, customer_id: str, case_id: str, status: str, refund_id: str | None = None
    ) -> None:
        async with self.database.connect() as connection:
            await connection.execute(
                "UPDATE manager_operations SET status=?,refund_id=COALESCE(?,refund_id) "
                "WHERE shop_id=? AND customer_id=? AND case_id=?",
                (status, refund_id, self.shop_id, customer_id, case_id),
            )
            if status == "verified":
                await connection.execute(
                    "UPDATE return_requests SET refund_id=(SELECT refund_id "
                    "FROM manager_operations WHERE shop_id=? AND customer_id=? AND case_id=?) "
                    "WHERE shop_id=? AND id=?",
                    (self.shop_id, customer_id, case_id, self.shop_id, case_id),
                )

    async def _prepare(self, data: FlowData) -> Payload:
        if (
            not data.verified
            or data.is_demo
            or not data.original_payment_id
            or not data.original_amount
            or data.payment_id
            or data.reason == "payment_uncertain"
        ):
            raise ValueError("Сначала сверьте исходную оплату и состояние доплаты.")
        amount = Decimal(data.original_amount)
        payment = unpack(await self.payments.get_payment(payment_id=data.original_payment_id))
        if (
            payment.get("id") != data.original_payment_id
            or payment.get("status") != "succeeded"
            or payment_amount(payment) != amount
        ):
            raise ValueError("Исходный платёж не подтверждён. Выполните сверку.")
        refunds = unpack(await self.payments.get_refunds_list(payment_id=data.original_payment_id))
        if (
            not isinstance(refunds.get("items"), list)
            or refunds.get("next_cursor")
            or any(
                not isinstance(item, dict)
                or item.get("status") != "canceled"
                or item.get("payment_id") != data.original_payment_id
                for item in refunds["items"]
            )
        ):
            raise ValueError("Есть возвраты или неполная история. Выполните ручную сверку.")
        receipts = unpack(await self.payments.get_receipts(payment_id=data.original_payment_id))
        originals = [
            item
            for item in receipts.get("items", [])
            if isinstance(item, dict)
            and item.get("payment_id") == data.original_payment_id
            and item.get("type") == "payment"
            and item.get("status") == "succeeded"
        ]
        if len(originals) != 1:
            raise ValueError("Нужен подтверждённый исходный чек с составом позиций.")
        original = originals[0]
        items = []
        for item in original.get("items", []):
            # Never substitute today's shop VAT for the original receipt.
            price = payment_amount(item)
            quantity = Decimal(str(item["quantity"]))
            if (
                quantity != quantity.to_integral_value()
                or item.get("measure") != "piece"
                or item.get("payment_subject") == "marked"
            ):
                raise ValueError("Передайте исходные позиции и маркировку в учётный контур.")
            items.append(
                ReceiptItem(
                    item["description"],
                    price,
                    item["vat_code"],
                    int(quantity),
                    cast(PaymentSubject, item["payment_subject"]),
                    cast(PaymentMode, item["payment_mode"]),
                )
            )
        contact = data.contact or original.get("customer", {})
        return build_refund_receipt(
            customer=ReceiptCustomer(email=contact.get("email"), phone=contact.get("phone")),
            original_items=items,
            refund_amount=amount,
            tax_system_code=original["tax_system_code"],
            timezone=original.get("timezone"),
        )

    async def _operation(self, turn: Turn, manager_id: int, action: str) -> Payload | None:
        data = turn.data
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            async with connection.execute(
                "SELECT * FROM manager_operations WHERE shop_id=? AND customer_id=? AND case_id=?",
                (self.shop_id, turn.customer_id, data.case_id),
            ) as cursor:
                previous = await cursor.fetchone()
            if previous:
                return dict(previous)
            async with connection.execute(
                "SELECT o.payment_id,o.total_rub,o.payment_status,s.is_demo FROM orders o "
                "JOIN shops s ON s.id=o.shop_id WHERE o.shop_id=? AND o.customer_id=? AND o.id=?",
                (self.shop_id, turn.customer_id, data.order_id),
            ) as cursor:
                order = await cursor.fetchone()
            if (
                not order
                or order[3]
                or data.is_demo
                or data.payment_id
                or data.reason == "payment_uncertain"
            ):
                return None
            if action == "refund" and (
                order[0] != data.original_payment_id
                or order[1] != data.original_amount
                or order[2] != "succeeded"
            ):
                return None
            async with connection.execute(
                "SELECT 1 FROM return_requests WHERE shop_id=? AND order_id=? "
                "AND (status='needs_reconciliation' OR "
                "(id<>? AND status NOT IN ('rejected','canceled'))) LIMIT 1",
                (self.shop_id, data.order_id, data.case_id),
            ) as cursor:
                if await cursor.fetchone():
                    return None
            async with connection.execute(
                "SELECT 1 FROM manager_operations WHERE shop_id=? AND order_id=? "
                "AND action='refund'",
                (self.shop_id, data.order_id),
            ) as cursor:
                if await cursor.fetchone():
                    return None
            await connection.execute(
                "INSERT INTO manager_operations VALUES (?,?,?,?,?,?,?,NULL)",
                (
                    self.shop_id,
                    turn.customer_id,
                    data.case_id,
                    data.order_id,
                    manager_id,
                    action,
                    "creating" if action == "refund" else "rejected",
                ),
            )
        return {"status": "new" if action == "refund" else "rejected", "action": action}

    async def _refund(self, turn: Turn, manager_id: int, action: str) -> str:
        data = turn.data
        assert data.case_id is not None
        # Prepare before the one-shot checkpoint: missing contact/receipt is correctable.
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT status FROM manager_operations WHERE shop_id=? AND customer_id=? "
                "AND case_id=?",
                (self.shop_id, turn.customer_id, data.case_id),
            ) as cursor:
                previous = await cursor.fetchone()
        receipt = None
        if previous is None and action == "refund":
            receipt = await self._prepare(data)
        operation = await self._operation(turn, manager_id, action)
        if operation is None:
            return "Действие заблокировано. Проверьте оплату, магазин и предыдущие операции."
        if operation["status"] == "new":
            try:
                created = unpack(
                    await self.payments.create_refund(
                        payment_id=data.original_payment_id,
                        amount={"value": data.original_amount, "currency": "RUB"},
                        receipt=receipt,
                    )
                )
                refund_id = created.get("id")
                if not isinstance(refund_id, str) or not refund_id:
                    raise ValueError("Missing refund ID")
                await self._set(turn.customer_id, data.case_id, "pending", refund_id)
                operation = {"status": "pending", "refund_id": refund_id, "action": "refund"}
            except Exception:
                await self._set(turn.customer_id, data.case_id, "unknown")
                return "Результат возврата неизвестен. Сверьте операцию вручную; повтор запрещён."
        if operation["status"] == "pending":
            refund_id = operation["refund_id"]
            refund = unpack(await self.payments.get_refund(refund_id=refund_id))
            if (
                refund.get("id") != refund_id
                or refund.get("payment_id") != data.original_payment_id
                or payment_amount(refund) != Decimal(data.original_amount or "0")
                or refund.get("status") != "succeeded"
            ):
                return "Возврат ещё не подтверждён. Проверьте его статус в ЮKassa."
            receipts = unpack(await self.payments.get_receipts(refund_id=refund_id))
            if not any(
                isinstance(item, dict)
                and item.get("refund_id") == refund_id
                and item.get("type") == "refund"
                and item.get("status") == "succeeded"
                for item in receipts.get("items", [])
            ):
                return "Возврат подтверждён; ожидаем фискальный чек."
            await self._set(turn.customer_id, data.case_id, "verified")
            return "verified"
        if operation["status"] in {"verified", "rejected"}:
            return str(operation["status"])
        return "Операция уже захвачена. Нужна ручная сверка без повторного возврата."

    async def _resolve(
        self,
        customer_id: str,
        case_id: str,
        manager_id: int,
        action: str,
        *,
        expected_version: str | None = None,
    ) -> str:
        claimed = await self.flows.claim(self.shop_id, customer_id, "manager:" + token_urlsafe(12))
        if isinstance(claimed, FlowReply):
            return "Заявка занята. Дождитесь окончания обработки."
        outcome = "Заявка устарела."
        try:
            data = claimed.data
            if expected_version is not None and version(data) != expected_version:
                return outcome
            async with self.database.connect() as connection:
                async with connection.execute(
                    "SELECT manager_telegram_id FROM shops WHERE id=?",
                    (self.shop_id,),
                ) as cursor:
                    shop = await cursor.fetchone()
            if (
                shop
                and shop[0] == manager_id
                and data.case_id == case_id
                and data.state in {State.MANAGER_REVIEW, State.AWAITING_MANAGER_EXCHANGE}
            ):
                if data.state == State.AWAITING_MANAGER_EXCHANGE:
                    if action != "reject":
                        return outcome
                    data.reason = "exchange_rejected"
                    await self.flows.save(claimed, State.MANAGER_REVIEW)
                outcome = await self._refund(claimed, manager_id, action)
            elif shop and shop[0] == manager_id and data.case_id == case_id:
                # Closure may have committed before the customer outbox insert.
                async with self.database.connect() as connection:
                    async with connection.execute(
                        "SELECT status FROM manager_operations WHERE shop_id=? "
                        "AND customer_id=? AND case_id=? AND status IN ('verified','rejected')",
                        (self.shop_id, customer_id, case_id),
                    ) as cursor:
                        previous = await cursor.fetchone()
                if previous and data.state == State.SALES:
                    outcome = str(previous[0])
        except Exception:
            logger.warning("Manager action deferred; private provider details suppressed")
            outcome = "Проверьте исходный чек, контакт и статус операции. Автоповтора возврата нет."
        finally:
            await self.flows.release(claimed)
        if outcome in {"verified", "rejected"}:
            # Stable closure key restores the cached reply after a crash before enqueue.
            reply = await self.router.close_case(
                self.shop_id,
                customer_id,
                case_id=case_id,
                manager_id=manager_id,
                event_id="manager:" + case_id,
                rejected=outcome == "rejected",
            )
            if reply.state == State.SALES:
                text = (
                    "Возврат денег и чек подтверждены ЮKassa. "
                    if outcome == "verified"
                    else "Менеджер отклонил заявку. Для уточнений свяжитесь с магазином. "
                )
                if re.fullmatch(r"tg:[1-9][0-9]{0,18}", customer_id):
                    await self.store.enqueue(
                        self.shop_id,
                        customer_id,
                        "manager:notice:" + case_id,
                        int(customer_id[3:]),
                        reply.model_copy(update={"text": text + reply.text}),
                    )
                await self._set(customer_id, case_id, "done")
                return "Решение сохранено; ответ покупателю поставлен в очередь."
        return outcome

    async def callback(self, token: str, manager_id: int) -> str:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT b.*,f.context_json FROM manager_buttons b JOIN shops s "
                "ON s.id=b.shop_id JOIN return_flows f ON f.shop_id=b.shop_id "
                "AND f.customer_id=b.customer_id WHERE b.token=? AND b.shop_id=? "
                "AND b.manager_id=? AND s.manager_telegram_id=?",
                (token, self.shop_id, manager_id, manager_id),
            ) as cursor:
                row = await cursor.fetchone()
        if not row:
            return "Кнопка недоступна этому менеджеру."
        data = FlowData.model_validate_json(row["context_json"])
        if (
            data.case_id != row["case_id"]
            or version(data) != row["version"]
            or data.state not in {State.MANAGER_REVIEW, State.AWAITING_MANAGER_EXCHANGE}
        ):
            return "Кнопка относится к устаревшей заявке."
        if row["action"] == "exchange":
            reply = await self.router.approve_exchange(
                self.shop_id,
                row["customer_id"],
                case_id=row["case_id"],
                manager_id=manager_id,
                event_id="manager:" + token,
                quote_id=data.quote_id,
            )
            await self._exchange_notice(token, row["customer_id"], reply)
            return "Подтверждение обмена обработано."
        if row["action"] not in {"refund", "reject"}:
            return "Действие недоступно."
        return await self._resolve(
            row["customer_id"],
            row["case_id"],
            manager_id,
            row["action"],
            expected_version=row["version"],
        )

    async def _exchange_notice(self, token: str, customer_id: str, reply: FlowReply) -> None:
        if reply.state in {
            State.AWAITING_PAYMENT,
            State.AWAITING_FULFILLMENT,
            State.AWAITING_CONSENT,
            State.AWAITING_CONTACT,
        } and re.fullmatch(r"tg:[1-9][0-9]{0,18}", customer_id):
            await self.store.enqueue(
                self.shop_id,
                customer_id,
                "manager:exchange:" + token,
                int(customer_id[3:]),
                reply,
            )

    async def tick(self) -> None:
        async with self._lock:
            async with self.database.connect() as connection:
                async with connection.execute(
                    "SELECT customer_id,case_id,manager_id,action FROM manager_operations "
                    "WHERE shop_id=? AND status IN ('pending','verified','rejected') LIMIT 50",
                    (self.shop_id,),
                ) as cursor:
                    operations = await cursor.fetchall()
            for operation in operations:
                await self._resolve(*operation)
            async with self.database.connect() as connection:
                async with connection.execute(
                    "SELECT b.token,b.customer_id,r.reply_json FROM manager_buttons b "
                    "JOIN routed_messages r ON r.shop_id=b.shop_id AND r.customer_id=b.customer_id "
                    "AND r.message_id='approve:'||b.manager_id||':manager:'||b.token "
                    "LEFT JOIN telegram_outbox o ON o.shop_id=b.shop_id "
                    "AND o.customer_id=b.customer_id AND o.event_id='manager:exchange:'||b.token "
                    "WHERE b.shop_id=? AND b.action='exchange' AND o.id IS NULL LIMIT 50",
                    (self.shop_id,),
                ) as cursor:
                    replies = await cursor.fetchall()
            for token, customer_id, reply_json in replies:
                await self._exchange_notice(
                    token,
                    customer_id,
                    FlowReply.model_validate_json(reply_json),
                )
            await self._cards()
