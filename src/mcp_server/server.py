"""Session-scoped domain MCP tools; no payment credentials or financial side effects.

Run locally over stdio:
python -m src.mcp_server.server --database demo.db --shop demo_clothing --customer demo_customer
The router must create each service with an authenticated shop/customer scope.
Only trusted application code registers photos, never tool arguments or paths.
"""

import argparse
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import mcp.types as mt
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from pydantic import ValidationError
from pydantic_settings import SettingsError

from src.agent.llm import MAX_PHOTO_BYTES, PhotoTriage
from src.compliance.pii import redact_payload
from src.compliance.vat_54fz import ComplianceError
from src.compliance.vat_54fz import calculate_exchange_delta as exchange_quote
from src.config import LLMSettings
from src.db import Database

logger = logging.getLogger(__name__)
type Payload = dict[str, Any]
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
TOOL_FIELDS = {
    "find_order_and_alternatives": ({"order_id"}, {"order_id"}),
    "calculate_exchange_delta": (
        {"order_id", "replacement_sku"},
        {"order_id", "replacement_sku", "discount_rub"},
    ),
    "inspect_return_photo": ({"order_id", "photo_id"}, {"order_id", "photo_id"}),
}


class DomainError(ValueError):
    """Safe instruction without echoing model-controlled inputs."""


@dataclass(frozen=True)
class PhotoInput:
    data: bytes = field(repr=False)
    caption: str = field(default="", repr=False)


@dataclass(frozen=True)
class _Case:
    sku: str
    name: str
    category: str
    paid_amount: Decimal
    payment_status: str
    trust_mode: str
    discount_limit: Decimal
    is_demo: bool
    has_return_request: bool


class ReturnDomain:
    def __init__(
        self,
        database: Database,
        *,
        shop_id: str,
        customer_id: str,
        triage: PhotoTriage,
        photos: Mapping[tuple[str, str], PhotoInput] | None = None,
        known_names: Sequence[str] = (),
    ) -> None:
        if not shop_id.strip() or not customer_id.strip():
            raise ValueError("Укажите аутентифицированный магазин и покупателя.")
        self.database = database
        self._shop_id, self._customer_id = shop_id, customer_id
        self._triage = triage
        self._photos = dict(photos or {})
        self._known_names = tuple(known_names)
        if any(len(photo.data) > MAX_PHOTO_BYTES for photo in self._photos.values()):
            raise ValueError("Уменьшите размер фотографий до допустимого лимита.")

    async def _case(self, order_id: str) -> _Case:
        if not _ID.fullmatch(order_id):
            raise DomainError("Укажите ID заказа из текущей сессии, без текста или URL.")
        async with self.database.connect() as connection:
            async with connection.execute(
                """SELECT o.total_rub, o.payment_status, i.sku, i.quantity, i.unit_price_rub,
                          p.name, p.category, s.trust_mode, s.max_auto_discount_percent, s.is_demo,
                          EXISTS (SELECT 1 FROM return_requests r
                              WHERE r.shop_id=o.shop_id AND r.order_id=o.id
                              AND r.status NOT IN ('rejected', 'canceled')) AS has_return_request
                   FROM orders o JOIN shops s ON s.id=o.shop_id
                   JOIN order_items i ON i.shop_id=o.shop_id AND i.order_id=o.id
                   JOIN products p ON p.shop_id=i.shop_id AND p.sku=i.sku
                   WHERE o.shop_id=? AND o.customer_id=? AND o.id=?""",
                (self._shop_id, self._customer_id, order_id),
            ) as cursor:
                rows = list(await cursor.fetchall())
        if not rows:
            raise DomainError(
                "Заказ не найден в текущей сессии. Уточните номер или передайте менеджеру."
            )
        if len(rows) != 1 or rows[0]["quantity"] != 1:
            raise DomainError(
                "В заказе несколько вещей. Передайте выбор возвращаемой позиции менеджеру."
            )
        row = rows[0]
        paid = Decimal(str(row["unit_price_rub"]))
        if paid != Decimal(str(row["total_rub"])):
            raise DomainError("Суммы заказа расходятся. Перепроверьте оплату с менеджером.")
        return _Case(
            str(row["sku"]),
            str(row["name"]),
            str(row["category"]),
            paid,
            str(row["payment_status"]),
            str(row["trust_mode"]),
            Decimal(str(row["max_auto_discount_percent"])),
            bool(row["is_demo"]) and row["payment_status"] == "demo",
            bool(row["has_return_request"]),
        )

    async def find_order_and_alternatives(self, order_id: str) -> Payload:
        case = await self._case(order_id)
        async with self.database.connect() as connection:
            async with connection.execute(
                """SELECT sku, name, size, color, price_rub, stock_qty, is_upsell
                   FROM products WHERE shop_id=? AND category=? AND sku!=? AND stock_qty>0
                   ORDER BY is_upsell DESC, sku LIMIT 5""",
                (self._shop_id, case.category, case.sku),
            ) as cursor:
                alternatives = [dict(row) for row in await cursor.fetchall()]
        safe: Payload = redact_payload(
            {
                "ok": True,
                "order": {
                    "order_id": order_id,
                    "sku": case.sku,
                    "name": case.name,
                    "paid_amount_rub": format(case.paid_amount, ".2f"),
                    "payment_status": case.payment_status,
                    "is_demo": case.is_demo,
                },
                "alternatives": alternatives,
            },
            known_names=self._known_names,
        )
        return safe

    async def calculate_exchange_delta(
        self,
        order_id: str,
        replacement_sku: str,
        discount_rub: str = "0.00",
    ) -> Payload:
        case = await self._case(order_id)
        if case.payment_status != "succeeded" and not case.is_demo:
            raise DomainError(
                "Сначала подтвердите исходный платёж через get_payment; пока передайте менеджеру."
            )
        if case.has_return_request:
            raise DomainError("По заказу уже есть заявка на возврат. Проверьте её с менеджером.")
        if not _ID.fullmatch(replacement_sku) or replacement_sku == case.sku:
            raise DomainError("Выберите другой SKU из доступных альтернатив текущего магазина.")
        replacement = await self.database.get_product(self._shop_id, replacement_sku)
        if (
            replacement is None
            or replacement.stock_qty <= 0
            or replacement.category != case.category
        ):
            raise DomainError("Замена недоступна. Выберите товар в наличии из той же категории.")
        if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,2})?", discount_rub):
            raise DomainError(
                "Укажите скидку строкой вида 500.00; цены и лимит берутся из магазина."
            )
        quote = exchange_quote(
            case.paid_amount,
            replacement.price_rub,
            discount=Decimal(discount_rub),
            max_discount_percent=case.discount_limit,
        )
        return {
            "ok": True,
            "delta_rub": format(quote.delta, ".2f"),
            "top_up_rub": format(quote.top_up, ".2f"),
            "refund_due_rub": format(quote.refund_due, ".2f"),
            "replacement_total_rub": format(quote.final_amount, ".2f"),
            "is_demo": case.is_demo,
            "requires_manager": quote.requires_manager or case.trust_mode == "cautious",
            "instruction": "Это расчёт. Проверьте фото и согласие клиента "
            "перед оформлением операции.",
        }

    async def inspect_return_photo(self, order_id: str, photo_id: str) -> Payload:
        case = await self._case(order_id)
        if not _ID.fullmatch(photo_id):
            raise DomainError(
                "Передайте ID фотографии из текущей заявки, без URL или пути к файлу."
            )
        photo = self._photos.get((order_id, photo_id))
        if photo is None:
            raise DomainError(
                "Фотография не найдена в текущей заявке. Запросите фото вещи у покупателя."
            )
        result = await self._triage.inspect(
            photo.data, caption=photo.caption, known_names=self._known_names
        )
        data: Payload = {
            "ok": result.ok,
            "requires_manager": result.requires_manager
            or case.trust_mode == "cautious"
            or case.has_return_request,
            "instruction": result.instruction,
        }
        if result.verdict is not None:
            data["verdict"] = result.verdict.model_dump()
            data["source"] = "untrusted_visual_observation"
        if not result.ok:
            data["error_code"] = result.error_code
        if data["requires_manager"]:
            data["instruction"] = (
                "Передайте заявку менеджеру для уточнения; не обещайте автоматический возврат."
            )
        return data

    async def aclose(self) -> None:
        await self._triage.aclose()


def _error(instruction: str) -> ToolResult:
    return ToolResult(
        content=instruction,
        structured_content={"ok": False, "requires_manager": True, "instruction": instruction},
        is_error=True,
    )


class _InputBoundary(Middleware):
    """Reject unknown fields/types before framework errors could echo raw arguments."""

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        fields = TOOL_FIELDS.get(context.message.name)
        args = context.message.arguments or {}
        if fields is None:
            return _error("Выберите доменный инструмент из tools/list.")
        required, allowed = fields
        if (
            not required <= args.keys()
            or args.keys() - allowed
            or any(type(value) is not str or len(value) > 128 for value in args.values())
        ):
            return _error(
                "Используйте только строковые поля из tools/list; цены и настройки менять нельзя."
            )
        try:
            return await call_next(context)
        except Exception:
            return _error(
                "Не удалось обработать запрос. Проверьте поля tools/list или передайте менеджеру."
            )


async def _guarded(call: Callable[[], Awaitable[Payload]]) -> ToolResult:
    try:
        data = await call()
        if not data.get("ok"):
            return _error(str(data.get("instruction", "Передайте заявку менеджеру.")))
        return ToolResult(structured_content=data)
    except (DomainError, ComplianceError) as exc:
        return _error(str(exc))
    except Exception:
        logger.warning("Domain tool failed; manager handoff required")
        return _error(
            "Данные временно недоступны. Передайте заявку менеджеру, не создавайте операцию."
        )


def create_server(domain: ReturnDomain, *, close_triage: bool = False) -> FastMCP:
    @asynccontextmanager
    async def lifespan(_server: FastMCP) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close_triage:
                await domain.aclose()

    server = FastMCP(
        "returns-manager-mcp",
        mask_error_details=True,
        # Validate in our middleware so SDK schema errors cannot echo PII before it runs.
        strict_input_validation=False,
        middleware=[_InputBoundary()],
        lifespan=lifespan,
        instructions="Только первичная проверка возврата. "
        "Деньги и логистику исполняет доверенное ядро.",
    )

    @server.tool(
        description="Найти заказ покупателя и до пяти замен в наличии.",
        output_schema=None,
        annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    )
    async def find_order_and_alternatives(order_id: str) -> ToolResult:
        return await _guarded(lambda: domain.find_order_and_alternatives(order_id))

    @server.tool(
        description="Рассчитать доплату по заказу и SKU с лимитом скидки магазина.",
        output_schema=None,
        annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    )
    async def calculate_exchange_delta(
        order_id: str, replacement_sku: str, discount_rub: str = "0.00"
    ) -> ToolResult:
        return await _guarded(
            lambda: domain.calculate_exchange_delta(order_id, replacement_sku, discount_rub)
        )

    @server.tool(
        description="Проверить фото вещи: бирка, брак, следы носки и уверенность.",
        output_schema=None,
        annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
    )
    async def inspect_return_photo(order_id: str, photo_id: str) -> ToolResult:
        return await _guarded(lambda: domain.inspect_return_photo(order_id, photo_id))

    return server


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="returns_manager.db")
    parser.add_argument("--shop", required=True)
    parser.add_argument("--customer", required=True)
    args = parser.parse_args(argv)
    try:
        settings = LLMSettings()
    except (ValidationError, SettingsError, ValueError, OSError):
        parser.exit(1, "Проверьте настройки VLM в .env.\n")
    triage = PhotoTriage(settings)
    domain = ReturnDomain(
        Database(args.database), shop_id=args.shop, customer_id=args.customer, triage=triage
    )
    create_server(domain, close_triage=True).run(transport="stdio", show_banner=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
