"""Pure Decimal calculations and receipt payloads; this module never sends money.

Inputs must come from verified orders/catalog/settings, never from chat or LLM
text. Receipt contacts and payloads contain PII and must not be logged. Exchange
closing documents are register drafts: the hackathon MCP cannot send them.

Parameter reference:
https://yookassa.ru/developers/payment-acceptance/receipts/54fz/other-services/parameters-values
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, localcontext
from types import MappingProxyType
from typing import Any, Literal

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
MAX_MONEY = Decimal("9999999999999999.99")
MONEY_CONTEXT = Context(prec=50, rounding=ROUND_HALF_UP)
type PaymentMode = Literal["advance", "full_payment", "full_prepayment", "partial_prepayment"]
type PaymentSubject = Literal["commodity", "marked", "non_marked", "service", "payment"]
type Payload = dict[str, Any]


class ComplianceError(ValueError):
    """An instruction for the caller that never echoes user data."""


@dataclass(frozen=True)
class VatRate:
    label: str
    percent: Decimal
    calculated: bool = False


VAT_CODES = MappingProxyType(
    {
        1: VatRate("Без НДС", ZERO),
        2: VatRate("НДС 0%", ZERO),
        3: VatRate("НДС 10%", Decimal("10")),
        4: VatRate("НДС 20%", Decimal("20")),
        5: VatRate("НДС 10/110", Decimal("10"), True),
        6: VatRate("НДС 20/120", Decimal("20"), True),
        7: VatRate("НДС 5%", Decimal("5")),
        8: VatRate("НДС 7%", Decimal("7")),
        9: VatRate("НДС 5/105", Decimal("5"), True),
        10: VatRate("НДС 7/107", Decimal("7"), True),
        11: VatRate("НДС 22%", Decimal("22")),
        12: VatRate("НДС 22/122", Decimal("22"), True),
    }
)


def money(value: Decimal) -> Decimal:
    """Require exact kopecks, independent of the caller's decimal context."""
    if not isinstance(value, Decimal) or not value.is_finite() or value.copy_abs() > MAX_MONEY:
        raise ComplianceError("Передайте конечную сумму в Decimal в допустимом диапазоне.")
    with localcontext(MONEY_CONTEXT):
        rounded = value.quantize(CENT)
    if rounded != value:
        raise ComplianceError(
            "Укажите денежную сумму с точностью до копейки, без скрытого округления."
        )
    return ZERO if rounded == 0 else rounded


def _positive(value: Decimal) -> Decimal:
    result = money(value)
    if result <= 0:
        raise ComplianceError("Укажите положительную цену или сумму операции.")
    return result


def _vat(code: int) -> VatRate:
    if type(code) is not int or code not in VAT_CODES:
        raise ComplianceError(
            "Укажите vat_code от 1 до 12 из настроек магазина или исходного чека."
        )
    return VAT_CODES[code]


def advance_vat_code(code: int) -> int:
    """Use the calculated rate for advance receipts; do not rewrite historic refunds."""
    _vat(code)
    return {3: 5, 4: 6, 7: 9, 8: 10, 11: 12}.get(code, code)


def vat_amount(gross: Decimal, vat_code: int) -> Decimal:
    """VAT included in a gross price, rounded half up to kopecks."""
    gross = _positive(gross)
    rate = _vat(vat_code).percent
    with localcontext(MONEY_CONTEXT):
        return (gross * rate / (Decimal("100") + rate)).quantize(CENT)


@dataclass(frozen=True)
class ExchangeQuote:
    original_amount: Decimal
    replacement_amount: Decimal
    discount: Decimal
    final_amount: Decimal
    delta: Decimal

    @property
    def top_up(self) -> Decimal:
        return self.delta if self.delta > 0 else ZERO

    @property
    def refund_due(self) -> Decimal:
        return self.delta.copy_abs() if self.delta < 0 else ZERO

    @property
    def requires_manager(self) -> bool:
        return self.delta < 0


def calculate_exchange_delta(
    original_amount: Decimal,
    replacement_amount: Decimal,
    *,
    discount: Decimal = ZERO,
    max_discount_percent: Decimal = ZERO,
) -> ExchangeQuote:
    """Calculate signed delta; merchant discount cap is a percentage of the new price."""
    original, replacement = _positive(original_amount), _positive(replacement_amount)
    discount, percent = money(discount), money(max_discount_percent)
    if discount < 0 or not ZERO <= percent <= Decimal("100"):
        raise ComplianceError("Укажите скидку >= 0 и лимит автоскидки от 0 до 100 процентов.")
    with localcontext(MONEY_CONTEXT):
        limit = (replacement * percent / Decimal("100")).quantize(CENT, rounding=ROUND_DOWN)
        if discount > limit:
            raise ComplianceError(
                "Скидка превышает лимит магазина. Уменьшите её или передайте менеджеру."
            )
        final = replacement - discount
        if final <= 0:
            raise ComplianceError("Стоимость новой вещи после скидки должна быть положительной.")
        delta = final - original
    return ExchangeQuote(original, replacement, discount, money(final), money(delta))


@dataclass(frozen=True)
class ReceiptCustomer:
    email: str | None = field(default=None, repr=False)
    phone: str | None = field(default=None, repr=False)

    def to_payload(self) -> Payload:
        result: Payload = {}
        if self.email is not None:
            if not isinstance(self.email, str) or not re.fullmatch(
                r"[^\s@]+@[^\s@]+\.[^\s@]+", self.email
            ):
                raise ComplianceError("Укажите корректный email покупателя для чека.")
            result["email"] = self.email
        if self.phone is not None:
            if not isinstance(self.phone, str) or not re.fullmatch(
                r"\+?[1-9][0-9]{6,14}", self.phone
            ):
                raise ComplianceError(
                    "Укажите телефон покупателя в международном формате для чека."
                )
            result["phone"] = self.phone.removeprefix("+")
        if not result:
            raise ComplianceError("Запросите email или телефон для чека в защищённом контуре.")
        return result


@dataclass(frozen=True)
class MarkingCode:
    gs_1m: str = field(repr=False)
    numerator: int | None = None
    denominator: int | None = None

    def to_payload(self) -> Payload:
        if not isinstance(self.gs_1m, str) or not self.gs_1m.strip():
            raise ComplianceError("Добавьте код маркировки товара из учётной системы.")
        result: Payload = {"mark_code_info": {"gs_1m": self.gs_1m}, "mark_mode": "0"}
        if self.numerator is not None or self.denominator is not None:
            if (
                type(self.numerator) is not int
                or type(self.denominator) is not int
                or not 1 <= self.numerator < self.denominator
            ):
                raise ComplianceError(
                    "Для дробной маркировки укажите 1 <= numerator < denominator."
                )
            result["mark_quantity"] = {"numerator": self.numerator, "denominator": self.denominator}
        return result


@dataclass(frozen=True)
class ReceiptItem:
    description: str = field(repr=False)
    unit_price: Decimal
    vat_code: int
    quantity: int = 1
    payment_subject: PaymentSubject = "commodity"
    payment_mode: PaymentMode = "full_payment"
    marking: MarkingCode | None = field(default=None, repr=False)

    @property
    def total(self) -> Decimal:
        if type(self.quantity) is not int or not 1 <= self.quantity <= 999999999999999999:
            raise ComplianceError(
                "Укажите положительное целое количество товара в допустимом диапазоне."
            )
        with localcontext(MONEY_CONTEXT):
            return _positive(_positive(self.unit_price) * self.quantity)

    def to_payload(self) -> Payload:
        if not isinstance(self.description, str) or not 1 <= len(self.description.strip()) <= 128:
            raise ComplianceError("Укажите название позиции чека длиной от 1 до 128 символов.")
        _vat(self.vat_code)
        if self.payment_mode not in {
            "advance",
            "full_payment",
            "full_prepayment",
            "partial_prepayment",
        }:
            raise ComplianceError("Укажите корректный payment_mode для чека.")
        if self.payment_subject not in {"commodity", "marked", "non_marked", "service", "payment"}:
            raise ComplianceError("Укажите поддерживаемый payment_subject позиции чека.")
        if self.payment_subject == "marked" and self.marking is None:
            raise ComplianceError("Добавьте код маркировки для маркированного товара.")
        _ = self.total
        result: Payload = {
            "description": self.description,
            "amount": _amount_payload(_positive(self.unit_price)),
            "quantity": self.quantity,
            "vat_code": self.vat_code,
            "measure": "piece",
            "payment_subject": self.payment_subject,
            "payment_mode": self.payment_mode,
        }
        if self.marking is not None:
            result.update(self.marking.to_payload())
        return result


def _amount_payload(value: Decimal) -> Payload:
    return {"value": format(money(value), ".2f"), "currency": "RUB"}


def build_receipt(
    *,
    customer: ReceiptCustomer,
    items: Sequence[ReceiptItem],
    amount: Decimal,
    tax_system_code: int,
    timezone: int | None = None,
) -> Payload:
    """Build a receipt for create_payment/create_invoice/create_refund, with exact sum."""
    expected = _positive(amount)
    if type(tax_system_code) is not int or not 1 <= tax_system_code <= 6:
        raise ComplianceError("Укажите tax_system_code от 1 до 6 из настроек магазина.")
    if not 1 <= len(items) <= 100:
        raise ComplianceError("Добавьте от 1 до 100 позиций чека.")
    rows = [item.to_payload() for item in items]
    with localcontext(MONEY_CONTEXT):
        total = sum((item.total for item in items), start=ZERO)
    if total != expected:
        raise ComplianceError("Сумма позиций чека должна точно совпадать с суммой операции.")
    result: Payload = {
        "customer": customer.to_payload(),
        "items": rows,
        "internet": True,
        "tax_system_code": tax_system_code,
    }
    marked = any(item.marking is not None for item in items)
    if timezone is not None or marked:
        if type(timezone) is not int or not 1 <= timezone <= 11:
            raise ComplianceError("Для маркированного товара укажите timezone от 1 до 11.")
        result["timezone"] = timezone
    return result


def build_refund_receipt(
    *,
    customer: ReceiptCustomer,
    original_items: Sequence[ReceiptItem],
    refund_amount: Decimal,
    tax_system_code: int,
    timezone: int | None = None,
) -> Payload:
    """Retain the original VAT/mode; caller selects only the quantities being refunded."""
    return build_receipt(
        customer=customer,
        items=original_items,
        amount=refund_amount,
        tax_system_code=tax_system_code,
        timezone=timezone,
    )


def build_54fz_exchange_payload(
    *,
    customer: ReceiptCustomer,
    original_item: ReceiptItem,
    replacement_item: ReceiptItem,
    tax_system_code: int,
    discount: Decimal = ZERO,
    max_discount_percent: Decimal = ZERO,
    timezone: int | None = None,
) -> Payload:
    """One-item exchange: advance payment plus external register drafts on handover.

    Closing drafts record return of the original item and sale of its replacement
    using consideration (the original value) and prepayment (the top-up). They
    never imply an automatic create_refund or another charge. A lower-priced
    replacement must go through the manager's refund workflow instead.
    """
    if original_item.quantity != 1 or replacement_item.quantity != 1:
        raise ComplianceError(
            "Оформляйте обмен по одной вещи или передайте несколько позиций менеджеру."
        )
    original_item.to_payload()
    replacement_item.to_payload()
    quote = calculate_exchange_delta(
        original_item.total,
        replacement_item.total,
        discount=discount,
        max_discount_percent=max_discount_percent,
    )
    if quote.requires_manager:
        raise ComplianceError(
            "Нужен возврат разницы. Передайте обмен менеджеру, не создавайте автоплатёж."
        )
    new_item = replace(replacement_item, unit_price=quote.final_amount, payment_mode="full_payment")
    old_receipt = build_refund_receipt(
        customer=customer,
        original_items=[original_item],
        refund_amount=quote.original_amount,
        tax_system_code=tax_system_code,
        timezone=timezone,
    )
    new_receipt = build_receipt(
        customer=customer,
        items=[new_item],
        amount=quote.final_amount,
        tax_system_code=tax_system_code,
        timezone=timezone,
    )
    settlements = [{"type": "consideration", "amount": _amount_payload(quote.original_amount)}]
    payment: Payload | None = None
    if quote.top_up > 0:
        advance = ReceiptItem(
            "Аванс за обмен товара",
            quote.top_up,
            advance_vat_code(replacement_item.vat_code),
            payment_subject="payment",
            payment_mode="advance",
        )
        payment = {
            "amount": _amount_payload(quote.top_up),
            "receipt": build_receipt(
                customer=customer,
                items=[advance],
                amount=quote.top_up,
                tax_system_code=tax_system_code,
            ),
        }
        settlements.append({"type": "prepayment", "amount": _amount_payload(quote.top_up)})
    return {
        "advance_payment": payment,
        "external_fiscalization": {
            "status": "prepared",
            "requires_cash_register": True,
            "trigger": "original_item_accepted_and_replacement_handed_over",
            "return_document": {
                "type": "refund",
                **old_receipt,
                "settlements": [
                    {"type": "consideration", "amount": _amount_payload(quote.original_amount)}
                ],
            },
            "replacement_document": {"type": "payment", **new_receipt, "settlements": settlements},
        },
    }
