"""Exact arithmetic and receipt builders: no calls to payment or fiscal services."""

import asyncio
import json
from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from src.compliance.vat_54fz import (
    VAT_CODES,
    ComplianceError,
    MarkingCode,
    ReceiptCustomer,
    ReceiptItem,
    advance_vat_code,
    build_54fz_exchange_payload,
    build_receipt,
    build_refund_receipt,
    calculate_exchange_delta,
    money,
    vat_amount,
)
from src.config import MCPSettings
from src.mcp_client.yookassa_mcp import PROTOCOL_VERSION, YooKassaMCPClient

D = Decimal
CUSTOMER = ReceiptCustomer(email="buyer@example.com")


def item(price: str = "11900.00", vat: int = 11, **kwargs: Any) -> ReceiptItem:
    return ReceiptItem("Куртка", D(price), vat, **kwargs)


def test_demo_quote_and_discount_boundary() -> None:
    quote = calculate_exchange_delta(
        D("11900.00"), D("13900.00"), discount=D("500.00"), max_discount_percent=D("5")
    )
    assert quote.final_amount == D("13400.00")
    assert quote.top_up == D("1500.00")
    assert quote.refund_due == 0 and not quote.requires_manager
    assert calculate_exchange_delta(
        D("1"), D("10"), discount=D("0.50"), max_discount_percent=D("5")
    ).discount == D("0.50")
    with pytest.raises(ComplianceError, match="лимит"):
        calculate_exchange_delta(D("1"), D("10"), discount=D("0.51"), max_discount_percent=D("5"))


def test_discount_cap_rounds_down_without_exceeding_policy() -> None:
    with pytest.raises(ComplianceError, match="лимит"):
        calculate_exchange_delta(
            D("0.50"), D("0.99"), discount=D("0.10"), max_discount_percent=D("10")
        )


@pytest.mark.parametrize("new,delta,manager", [("11900", "0", False), ("9900", "-2000", True)])
def test_zero_and_negative_delta(new: str, delta: str, manager: bool) -> None:
    quote = calculate_exchange_delta(D("11900"), D(new))
    assert quote.delta == D(delta) and quote.requires_manager == manager
    assert quote.top_up == 0 and quote.refund_due == D(delta).copy_abs()


@pytest.mark.parametrize(
    "invalid",
    [
        1.01,
        "1.01",
        True,
        D("NaN"),
        D("Infinity"),
        D("-Infinity"),
        D("0.001"),
        D("10000000000000000"),
    ],
)
def test_money_rejects_float_text_and_non_kopecks(invalid: Any) -> None:
    with pytest.raises(ComplianceError):
        money(invalid)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("original_amount", D("0")),
        ("replacement_amount", D("-1")),
        ("discount", D("-1")),
        ("max_discount_percent", D("101")),
    ],
)
def test_quote_invalid_prices_and_policy(field: str, bad: Decimal) -> None:
    args = {"original_amount": D("100"), "replacement_amount": D("200")}
    args[field] = bad
    with pytest.raises(ComplianceError):
        calculate_exchange_delta(**args)


def test_money_math_does_not_depend_on_global_decimal_context() -> None:
    with localcontext() as context:
        context.prec = 3
        quote = calculate_exchange_delta(
            D("11900"), D("13900"), discount=D("500"), max_discount_percent=D("5")
        )
        assert quote.top_up == D("1500.00")
        assert money(D("12345.67")) == D("12345.67")
        assert vat_amount(D("122"), 11) == D("22.00")


@pytest.mark.parametrize(
    "code,advance,percent",
    [
        (1, 1, "0"),
        (2, 2, "0"),
        (3, 5, "10"),
        (4, 6, "20"),
        (5, 5, "10"),
        (6, 6, "20"),
        (7, 9, "5"),
        (8, 10, "7"),
        (9, 9, "5"),
        (10, 10, "7"),
        (11, 12, "22"),
        (12, 12, "22"),
    ],
)
def test_vat_codes_and_advance_rates(code: int, advance: int, percent: str) -> None:
    assert advance_vat_code(code) == advance
    assert VAT_CODES[code].percent == D(percent)


def test_vat_round_half_up() -> None:
    assert vat_amount(D("0.03"), 11) == D("0.01")
    assert vat_amount(D("122.00"), 12) == D("22.00")
    assert vat_amount(D("105.00"), 7) == D("5.00")
    assert vat_amount(D("107.00"), 8) == D("7.00")


def test_receipt_multiple_items_is_json_serializable_and_exact() -> None:
    receipt = build_receipt(
        customer=CUSTOMER,
        items=[item("0.10", quantity=3), item("0.29")],
        amount=D("0.59"),
        tax_system_code=1,
    )
    assert receipt["items"][0]["quantity"] == 3
    assert receipt["items"][0]["amount"] == {"value": "0.10", "currency": "RUB"}
    assert receipt["internet"] is True
    assert json.loads(json.dumps(receipt)) == receipt
    with pytest.raises(ComplianceError, match="сумм"):
        build_receipt(customer=CUSTOMER, items=[item("0.10")], amount=D("0.11"), tax_system_code=1)


@pytest.mark.parametrize("bad", [0, 13, True, "11"])
def test_invalid_vat_code_is_not_coerced(bad: Any) -> None:
    with pytest.raises(ComplianceError):
        item(vat=bad).to_payload()


@pytest.mark.parametrize(
    "customer",
    [ReceiptCustomer(), ReceiptCustomer(email="wrong"), ReceiptCustomer(phone="8 (900) 1234567")],
)
def test_bad_customer_has_safe_error(customer: ReceiptCustomer) -> None:
    with pytest.raises(ComplianceError):
        customer.to_payload()


def test_contacts_are_not_in_repr_and_phone_is_normalized() -> None:
    assert ReceiptCustomer(phone="+79001234567").to_payload() == {"phone": "79001234567"}
    assert "buyer@example.com" not in repr(CUSTOMER)
    assert "private-code" not in repr(MarkingCode("private-code"))


@pytest.mark.parametrize(
    "change",
    [
        {"quantity": 0},
        {"quantity": True},
        {"description": ""},
        {"description": "x" * 129},
        {"payment_mode": "incorrect"},
        {"payment_subject": "marked"},
    ],
)
def test_invalid_receipt_item(change: dict[str, Any]) -> None:
    with pytest.raises(ComplianceError):
        replace(item(), **change).to_payload()


def test_marked_goods_require_timezone_and_keep_original_codes() -> None:
    marked = item(marking=MarkingCode("encoded-data-matrix", 1, 10), payment_subject="marked")
    with pytest.raises(ComplianceError, match="timezone"):
        build_receipt(customer=CUSTOMER, items=[marked], amount=D("11900"), tax_system_code=1)
    receipt = build_receipt(
        customer=CUSTOMER, items=[marked], amount=D("11900"), tax_system_code=1, timezone=7
    )
    assert receipt["items"][0]["mark_code_info"] == {"gs_1m": "encoded-data-matrix"}
    assert receipt["items"][0]["mark_quantity"] == {"numerator": 1, "denominator": 10}
    assert receipt["items"][0]["mark_mode"] == "0"


def test_refund_preserves_historic_vat_and_partial_quantity() -> None:
    receipt = build_refund_receipt(
        customer=CUSTOMER,
        original_items=[item("100", 4, quantity=2)],
        refund_amount=D("200"),
        tax_system_code=1,
    )
    assert receipt["items"][0]["vat_code"] == 4
    assert receipt["items"][0]["payment_mode"] == "full_payment"
    with pytest.raises(ComplianceError):
        build_refund_receipt(
            customer=CUSTOMER,
            original_items=[item("100", 4, quantity=2)],
            refund_amount=D("150"),
            tax_system_code=1,
        )


def test_two_stage_exchange_balances_credit_and_top_up_without_second_charge() -> None:
    original, replacement = item(vat=4), item("13900.00", 11)
    payload = build_54fz_exchange_payload(
        customer=CUSTOMER,
        original_item=original,
        replacement_item=replacement,
        discount=D("500"),
        max_discount_percent=D("5"),
        tax_system_code=1,
    )
    payment = payload["advance_payment"]
    assert payment["amount"]["value"] == "1500.00"
    assert payment["receipt"]["items"][0]["payment_mode"] == "advance"
    assert payment["receipt"]["items"][0]["vat_code"] == 12
    closing = payload["external_fiscalization"]
    assert closing["status"] == "prepared" and closing["requires_cash_register"]
    assert closing["return_document"]["items"][0]["vat_code"] == 4
    new = closing["replacement_document"]
    assert new["items"][0]["payment_mode"] == "full_payment"
    assert new["items"][0]["amount"]["value"] == "13400.00"
    assert new["settlements"] == [
        {"type": "consideration", "amount": {"value": "11900.00", "currency": "RUB"}},
        {"type": "prepayment", "amount": {"value": "1500.00", "currency": "RUB"}},
    ]
    assert original.unit_price == D("11900") and replacement.unit_price == D("13900")


def test_even_exchange_has_no_zero_payment_and_cheaper_exchange_requires_manager() -> None:
    payload = build_54fz_exchange_payload(
        customer=CUSTOMER, original_item=item(), replacement_item=item(), tax_system_code=1
    )
    assert payload["advance_payment"] is None
    assert len(payload["external_fiscalization"]["replacement_document"]["settlements"]) == 1
    with pytest.raises(ComplianceError, match="менеджеру"):
        build_54fz_exchange_payload(
            customer=CUSTOMER,
            original_item=item(),
            replacement_item=item("9900"),
            tax_system_code=1,
        )


def test_generated_advance_and_refund_pass_existing_mcp_contract() -> None:
    calls: list[dict[str, Any]] = []

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(405)
        body = json.loads(request.content)
        result: dict[str, Any]
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}}
        elif body["method"] == "tools/list":
            result = {
                "tools": [
                    {"name": name, "inputSchema": {}}
                    for name in ("create_payment", "create_refund")
                ]
            }
        else:
            calls.append(body["params"])
            result = {"content": [], "isError": False}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    async def scenario() -> None:
        config: dict[str, Any] = {"_env_file": None, "yookassa_mcp_token": SecretStr("mock-token")}
        async with YooKassaMCPClient(
            MCPSettings(**config), transport=httpx.MockTransport(server)
        ) as client:
            payload = build_54fz_exchange_payload(
                customer=CUSTOMER,
                original_item=item(),
                replacement_item=item("13900"),
                tax_system_code=1,
            )
            assert (await client.create_payment(**payload["advance_payment"])).ok
            refund = build_refund_receipt(
                customer=CUSTOMER,
                original_items=[item(vat=4)],
                refund_amount=D("11900"),
                tax_system_code=1,
            )
            assert (
                await client.create_refund(
                    payment_id="mock-payment",
                    receipt=refund,
                    amount={"value": "11900.00", "currency": "RUB"},
                )
            ).ok
            with localcontext() as context:
                context.prec = 1
                partial = build_receipt(
                    customer=CUSTOMER,
                    items=[item("0.29", quantity=3, payment_mode="partial_prepayment")],
                    amount=D("0.87"),
                    tax_system_code=1,
                )
                assert (
                    await client.create_payment(
                        receipt=partial, amount={"value": "0.87", "currency": "RUB"}
                    )
                ).ok
        assert len(calls) == 3

    asyncio.run(scenario())
