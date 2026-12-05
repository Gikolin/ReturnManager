"""Step 8: real SQLite/router/ASGI, mocked MCP reads and no financial writes."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from aiogram import Bot
from fastapi import FastAPI
from pydantic import SecretStr

from src.agent.llm import PhotoTriage
from src.agent.router import SingleChatRouter
from src.agent.state import FlowData, FlowReply, State
from src.bot.storage import TelegramStore
from src.bot.telegram_bot import TelegramAdapter
from src.compliance.webhooks import MAX_NOTIFICATION_BYTES, payment_hint, source_allowed
from src.config import LLMSettings
from src.db import Database
from src.main import AppSettings, create_app, main
from src.mcp_client.yookassa_mcp import MCPResult
from src.web.payment_events import PaymentCase, PaymentMonitor, create_payment_webhook

NO_ENV: dict[str, Any] = {"_env_file": None}
PROXY_TOKEN = "test-proxy-secret-" * 3
BOT_TOKEN = "123456:TEST_ONLY_NOT_A_REAL_TELEGRAM_TOKEN"


def async_test[**P](scenario: Callable[P, Coroutine[Any, Any, None]]) -> Callable[P, None]:
    @wraps(scenario)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        asyncio.run(scenario(*args, **kwargs))

    return run


def payment(*, status: str = "succeeded", value: str = "2000.00", **extra: Any) -> MCPResult:
    payload: dict[str, Any] = {
        "id": "pay-top-up",
        "status": status,
        "amount": {"value": value, "currency": "RUB"},
    }
    payload.update(extra)
    return MCPResult(True, data=payload)


def receipts(status: str = "succeeded") -> MCPResult:
    return MCPResult(
        True,
        data={
            "items": [
                {
                    "payment_id": "pay-top-up",
                    "type": "payment",
                    "status": status,
                }
            ]
        },
    )


def notification(
    payment_id: str = "pay-top-up", event: str = "payment.succeeded"
) -> dict[str, Any]:
    return {
        "type": "notification",
        "event": event,
        "object": {
            "id": payment_id,
            "status": "succeeded",
            "amount": {"value": "0.01", "currency": "USD"},
            "metadata": {"shop_id": "demo_shoes", "customer_id": "foreign"},
            "description": "John Smith buyer@example.com",
        },
    }


@dataclass
class Rig:
    database: Database
    store: TelegramStore
    router: SingleChatRouter
    gateway: Mock
    triage: PhotoTriage
    monitor: PaymentMonitor
    notify: AsyncMock
    app: FastAPI


@asynccontextmanager
async def setup(tmp_path: Path) -> AsyncIterator[Rig]:
    database = Database(tmp_path / "payments.db")
    await database.seed_demo(Path(__file__).resolve().parents[1] / "data")
    store = TelegramStore(database)
    await store.initialize()
    async with database.connect() as connection:
        await connection.execute("UPDATE shops SET is_demo=0 WHERE id='demo_clothing'")
        await connection.execute(
            "UPDATE orders SET customer_id='tg:42' WHERE shop_id='demo_clothing'"
        )
        async with connection.execute(
            "SELECT id FROM orders WHERE shop_id='demo_clothing'"
        ) as cursor:
            order = await cursor.fetchone()
        assert order is not None
        data = FlowData(
            case_id="a" * 32,
            state=State.AWAITING_PAYMENT,
            order_id=str(order[0]),
            original_amount="11900.00",
            original_payment_id="pay-original",
            verified=True,
            payment_id="pay-top-up",
            top_up="2000.00",
            contact={"email": "buyer@example.com"},
        )
        await connection.execute(
            "INSERT INTO sessions(shop_id,customer_id,current_agent,state) "
            "VALUES ('demo_clothing','tg:42','returns_manager','AWAITING_PAYMENT')"
        )
        await connection.execute(
            "INSERT INTO return_flows(shop_id,customer_id,context_json) VALUES (?,?,?)",
            ("demo_clothing", "tg:42", data.model_dump_json()),
        )
    gateway = Mock()
    gateway.get_payment = AsyncMock(return_value=payment(status="pending"))
    gateway.get_receipts = AsyncMock(return_value=receipts())
    gateway.create_payment = AsyncMock(side_effect=AssertionError("No payment creation in step 8"))
    gateway.create_refund = AsyncMock(side_effect=AssertionError("No refunds in step 8"))
    triage = PhotoTriage(LLMSettings(**NO_ENV))
    router = SingleChatRouter(database, gateway, triage, photos=store)
    await router.initialize()

    async def enqueue(case: PaymentCase, reply: FlowReply) -> None:
        await store.enqueue(
            case.shop_id,
            case.customer_id,
            "payment:notice:" + case.case_id,
            42,
            reply,
        )

    notify = AsyncMock(side_effect=enqueue)
    monitor = PaymentMonitor(
        database,
        router,
        gateway,
        shop_id="demo_clothing",
        notify=notify,
    )
    await monitor.initialize()
    app = FastAPI()
    app.state.payment_monitor = monitor
    app.include_router(create_payment_webhook())
    try:
        yield Rig(database, store, router, gateway, triage, monitor, notify, app)
    finally:
        gateway.create_payment.assert_not_awaited()
        gateway.create_refund.assert_not_awaited()
        await triage.aclose()


async def scalar(database: Database, sql: str) -> Any:
    async with database.connect() as connection:
        async with connection.execute(sql) as cursor:
            row = await cursor.fetchone()
    assert row is not None
    return row[0]


async def state(rig: Rig) -> State:
    text = await scalar(
        rig.database, "SELECT context_json FROM return_flows WHERE customer_id='tg:42'"
    )
    return FlowData.model_validate_json(text).state


async def post(
    app: FastAPI,
    *,
    peer: str = "185.71.76.10",
    body: object = None,
    raw: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app, client=(peer, 1234)),
        base_url="http://local",
    ) as client:
        if raw is not None:
            return await client.post("/webhooks/yookassa", content=raw, headers=headers)
        return await client.post("/webhooks/yookassa", json=body or notification(), headers=headers)


def test_source_checks_cover_seven_ranges_boundaries_and_mapped_ipv4() -> None:
    for address in (
        "185.71.76.0",
        "185.71.76.31",
        "185.71.77.31",
        "77.75.153.127",
        "77.75.156.11",
        "77.75.156.35",
        "77.75.154.128",
        "77.75.154.255",
        "2a02:5180::1",
        "::ffff:185.71.76.10",
    ):
        assert source_allowed(address)
    for denied_address in (
        "185.71.76.32",
        "185.71.77.32",
        "77.75.153.128",
        "77.75.154.127",
        "77.75.156.12",
        "2a02:5181::1",
        "127.0.0.1",
        "::1",
        "localhost",
        "::1%lo",
        None,
    ):
        assert not source_allowed(denied_address)


def test_tunnel_requires_loopback_flag_and_separate_secret() -> None:
    assert source_allowed(
        "127.0.0.1", allow_tunnel_proxy=True, proxy_token=PROXY_TOKEN, presented_token=PROXY_TOKEN
    )
    assert source_allowed(
        "::1", allow_tunnel_proxy=True, proxy_token=PROXY_TOKEN, presented_token=PROXY_TOKEN
    )
    assert not source_allowed("127.0.0.1", proxy_token=PROXY_TOKEN, presented_token=PROXY_TOKEN)
    assert not source_allowed(
        "203.0.113.1", allow_tunnel_proxy=True, proxy_token=PROXY_TOKEN, presented_token=PROXY_TOKEN
    )
    assert not source_allowed("127.0.0.1", allow_tunnel_proxy=True)
    assert not source_allowed(
        "127.0.0.1", allow_tunnel_proxy=True, proxy_token=PROXY_TOKEN, presented_token="wrong"
    )


@async_test
async def test_forwarded_headers_cannot_spoof_yookassa_source(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        response = await post(
            h.app,
            peer="203.0.113.1",
            headers={
                "X-Forwarded-For": "185.71.76.10",
                "Forwarded": "for=185.71.76.10",
                "X-Real-IP": "185.71.76.10",
                "X-Webhook-Proxy-Token": PROXY_TOKEN,
            },
        )
        assert response.status_code == 403
        assert not h.monitor._wake.is_set()
        h.gateway.get_payment.assert_not_awaited()


@async_test
async def test_tunnel_webhook_requires_token_and_does_not_trust_payload(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        app = FastAPI()
        app.state.payment_monitor = h.monitor
        app.include_router(create_payment_webhook(allow_tunnel_proxy=True, proxy_token=PROXY_TOKEN))
        assert (await post(app, peer="127.0.0.1")).status_code == 403
        response = await post(app, peer="127.0.0.1", headers={"X-Webhook-Proxy-Token": PROXY_TOKEN})
        assert response.status_code == 200 and h.monitor._wake.is_set()
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_PAYMENT
        h.gateway.get_payment.assert_awaited_once_with(payment_id="pay-top-up")
        h.notify.assert_not_awaited()


@async_test
async def test_repeated_webhooks_are_identical_200_and_confirm_once(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.gateway.get_payment.return_value = payment()
        responses = [await post(h.app) for _ in range(3)]
        assert all(item.status_code == 200 for item in responses)
        assert all(item.json() == {"status": "accepted"} for item in responses)
        assert await state(h) == State.AWAITING_PAYMENT  # HTTP handler performs no provider calls.
        h.gateway.get_payment.assert_not_awaited()
        await h.monitor.tick()
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_FULFILLMENT
        h.notify.assert_awaited_once()
        h.gateway.get_receipts.assert_awaited_once_with(payment_id="pay-top-up")
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1
        assert (
            await scalar(
                h.database, "SELECT count(*) FROM agent_events WHERE state='AWAITING_FULFILLMENT'"
            )
            == 1
        )


@async_test
async def test_unknown_payment_and_foreign_shop_hints_are_ignored(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        foreign = FlowData(
            case_id="foreign",
            state=State.AWAITING_PAYMENT,
            payment_id="foreign-payment",
            top_up="9900.00",
        )
        async with h.database.connect() as connection:
            await connection.execute("UPDATE shops SET is_demo=0 WHERE id='demo_shoes'")
            await connection.execute(
                "INSERT INTO return_flows(shop_id,customer_id,context_json) VALUES (?,?,?)",
                ("demo_shoes", "demo_customer", foreign.model_dump_json()),
            )
        for payment_id in ("unknown", "pay-original", "foreign-payment"):
            response = await post(h.app, body=notification(payment_id))
            assert response.status_code == 200
            assert not h.monitor._wake.is_set()
        await h.monitor.tick()
        assert all(
            call.kwargs == {"payment_id": "pay-top-up"}
            for call in h.gateway.get_payment.call_args_list
        )
        assert (
            await scalar(
                h.database, "SELECT count(*) FROM payment_checks WHERE shop_id='demo_shoes'"
            )
            == 0
        )


@async_test
async def test_irrelevant_events_acknowledged_but_malformed_payloads_rejected(
    tmp_path: Path,
) -> None:
    async with setup(tmp_path) as h:
        for event in ("payment.canceled", "refund.succeeded", "payment.waiting_for_capture"):
            assert (await post(h.app, body=notification(event=event))).status_code == 200
        for raw in (
            b"not JSON",
            b"[]",
            b'{"type":"notification"}',
            b'{"type":"notification","type":"notification","event":"payment.succeeded",'
            b'"object":{"id":"pay-top-up"}}',
        ):
            response = await post(h.app, raw=raw)
            assert response.status_code == 400
        assert not h.monitor._wake.is_set()
        h.gateway.get_payment.assert_not_awaited()
        with pytest.raises(ValueError):
            payment_hint(json.dumps(notification("bad/id")).encode())


@async_test
async def test_chunked_body_limit_without_content_length(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:

        async def chunks() -> AsyncIterator[bytes]:
            yield b" " * MAX_NOTIFICATION_BYTES
            yield b"x"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(h.app, client=("185.71.76.10", 1234)),
            base_url="http://local",
        ) as client:
            response = await client.post("/webhooks/yookassa", content=chunks())
        assert response.status_code == 413
        assert not h.monitor._wake.is_set()
        h.gateway.get_payment.assert_not_awaited()


@async_test
async def test_polling_without_webhook_confirms_and_queues_trusted_chat(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.gateway.get_payment.return_value = payment()
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_FULFILLMENT
        assert h.gateway.get_payment.await_count == 2  # Preflight plus authoritative core check.
        assert await scalar(h.database, "SELECT chat_id FROM telegram_outbox") == 42
        assert await scalar(h.database, "SELECT customer_id FROM telegram_outbox") == "tg:42"
        assert await scalar(h.database, "SELECT done FROM payment_checks") == 1
        await h.monitor.tick()
        assert h.gateway.get_payment.await_count == 2
        reply = FlowReply.model_validate_json(
            await scalar(h.database, "SELECT reply_json FROM telegram_outbox")
        )
        assert reply.payment_url is None and reply.state == State.AWAITING_FULFILLMENT


@async_test
async def test_pending_payment_and_provider_failure_are_retryable(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with setup(tmp_path) as h:
        await h.monitor.tick()
        h.gateway.get_receipts.assert_not_awaited()
        assert await scalar(h.database, "SELECT count(*) FROM routed_messages") == 0
        h.gateway.get_payment.return_value = MCPResult(
            False,
            instruction="buyer@example.com secret-body",
            error_code="transport",
        )
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_PAYMENT
        assert "buyer@example.com" not in caplog.text and "secret-body" not in caplog.text
        h.gateway.get_payment.return_value = payment()
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_FULFILLMENT
        h.notify.assert_awaited_once()


@async_test
async def test_receipt_pending_uses_fresh_event_id_on_next_poll(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.gateway.get_payment.return_value = payment()
        h.gateway.get_receipts.return_value = receipts("pending")
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_PAYMENT
        h.notify.assert_not_awaited()
        first_event = await scalar(h.database, "SELECT message_id FROM routed_messages")
        assert await scalar(h.database, "SELECT event_id FROM payment_checks") is None
        h.gateway.get_receipts.return_value = receipts()
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_FULFILLMENT
        assert await scalar(h.database, "SELECT count(*) FROM routed_messages") == 2
        second_event = "payment:" + str(
            await scalar(h.database, "SELECT event_id FROM payment_checks")
        )
        assert second_event != first_event


@async_test
async def test_provider_id_status_amount_and_currency_cannot_fake_success(tmp_path: Path) -> None:
    variants = (
        payment(id="foreign-payment"),
        payment(status="pending"),
        payment(value="0.01"),
        payment(amount={"value": "2000.00", "currency": "USD"}),
    )
    for index, result in enumerate(variants):
        async with setup(tmp_path / str(index)) as h:
            h.gateway.get_payment.return_value = result
            assert (await post(h.app)).status_code == 200
            await h.monitor.tick()
            assert await state(h) != State.AWAITING_FULFILLMENT
            if h.notify.await_count:
                assert h.notify.call_args.args[1].state == State.MANAGER_REVIEW
            h.gateway.get_receipts.assert_not_awaited()


@async_test
async def test_simultaneous_webhook_and_poll_have_one_transition(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        started, unblock = asyncio.Event(), asyncio.Event()

        async def slow_read(**_kwargs: Any) -> MCPResult:
            started.set()
            await unblock.wait()
            return payment()

        h.gateway.get_payment.side_effect = slow_read
        first = asyncio.create_task(h.monitor.tick())
        await asyncio.wait_for(started.wait(), timeout=5)
        assert (await post(h.app)).status_code == 200
        second = asyncio.create_task(h.monitor.tick())
        unblock.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        h.notify.assert_awaited_once()
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1


@async_test
async def test_restart_recovers_reply_after_confirmation_before_enqueue(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.gateway.get_payment.return_value = payment()
        sink = h.notify.side_effect
        h.notify.side_effect = OSError("private notification failure")
        await h.monitor.tick()
        assert await state(h) == State.AWAITING_FULFILLMENT
        assert await scalar(h.database, "SELECT done FROM payment_checks") == 0
        h.notify.side_effect = sink
        restarted = PaymentMonitor(
            h.database,
            SingleChatRouter(h.database, h.gateway, h.triage),
            h.gateway,
            shop_id="demo_clothing",
            notify=h.notify,
        )
        await restarted.initialize()
        reads = h.gateway.get_payment.await_count
        await restarted.tick()
        assert h.gateway.get_payment.await_count == reads
        assert await scalar(h.database, "SELECT done FROM payment_checks") == 1
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1


@async_test
async def test_crash_after_enqueue_does_not_duplicate_notice(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.gateway.get_payment.return_value = payment()
        original_sink = h.notify.side_effect

        async def enqueue_then_fail(case: PaymentCase, reply: FlowReply) -> None:
            await original_sink(case, reply)
            raise OSError("crash after durable enqueue")

        h.notify.side_effect = enqueue_then_fail
        await h.monitor.tick()
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1
        assert await scalar(h.database, "SELECT done FROM payment_checks") == 0
        h.notify.side_effect = original_sink
        await h.monitor.tick()
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1
        assert await scalar(h.database, "SELECT done FROM payment_checks") == 1
        assert h.gateway.get_payment.await_count == 2


@async_test
async def test_busy_changed_and_demo_flows_are_not_automatically_processed(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        async with h.database.connect() as connection:
            await connection.execute(
                "UPDATE return_flows SET owner_token='busy' WHERE customer_id='tg:42'"
            )
        await h.monitor.tick()
        h.gateway.get_payment.assert_not_awaited()
        async with h.database.connect() as connection:
            await connection.execute(
                "UPDATE return_flows SET owner_token=NULL,"
                "context_json=json_set(context_json,'$.case_id','changed','$.payment_id',NULL) "
                "WHERE customer_id='tg:42'"
            )
        await h.monitor.tick()
        h.gateway.get_payment.assert_not_awaited()
    async with setup(tmp_path / "demo") as h:
        async with h.database.connect() as connection:
            await connection.execute("UPDATE shops SET is_demo=1 WHERE id='demo_clothing'")
        await h.monitor.tick()
        h.gateway.get_payment.assert_not_awaited()


@async_test
async def test_worker_wakes_before_three_second_timeout_and_cancels_cleanly(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        assert h.monitor.interval == 3
        first, second = asyncio.Event(), asyncio.Event()
        calls = 0

        async def tick() -> None:
            nonlocal calls
            calls += 1
            (first if calls == 1 else second).set()

        with patch.object(h.monitor, "tick", tick):
            task = asyncio.create_task(h.monitor.run())
            try:
                await asyncio.wait_for(first.wait(), timeout=2)
                await h.monitor.signal("pay-top-up")
                await asyncio.wait_for(second.wait(), timeout=2)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task


@async_test
async def test_runtime_connects_monitor_stops_workers_and_keeps_real_peer(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        settings = AppSettings(
            **NO_ENV,
            telegram_bot_token=SecretStr(BOT_TOKEN),
            bot_shop_id="demo_clothing",
            dashboard_token=SecretStr("d" * 32),
            database_path=h.database.path,
        )
        with pytest.raises(ValueError, match="TUNNEL_PROXY_TOKEN"):
            settings.model_copy(update={"allow_tunnel_proxy": True}).validate_runtime()
        assert "tunnel_proxy_token" not in repr(settings)
        payments, triage = MagicMock(), MagicMock()
        payments.__aenter__ = AsyncMock(return_value=h.gateway)
        payments.__aexit__ = AsyncMock()
        triage.__aenter__ = AsyncMock(return_value=h.triage)
        triage.__aexit__ = AsyncMock()
        bot = Bot(BOT_TOKEN)
        started, stopped = asyncio.Event(), []

        async def worker(*_args: Any) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(True)

        try:
            with (
                patch("src.main.configure_logging"),
                patch("src.main.MCPSettings"),
                patch("src.main.LLMSettings"),
                patch("src.main.YooKassaMCPClient", return_value=payments),
                patch("src.main.PhotoTriage", return_value=triage),
                patch("src.main.Bot", return_value=bot),
                patch.object(TelegramAdapter, "poll", worker),
                patch.object(TelegramAdapter, "retry_deliveries", worker),
                patch.object(PaymentMonitor, "run", worker),
            ):
                app = create_app(settings)
                async with app.router.lifespan_context(app):
                    await asyncio.wait_for(started.wait(), timeout=2)
                    assert app.state.payment_monitor.interval == 3
                    assert app.state.payment_monitor.shop_id == "demo_clothing"
                assert len(stopped) == 3
                with (
                    patch("src.main.AppSettings", return_value=settings),
                    patch("src.main.uvicorn.run") as serve,
                ):
                    main()
                    assert serve.call_args.kwargs["proxy_headers"] is False
        finally:
            await bot.session.close()
