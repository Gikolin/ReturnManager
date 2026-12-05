"""Step 7 boundaries: real router/SQLite and aiogram dispatch, no network calls."""

import asyncio
import io
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from aiogram import Bot
from aiogram.filters import CommandObject
from aiogram.types import CallbackQuery, Message, Update
from fastapi import FastAPI, Request
from PIL import Image
from pydantic import SecretStr
from starlette.types import Message as ASGIMessage

from src.agent.llm import MAX_PHOTO_BYTES, PhotoTriage, PhotoVerdict, TriageResult
from src.agent.router import SingleChatRouter
from src.bot.storage import TelegramStore
from src.bot.telegram_bot import BoundedImage, TelegramAdapter
from src.config import LLMSettings
from src.db import Database
from src.main import AppSettings, create_app
from src.mcp_client.yookassa_mcp import MCPResult, TraceEvent
from src.web.routes import EventFeed, create_web_router, event_stream

KEY_A = "a" * 32
KEY_B = "b" * 32
BOT_TOKEN = "123456:TEST_ONLY_NOT_A_REAL_TELEGRAM_TOKEN"
NO_ENV: dict[str, Any] = {"_env_file": None}


def async_test[**P](scenario: Callable[P, Coroutine[Any, Any, None]]) -> Callable[P, None]:
    @wraps(scenario)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        asyncio.run(scenario(*args, **kwargs))

    return run


def message(number: int = 1, **overrides: Any) -> Message:
    payload: dict[str, Any] = {
        "message_id": number,
        "date": 1,
        "chat": {"id": 42, "type": "private"},
        "from": {"id": 42, "is_bot": False, "first_name": "John", "last_name": "Smith"},
        "text": "Когда доставка?",
    }
    payload.update(overrides)
    return Message.model_validate(payload)


def callback(data: str, *, user: int = 42, query_id: str = "click") -> CallbackQuery:
    return CallbackQuery.model_validate(
        {
            "id": query_id,
            "chat_instance": "private-instance",
            "data": data,
            "from": {"id": user, "is_bot": False, "first_name": "John", "last_name": "Smith"},
            "message": message(chat={"id": user, "type": "private"}).model_dump(by_alias=True),
        }
    )


@dataclass
class Harness:
    database: Database
    store: TelegramStore
    bot: Bot
    adapter: TelegramAdapter
    payments: Mock
    triage: PhotoTriage
    inspect: AsyncMock
    send: AsyncMock
    sales: AsyncMock
    download: AsyncMock
    photo: bytes


@asynccontextmanager
async def setup(tmp_path: Path) -> AsyncIterator[Harness]:
    database = Database(tmp_path / "telegram.db")
    await database.seed_demo(Path(__file__).resolve().parents[1] / "data")
    async with database.connect() as connection:
        await connection.execute("UPDATE shops SET is_demo=0 WHERE id='demo_clothing'")
        await connection.execute(
            "UPDATE orders SET customer_id='tg:42',payment_status='succeeded',"
            "payment_id='pay-original' WHERE shop_id='demo_clothing'"
        )
    image = io.BytesIO()
    Image.new("RGB", (20, 20), "blue").save(image, format="PNG")
    photo = image.getvalue()
    payments = Mock()
    payments.get_payments_list = AsyncMock(return_value=MCPResult(True, data={"items": []}))
    payments.get_payment = AsyncMock(
        return_value=MCPResult(
            True,
            data={
                "id": "pay-original",
                "status": "succeeded",
                "amount": {"value": "11900.00", "currency": "RUB"},
            },
        )
    )
    payments.get_refunds_list = AsyncMock(return_value=MCPResult(True, data={"items": []}))
    payments.create_payment = AsyncMock(
        return_value=MCPResult(
            True,
            data={
                "id": "pay-top-up",
                "status": "pending",
                "amount": {"value": "2000.00", "currency": "RUB"},
                "confirmation": {"confirmation_url": "https://yoomoney.ru/checkout/mock"},
            },
        )
    )
    triage = PhotoTriage(LLMSettings(**NO_ENV))
    inspect = AsyncMock(
        return_value=TriageResult(
            True,
            PhotoVerdict(
                has_tag=True,
                defect_detected=False,
                wear_signs=False,
                confidence=0.95,
                summary="Бирка видна.",
            ),
            False,
            "",
        )
    )
    sales = AsyncMock(return_value="Уточним доставку.")
    store = TelegramStore(database)
    bot = Bot(BOT_TOKEN)
    send = AsyncMock(return_value=message(100))

    async def download_file(*_args: Any, **kwargs: Any) -> None:
        kwargs["destination"].write(photo)

    download = AsyncMock(side_effect=download_file)
    with (
        patch.object(bot, "send_message", send),
        patch.object(
            bot,
            "get_file",
            AsyncMock(
                return_value=Mock(
                    file_path="photos/image.png",
                    file_size=len(photo),
                )
            ),
        ),
        patch.object(bot, "download_file", download),
        patch.object(bot, "answer_callback_query", AsyncMock()),
        patch.object(triage, "inspect", inspect),
    ):
        router = SingleChatRouter(database, payments, triage, photos=store, sales=sales)
        adapter = TelegramAdapter(bot, router, store, shop_id="demo_clothing")
        await adapter.initialize()
        try:
            yield Harness(
                database,
                store,
                bot,
                adapter,
                payments,
                triage,
                inspect,
                send,
                sales,
                download,
                photo,
            )
        finally:
            await triage.aclose()
            await bot.session.close()


def photo_message(number: int = 1, caption: str = "Фото вещи") -> Message:
    return message(
        number,
        text=None,
        caption=caption,
        photo=[
            {
                "file_id": "telegram-photo",
                "file_unique_id": "unique",
                "width": 20,
                "height": 20,
                "file_size": 100,
            }
        ],
    )


async def scalar(database: Database, sql: str) -> Any:
    async with database.connect() as connection:
        async with connection.execute(sql) as cursor:
            row = await cursor.fetchone()
    assert row is not None
    return row[0]


@async_test
async def test_dispatcher_uses_telegram_identity_and_redacts_names(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        msg = message(text="John Smith buyer@example.com: доставка? customer_id=demo_customer")
        await h.adapter.dispatcher.feed_update(h.bot, Update(update_id=1, message=msg))
        text = h.sales.call_args.args[0]
        assert "John Smith" not in text and "buyer@example.com" not in text
        assert await scalar(h.database, "SELECT customer_id FROM telegram_outbox") == "tg:42"
        assert await scalar(h.database, "SELECT shop_id FROM telegram_outbox") == "demo_clothing"
        h.payments.create_payment.assert_not_awaited()


@async_test
async def test_group_bot_and_mismatched_chat_are_ignored(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        bot_sender: dict[str, Any] = {"from": {"id": 42, "is_bot": True, "first_name": "Bot"}}
        for msg in (
            message(chat={"id": -42, "type": "group"}),
            message(**bot_sender),
            message(chat={"id": 43, "type": "private"}),
        ):
            await h.adapter.message(msg)
        h.sales.assert_not_awaited()
        h.send.assert_not_awaited()


@async_test
async def test_start_links_cannot_change_shop_and_unknown_shop_fails(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        msg = message(
            text="/start shop_demo_shoes",
            entities=[
                {"type": "bot_command", "offset": 0, "length": 6},
            ],
        )
        await h.adapter.dispatcher.feed_update(h.bot, Update(update_id=1, message=msg))
        assert "другому магазину" in h.send.call_args.args[1]
        await h.adapter.start(message(), CommandObject(command="start", args="shop_demo_clothing"))
        assert "Здравствуйте" in h.send.call_args.args[1]
        missing = TelegramAdapter(h.bot, h.adapter.router, h.store, shop_id="missing")
        with pytest.raises(ValueError, match="магазин"):
            await missing.initialize()
        h.sales.assert_not_awaited()


@async_test
async def test_photo_survives_restart_and_is_reused_at_handoff(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        await h.adapter.message(photo_message(caption="John Smith buyer@example.com: фото"))
        store = TelegramStore(h.database)
        router = SingleChatRouter(h.database, h.payments, h.triage, photos=store)
        restarted = TelegramAdapter(h.bot, router, store, shop_id="demo_clothing")
        await restarted.initialize()
        await restarted.message(message(2, text="Хочу вернуть куртку"))
        assert (
            await scalar(h.database, "SELECT state FROM sessions WHERE customer_id='tg:42'")
            == "AWAITING_CONSENT"
        )
        h.inspect.assert_awaited_once()
        assert h.inspect.call_args.kwargs["known_names"] == ("John Smith",)
        h.download.assert_awaited_once()
        caption = await scalar(h.database, "SELECT caption FROM telegram_photos")
        assert "John Smith" not in caption and "buyer@example.com" not in caption
        photo_id = await scalar(h.database, "SELECT photo_id FROM telegram_photos")
        assert await store.get("demo_shoes", "tg:42", photo_id) is None
        assert await store.get("demo_clothing", "tg:43", photo_id) is None
        saved = await store.get("demo_clothing", "tg:42", photo_id)
        assert saved and saved.data.startswith(b"\xff\xd8")


@async_test
async def test_oversized_and_invalid_photos_never_reach_router(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        msg = photo_message()
        assert msg.photo
        huge = msg.model_copy(
            update={
                "photo": [
                    msg.photo[0].model_copy(
                        update={"file_size": MAX_PHOTO_BYTES + 1},
                    )
                ]
            }
        )
        await h.adapter.message(huge)
        h.download.assert_not_awaited()
        with patch.object(
            h.bot,
            "get_file",
            AsyncMock(
                return_value=Mock(
                    file_path="image",
                    file_size=MAX_PHOTO_BYTES + 1,
                )
            ),
        ):
            await h.adapter.message(msg)
        h.download.assert_not_awaited()
        with pytest.raises(ValueError):
            BoundedImage().write(b"x" * (MAX_PHOTO_BYTES + 1))

        async def invalid(*_args: Any, **kwargs: Any) -> None:
            kwargs["destination"].write(b"not an image")

        with patch.object(h.bot, "download_file", AsyncMock(side_effect=invalid)):
            await h.adapter.message(msg)
        assert await scalar(h.database, "SELECT count(*) FROM telegram_photos") == 0
        h.sales.assert_not_awaited()


@async_test
async def test_only_own_shared_contact_is_accepted(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        contact = {"phone_number": "+79991234567", "first_name": "John", "user_id": 43}
        await h.adapter.message(message(1, text=None, contact=contact))
        h.sales.assert_not_awaited()
        contact["user_id"] = 42
        await h.adapter.message(message(2, text=None, contact=contact))
        context = json.loads(
            await scalar(
                h.database, "SELECT context_json FROM return_flows WHERE customer_id='tg:42'"
            )
        )
        assert context["contact"] == {"phone": "79991234567"}
        assert "79991234567" not in h.sales.call_args.args[0]


@async_test
async def test_duplicate_update_does_not_duplicate_confirmed_delivery(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        for _ in range(2):
            await h.adapter.dispatcher.feed_update(h.bot, Update(update_id=1, message=message()))
        h.sales.assert_awaited_once()
        h.send.assert_awaited_once()
        assert await scalar(h.database, "SELECT count(*) FROM telegram_outbox") == 1


@async_test
async def test_failed_delivery_is_retried_after_restart_without_rerouting(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        h.send.side_effect = TimeoutError("private error that must not be logged")
        await h.adapter.message(message())
        assert await scalar(h.database, "SELECT sent_message_id FROM telegram_outbox") is None
        h.send.side_effect = None
        await TelegramStore(h.database).deliver(h.bot, "demo_clothing")
        await h.adapter.message(message())
        h.sales.assert_awaited_once()
        assert h.send.await_count == 2
        assert await scalar(h.database, "SELECT sent_message_id FROM telegram_outbox") == 100


@async_test
async def test_opaque_customer_button_creates_payment_once_and_delivers_url(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        await h.adapter.message(photo_message(caption="Хочу вернуть куртку buyer@example.com"))
        keyboard = h.send.call_args.kwargs["reply_markup"]
        data = keyboard.inline_keyboard[0][0].callback_data
        assert data.startswith("c:") and len(data.encode()) < 64
        assert "accept_exchange" not in data
        for event_id in ("click-1", "click-2"):
            await h.adapter.dispatcher.feed_update(
                h.bot,
                Update(
                    update_id=len(event_id),
                    callback_query=callback(data, query_id=event_id),
                ),
            )
        h.payments.create_payment.assert_awaited_once()
        assert h.send.await_count == 2
        paid_keyboard = h.send.call_args.kwargs["reply_markup"]
        assert paid_keyboard.inline_keyboard[0][0].url == "https://yoomoney.ru/checkout/mock"
        assert h.send.call_args.kwargs["parse_mode"] is None


@async_test
async def test_foreign_stale_and_forged_manager_buttons_are_ignored(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        await h.adapter.message(photo_message(caption="Хочу вернуть куртку buyer@example.com"))
        data = h.send.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
        await h.adapter.callback(callback(data, user=43))
        await h.adapter.callback(callback("approve_exchange"))
        await h.adapter.callback(callback("close_case"))
        await h.adapter.callback(callback("confirm_payment"))
        async with h.database.connect() as connection:
            await connection.execute(
                "UPDATE return_flows "
                "SET context_json=json_set(context_json,'$.case_id','new-case') "
                "WHERE customer_id='tg:42'"
            )
        await h.adapter.callback(callback(data))
        h.payments.create_payment.assert_not_awaited()
        assert h.send.await_count == 1


async def dashboard_setup(tmp_path: Path) -> tuple[Database, EventFeed, FastAPI]:
    database = Database(tmp_path / "events.db")
    await database.seed_demo(Path(__file__).resolve().parents[1] / "data")
    async with database.connect() as connection:
        for shop in ("demo_clothing", "demo_shoes"):
            await connection.execute(
                "INSERT INTO agent_events "
                "(shop_id,customer_id,case_id,kind,state,from_agent,to_agent) "
                "VALUES (?, 'private-customer', ?, 'HANDOFF','AWAITING_ORDER',"
                "'sales','returns_manager')",
                (shop, "case-" + shop),
            )
    feed = EventFeed(database)
    app = FastAPI()
    app.include_router(create_web_router(feed, {KEY_A: "demo_clothing", KEY_B: "demo_shoes"}))
    return database, feed, app


@async_test
async def test_dashboard_requires_header_token_and_has_no_customer_write_api(
    tmp_path: Path,
) -> None:
    _, _, app = await dashboard_setup(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://local"
    ) as client:
        for path in ("/events", "/api/events", "/api/events?token=" + KEY_A):
            response = await client.get(path)
            assert response.status_code == 401
        assert (
            await client.get("/api/events", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (await client.post("/approve_exchange")).status_code == 404
        page = await client.get("/")
        assert page.status_code == 200 and "text/event-stream" not in page.text
        assert (
            KEY_A not in page.text
            and "localStorage" not in page.text
            and "innerHTML" not in page.text
        )


@async_test
async def test_history_and_mcp_traces_are_scoped_and_contain_only_metadata(tmp_path: Path) -> None:
    _, feed, app = await dashboard_setup(tmp_path)
    trace = TraceEvent("request-1", "tools/call", "get_payment", "ok", 10, 1)
    feed.trace_sink("demo_clothing")(trace)
    feed.trace_sink("demo_shoes")(TraceEvent("other-request", "tools/list", None, "ok", 5, 1))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://local"
    ) as client:
        response = await client.get(
            "/api/events?shop_id=demo_shoes",
            headers={
                "Authorization": "Bearer " + KEY_A,
            },
        )
        assert response.status_code == 200
        frames = response.json()["events"]
        assert [frame["event"] for frame in frames] == ["agent", "mcp"]
        assert set(json.loads(frames[0]["data"])) == {
            "id",
            "case_id",
            "kind",
            "state",
            "from_agent",
            "to_agent",
        }
        assert "demo_shoes" not in response.text and "other-request" not in response.text
        assert "private-customer" not in response.text and "context_json" not in response.text
        assert "Authorization" not in response.text
        assert "no-store" in (await client.get("/")).headers["cache-control"]


@async_test
async def test_sse_stream_replays_from_cursor_and_closes_on_disconnect(tmp_path: Path) -> None:
    _, feed, _ = await dashboard_setup(tmp_path)
    request = Mock(spec=Request)
    request.is_disconnected = AsyncMock(return_value=False)
    stream = event_stream(cast(Request, request), feed, "demo_clothing", None)
    assert await anext(stream) == {"comment": "connected"}
    frame = await anext(stream)
    assert frame["event"] == "agent" and "HANDOFF" in frame["data"]
    await stream.aclose()
    frames, cursor = await feed.batch("demo_clothing", frame["id"])
    assert frames == [] and cursor == frame["id"]
    request.is_disconnected.return_value = True
    disconnected = event_stream(cast(Request, request), feed, "demo_clothing", cursor)
    assert await anext(disconnected) == {"comment": "connected"}
    with pytest.raises(StopAsyncIteration):
        await anext(disconnected)


@async_test
async def test_trace_buffer_is_bounded_and_restart_cursor_keeps_durable_offset(
    tmp_path: Path,
) -> None:
    database, feed, app = await dashboard_setup(tmp_path)
    sink = feed.trace_sink("demo_clothing")
    for index in range(205):
        sink(TraceEvent(str(index), "tools/list", None, "ok", 1, 1))
    frames, cursor = await feed.batch("demo_clothing")
    assert sum(frame["event"] == "mcp" for frame in frames) == 200
    assert any(frame["event"] == "gap" for frame in frames)
    restarted = EventFeed(database)
    restarted.trace_sink("demo_clothing")(TraceEvent("new", "tools/list", None, "ok", 1, 1))
    replay, _ = await restarted.batch("demo_clothing", cursor)
    assert [frame["event"] for frame in replay] == ["mcp"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://local"
    ) as client:
        response = await client.get(
            "/events",
            headers={
                "Authorization": "Bearer " + KEY_A,
                "Last-Event-ID": "invalid-private-text",
            },
        )
        assert response.status_code == 400 and "invalid-private-text" not in response.text


@async_test
async def test_application_lifespan_cancels_workers_and_closes_clients(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        settings = AppSettings(
            **NO_ENV,
            telegram_bot_token=SecretStr(BOT_TOKEN),
            bot_shop_id="demo_clothing",
            dashboard_token=SecretStr(KEY_A),
            database_path=h.database.path,
        )
        payments, triage = AsyncMock(), AsyncMock()
        payments.__aenter__.return_value = payments
        triage.__aenter__.return_value = triage
        stopped: list[str] = []

        async def worker(*_args: Any) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append("stopped")

        close = AsyncMock()
        with (
            patch("src.main.configure_logging"),
            patch("src.main.MCPSettings"),
            patch("src.main.LLMSettings"),
            patch("src.main.YooKassaMCPClient", return_value=payments),
            patch("src.main.PhotoTriage", return_value=triage),
            patch("src.main.Bot", return_value=h.bot),
            patch.object(h.bot.session, "close", close),
            patch.object(TelegramAdapter, "poll", worker),
            patch.object(TelegramAdapter, "retry_deliveries", worker),
        ):
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                await asyncio.sleep(0)
            assert len(stopped) == 2
            payments.__aexit__.assert_awaited_once()
            triage.__aexit__.assert_awaited_once()
            close.assert_awaited_once()


def test_missing_runtime_secrets_fail_safely() -> None:
    settings = AppSettings(
        **NO_ENV,
        telegram_bot_token=SecretStr(""),
        bot_shop_id="",
        dashboard_token=SecretStr(""),
    )
    with pytest.raises(RuntimeError, match="BOT_SHOP_ID") as error:
        create_app(settings)
    assert BOT_TOKEN not in str(error.value)
    assert "SecretStr" not in repr(settings)


@async_test
async def test_real_sse_response_sends_frames_and_observes_disconnect(tmp_path: Path) -> None:
    _, _, app = await dashboard_setup(tmp_path)
    disconnected = asyncio.Event()
    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(value: ASGIMessage) -> None:
        messages.append(dict(value))
        if b"event: agent" in value.get("body", b""):
            disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/events",
        "raw_path": b"/events",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", ("Bearer " + KEY_A).encode())],
        "client": ("127.0.0.1", 1234),
        "server": ("local", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    headers = dict(messages[0]["headers"])
    assert headers[b"content-type"].startswith(b"text/event-stream")
    assert headers[b"cache-control"] == b"no-store"
    body = b"".join(item.get("body", b"") for item in messages)
    assert b"HANDOFF" in body and b"id: " in body
    assert KEY_A.encode() not in body and b"private-customer" not in body


@async_test
async def test_poll_cancellation_joins_aiogram_internal_listener(tmp_path: Path) -> None:
    async with setup(tmp_path) as h:
        started, stopped = asyncio.Event(), asyncio.Event()

        async def listener(**kwargs: Any) -> None:
            assert kwargs["handle_as_tasks"] is False
            assert kwargs["allowed_updates"] == ["message", "callback_query"]
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        with patch.object(h.adapter.dispatcher, "_polling", listener):
            task = asyncio.create_task(h.adapter.poll())
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert stopped.is_set()
