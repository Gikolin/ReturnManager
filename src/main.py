"""One-process Telegram long polling and read-only FastAPI/SSE dashboard.

Run: python -m src.main. One server process/worker per Telegram bot is required.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import uvicorn
from aiogram import Bot
from fastapi import FastAPI
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.agent.llm import PhotoTriage
from src.agent.router import SingleChatRouter
from src.agent.state import FlowReply
from src.bot.manager import ManagerApproval
from src.bot.storage import TelegramStore
from src.bot.telegram_bot import TelegramAdapter
from src.compliance.pii import PIILogFilter
from src.config import LLMSettings, MCPSettings
from src.db import Database
from src.mcp_client.yookassa_mcp import YooKassaMCPClient
from src.web.payment_events import PaymentCase, PaymentMonitor, create_payment_webhook
from src.web.routes import EventFeed, create_web_router

logger = logging.getLogger(__name__)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: SecretStr = Field(default=SecretStr(""), repr=False)
    bot_shop_id: str = Field(default="", max_length=64)
    dashboard_token: SecretStr = Field(default=SecretStr(""), repr=False)
    database_path: Path = Path("returns_manager.db")
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    allow_demo: bool = False
    allow_tunnel_proxy: bool = False
    tunnel_proxy_token: SecretStr = Field(default=SecretStr(""), repr=False)
    payment_poll_interval_seconds: float = Field(default=3, ge=1, le=60)

    def validate_runtime(self) -> None:
        if not self.bot_shop_id or not self.telegram_bot_token.get_secret_value():
            raise ValueError("Укажите BOT_SHOP_ID и TELEGRAM_BOT_TOKEN для запуска.")
        if len(self.dashboard_token.get_secret_value()) < 32:
            raise ValueError("Задайте случайный DASHBOARD_TOKEN длиной не менее 32 символов.")
        if self.allow_tunnel_proxy and len(self.tunnel_proxy_token.get_secret_value()) < 32:
            raise ValueError("Для локального туннеля задайте TUNNEL_PROXY_TOKEN длиной 32+.")


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO)
    # Suppress SDK/HTTP diagnostics that can include bot tokens, payloads or names.
    for name in ("aiogram", "aiohttp", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    for name in ("", "uvicorn", "uvicorn.error"):
        for handler in logging.getLogger(name).handlers:
            if not any(isinstance(item, PIILogFilter) for item in handler.filters):
                handler.addFilter(PIILogFilter())


def create_app(settings: AppSettings | None = None) -> FastAPI:
    try:
        settings = settings or AppSettings()
        settings.validate_runtime()
    except Exception:
        raise RuntimeError(
            "Проверьте BOT_SHOP_ID, TELEGRAM_BOT_TOKEN, DASHBOARD_TOKEN (32+ символа) "
            "и параметры запуска. Значения настроек скрыты."
        ) from None
    database = Database(settings.database_path)
    feed = EventFeed(database)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        async with AsyncExitStack() as stack:
            try:
                payments = await stack.enter_async_context(
                    YooKassaMCPClient(
                        MCPSettings(),
                        trace_sink=feed.trace_sink(settings.bot_shop_id),
                    )
                )
                triage = await stack.enter_async_context(PhotoTriage(LLMSettings()))
                bot = Bot(settings.telegram_bot_token.get_secret_value())
            except Exception:
                raise RuntimeError("Проверьте MCP, VLM и Telegram; значения скрыты.") from None
            stack.push_async_callback(bot.session.close)
            store = TelegramStore(database)
            router = SingleChatRouter(
                database,
                payments,
                triage,
                photos=store,
                allow_demo=settings.allow_demo,
            )
            manager = ManagerApproval(bot, router, store, payments, shop_id=settings.bot_shop_id)
            adapter = TelegramAdapter(
                bot, router, store, shop_id=settings.bot_shop_id, manager=manager,
            )
            await adapter.initialize()

            async def notify_payment(case: PaymentCase, reply: FlowReply) -> None:
                if not re.fullmatch(r"tg:[1-9][0-9]{0,18}", case.customer_id):
                    raise ValueError("Не найден доверенный Telegram-чат покупателя.")
                await store.enqueue(
                    case.shop_id,
                    case.customer_id,
                    "payment:notice:" + case.case_id,
                    int(case.customer_id[3:]),
                    reply,
                )

            monitor = PaymentMonitor(
                database,
                router,
                payments,
                shop_id=settings.bot_shop_id,
                notify=notify_payment,
                interval=settings.payment_poll_interval_seconds,
            )
            await monitor.initialize()
            _app.state.payment_monitor = monitor
            # TaskGroup cancels siblings on failure; clients close only after tasks finish.
            async with asyncio.TaskGroup() as group:
                polling = group.create_task(adapter.poll(), name="telegram-polling")
                deliveries = group.create_task(adapter.retry_deliveries(), name="telegram-outbox")
                payment_checks = group.create_task(monitor.run(), name="payment-polling")
                try:
                    yield
                finally:
                    polling.cancel()
                    deliveries.cancel()
                    payment_checks.cancel()

    app = FastAPI(title="Returns Manager", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.include_router(
        create_web_router(
            feed,
            {settings.dashboard_token.get_secret_value(): settings.bot_shop_id},
        )
    )
    app.include_router(
        create_payment_webhook(
            allow_tunnel_proxy=settings.allow_tunnel_proxy,
            proxy_token=settings.tunnel_proxy_token.get_secret_value(),
        )
    )
    return app


def main() -> None:
    configure_logging()
    try:
        settings = AppSettings()
        app = create_app(settings)
    except Exception:
        logger.error("Проверьте настройки запуска, BOT_SHOP_ID и отдельный DASHBOARD_TOKEN.")
        raise SystemExit(1) from None
    # Disable URL access logs: malformed client URLs can themselves contain secrets.
    uvicorn.run(
        app,
        host=settings.app_host,
        port=settings.app_port,
        access_log=False,
        proxy_headers=False,
        workers=1,
    )


if __name__ == "__main__":
    main()
