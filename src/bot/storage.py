"""Private photos, opaque customer buttons and a durable Telegram reply outbox.

Run one transport worker per bot/database. These tables contain private data;
dashboard readers must never query them.
"""

import asyncio
from secrets import token_urlsafe

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.agent.state import Choice, FlowReply
from src.db import Database
from src.mcp_server.server import PhotoInput

CUSTOMER_ACTIONS = frozenset({"accept_exchange", "decline_exchange"})
SCHEMA = """
CREATE TABLE IF NOT EXISTS telegram_photos (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    image BLOB NOT NULL,
    caption TEXT NOT NULL,
    PRIMARY KEY (shop_id,customer_id,photo_id)
) STRICT;
CREATE TABLE IF NOT EXISTS telegram_buttons (
    token TEXT PRIMARY KEY,
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    case_id TEXT,
    action TEXT NOT NULL,
    value TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS telegram_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    reply_json TEXT NOT NULL,
    keyboard_json TEXT,
    sent_message_id INTEGER,
    UNIQUE (shop_id,customer_id,event_id)
) STRICT;
"""


class TelegramStore:
    def __init__(self, database: Database) -> None:
        self.database = database
        self._delivery_lock = asyncio.Lock()

    async def initialize(self) -> None:
        await self.database.initialize()
        async with self.database.connect() as connection:
            await connection.executescript(SCHEMA)

    async def put(self, shop_id: str, customer_id: str, photo_id: str, photo: PhotoInput) -> None:
        async with self.database.connect() as connection:
            await connection.execute(
                "INSERT INTO telegram_photos VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                (shop_id, customer_id, photo_id, photo.data, photo.caption),
            )

    async def get(self, shop_id: str, customer_id: str, photo_id: str) -> PhotoInput | None:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT image,caption FROM telegram_photos "
                "WHERE shop_id=? AND customer_id=? AND photo_id=?",
                (shop_id, customer_id, photo_id),
            ) as cursor:
                row = await cursor.fetchone()
        return PhotoInput(bytes(row[0]), str(row[1])) if row else None

    async def button(
        self, token: str, shop_id: str, customer_id: str, chat_id: int
    ) -> Choice | None:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT b.action,b.value FROM telegram_buttons b JOIN return_flows f "
                "ON f.shop_id=b.shop_id AND f.customer_id=b.customer_id "
                "WHERE b.token=? AND b.shop_id=? AND b.customer_id=? AND b.chat_id=? "
                "AND b.case_id=json_extract(f.context_json,'$.case_id')",
                (token, shop_id, customer_id, chat_id),
            ) as cursor:
                row = await cursor.fetchone()
        if not row or row[0] not in CUSTOMER_ACTIONS:
            return None
        return Choice(label="", action=str(row[0]), value=str(row[1]))

    async def enqueue(
        self, shop_id: str, customer_id: str, event_id: str, chat_id: int, reply: FlowReply
    ) -> None:
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            async with connection.execute(
                "SELECT 1 FROM telegram_outbox WHERE shop_id=? AND customer_id=? AND event_id=?",
                (shop_id, customer_id, event_id),
            ) as cursor:
                if await cursor.fetchone():
                    return
            rows: list[list[InlineKeyboardButton]] = []
            for choice in reply.options:
                if choice.action not in CUSTOMER_ACTIONS:
                    continue
                token = token_urlsafe(18)
                await connection.execute(
                    "INSERT INTO telegram_buttons VALUES (?,?,?,?,?,?,?)",
                    (
                        token,
                        shop_id,
                        customer_id,
                        chat_id,
                        reply.case_id,
                        choice.action,
                        choice.value,
                    ),
                )
                rows.append([InlineKeyboardButton(text=choice.label, callback_data="c:" + token)])
            if reply.payment_url:
                rows.append([InlineKeyboardButton(text="Оплатить в ЮKassa", url=reply.payment_url)])
            keyboard = InlineKeyboardMarkup(inline_keyboard=rows) if rows else None
            await connection.execute(
                "INSERT INTO telegram_outbox "
                "(shop_id,customer_id,event_id,chat_id,reply_json,keyboard_json) "
                "VALUES (?,?,?,?,?,?)",
                (
                    shop_id,
                    customer_id,
                    event_id,
                    chat_id,
                    reply.model_dump_json(),
                    keyboard.model_dump_json() if keyboard else None,
                ),
            )

    async def deliver(self, bot: Bot, shop_id: str) -> None:
        """Mark only confirmed sends. An ambiguous Telegram timeout may duplicate a reply."""
        async with self._delivery_lock:
            async with self.database.connect() as connection:
                async with connection.execute(
                    "SELECT id,chat_id,reply_json,keyboard_json FROM telegram_outbox "
                    "WHERE shop_id=? AND sent_message_id IS NULL ORDER BY id LIMIT 50",
                    (shop_id,),
                ) as cursor:
                    pending = await cursor.fetchall()
            blocked_chats: set[int] = set()
            for row in pending:
                if row[1] in blocked_chats:
                    continue
                reply = FlowReply.model_validate_json(row[2])
                keyboard = InlineKeyboardMarkup.model_validate_json(row[3]) if row[3] else None
                try:
                    sent = await bot.send_message(
                        row[1],
                        reply.text,
                        reply_markup=keyboard,
                        parse_mode=None,
                    )
                except Exception:
                    blocked_chats.add(row[1])
                    continue
                async with self.database.connect() as connection:
                    await connection.execute(
                        "UPDATE telegram_outbox SET sent_message_id=? WHERE id=?",
                        (sent.message_id, row[0]),
                    )
