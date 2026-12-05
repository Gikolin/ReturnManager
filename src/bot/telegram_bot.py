"""aiogram private-chat adapter. Telegram identity defines the customer scope."""

import asyncio
import base64
import io
import logging
import re
from collections.abc import Buffer

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandObject, CommandStart
from aiogram.types import CallbackQuery, Message, User

from src.agent.llm import MAX_PHOTO_BYTES, prepare_photo
from src.agent.orchestrator import ChatMessage
from src.agent.router import SingleChatRouter
from src.bot.manager import ManagerApproval
from src.bot.storage import TelegramStore
from src.compliance.pii import redact_text
from src.compliance.vat_54fz import ReceiptCustomer
from src.mcp_server.server import PhotoInput

logger = logging.getLogger(__name__)


class BoundedImage(io.BytesIO):
    def write(self, data: Buffer, /) -> int:
        chunk = bytes(data)
        if self.tell() + len(chunk) > MAX_PHOTO_BYTES:
            raise ValueError("Фото слишком большое.")
        return super().write(chunk)


def private_user(message: Message) -> User | None:
    user = message.from_user
    if not user or user.is_bot or message.chat.type != "private" or message.chat.id != user.id:
        return None
    return user


class TelegramAdapter:
    def __init__(
        self, bot: Bot, router: SingleChatRouter, store: TelegramStore, *, shop_id: str,
        manager: ManagerApproval | None = None,
    ) -> None:
        self.bot, self.router, self.store, self.shop_id = bot, router, store, shop_id
        self.manager = manager
        self.dispatcher = Dispatcher()
        self.dispatcher.message.register(self.start, CommandStart())
        self.dispatcher.message.register(self.message)
        self.dispatcher.callback_query.register(self.callback)

    async def initialize(self) -> None:
        await self.store.initialize()
        async with self.store.database.connect() as connection:
            async with connection.execute(
                "SELECT 1 FROM shops WHERE id=?", (self.shop_id,)
            ) as cursor:
                if not await cursor.fetchone():
                    raise ValueError("Сначала создайте настроенный магазин в БД.")
        await self.router.initialize()
        if self.manager:
            await self.manager.initialize()

    async def start(self, message: Message, command: CommandObject) -> None:
        if private_user(message) is None:
            return
        if command.args and command.args != "shop_" + self.shop_id:
            text = "Эта ссылка относится к другому магазину. Откройте ссылку вашего магазина."
        else:
            text = (
                "Здравствуйте! Помогу с вопросами по заказу, возвратом и обменом в этом чате. "
                "Напишите, что произошло, и при необходимости приложите фото вещи и бирки."
            )
        try:
            await self.bot.send_message(message.chat.id, text, parse_mode=None)
        except Exception:
            logger.warning("Telegram greeting delivery failed")

    async def _photo(self, message: Message, names: tuple[str, ...]) -> PhotoInput | None:
        if not message.photo:
            return None
        photo = message.photo[-1]
        if photo.file_size and photo.file_size > MAX_PHOTO_BYTES:
            raise ValueError("Фото слишком большое.")
        file = await self.bot.get_file(photo.file_id)
        if not file.file_path or (file.file_size and file.file_size > MAX_PHOTO_BYTES):
            raise ValueError("Фото недоступно.")
        buffer = BoundedImage()
        await self.bot.download_file(file.file_path, destination=buffer, timeout=20)
        # Validate before persistence; strip EXIF and shrink the private stored image.
        encoded = await asyncio.to_thread(prepare_photo, buffer.getvalue())
        return PhotoInput(
            base64.b64decode(encoded.split(",", 1)[1]),
            redact_text(message.caption or "", known_names=names),
        )

    async def _reply(self, message: ChatMessage, chat_id: int) -> None:
        reply = await self.router.handle_message(message)
        # replayed=True is a processing receipt, not a delivery receipt.
        await self.store.enqueue(
            self.shop_id, message.customer_id, message.message_id, chat_id, reply
        )
        await self.store.deliver(self.bot, self.shop_id)

    async def message(self, message: Message) -> None:
        user = private_user(message)
        if user is None:
            return
        names = (user.full_name,)
        try:
            contact = None
            if message.contact:
                if message.contact.user_id != user.id:
                    raise ValueError("Используйте собственный контакт.")
                digits = re.sub(r"\D", "", message.contact.phone_number)
                contact = ReceiptCustomer(phone=digits)
            if not (message.text or message.photo or contact):
                await self.bot.send_message(
                    message.chat.id, "Пришлите текст, фото вещи или свой контакт для чека."
                )
                return
            await self._reply(
                ChatMessage(
                    self.shop_id,
                    f"tg:{user.id}",
                    f"tg:msg:{message.message_id}",
                    message.text or message.caption or "",
                    photo=await self._photo(message, names),
                    receipt_customer=contact,
                    known_names=names,
                ),
                message.chat.id,
            )
        except Exception:
            logger.warning("Telegram customer event failed; no automatic financial retry")
            try:
                await self.bot.send_message(
                    message.chat.id,
                    "Не удалось обработать сообщение. Попробуйте фото до 8 МБ или обратитесь "
                    "к менеджеру, если вопрос связан с оплатой.",
                    parse_mode=None,
                )
            except Exception:
                logger.warning("Telegram error notice delivery failed")

    async def callback(self, query: CallbackQuery) -> None:
        # Acknowledge even invalid/obsolete buttons; never dispatch action names from data.
        try:
            await self.bot.answer_callback_query(query.id)
        except Exception:
            logger.warning("Telegram callback acknowledgement failed")
        user, message = query.from_user, query.message
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or message.chat.id != user.id
            or user.is_bot
            or not query.data
        ):
            return
        if self.manager and re.fullmatch(r"m:[A-Za-z0-9_-]{24}", query.data):
            try:
                result = await self.manager.callback(query.data[2:], user.id)
                await self.bot.send_message(user.id, result, parse_mode=None)
            except Exception:
                logger.warning("Manager callback failed; no automatic financial retry")
            return
        if not re.fullmatch(r"c:[A-Za-z0-9_-]{24}", query.data):
            return
        try:
            choice = await self.store.button(
                query.data[2:], self.shop_id, f"tg:{user.id}", message.chat.id
            )
            if choice is None:
                return
            await self._reply(
                ChatMessage(
                    self.shop_id,
                    f"tg:{user.id}",
                    "tg:button:" + query.data[2:],
                    action=choice.action,
                    quote_id=choice.value,
                    known_names=(user.full_name,),
                ),
                message.chat.id,
            )
        except Exception:
            logger.warning("Telegram customer button failed; no automatic financial retry")

    async def retry_deliveries(self) -> None:
        while True:
            try:
                if self.manager:
                    await self.manager.tick()
                await self.store.deliver(self.bot, self.shop_id)
            except Exception:
                logger.warning("Telegram outbox temporarily unavailable")
            await asyncio.sleep(3)

    async def poll(self) -> None:
        # Keep existing webhook settings intact: a conflict must be resolved by the owner.
        runner = asyncio.create_task(
            self.dispatcher.start_polling(
                self.bot,
                allowed_updates=["message", "callback_query"],
                handle_as_tasks=False,
                handle_signals=False,
                close_bot_session=False,
            )
        )
        try:
            await asyncio.shield(runner)
        except asyncio.CancelledError:
            # stop_polling joins aiogram's internal listener tasks. Cancelling its
            # outer runner directly can leave those listeners using closed clients.
            try:
                await self.dispatcher.stop_polling()
            except RuntimeError:
                runner.cancel()  # Dispatcher has not acquired its running lock yet.
            await asyncio.gather(runner, return_exceptions=True)
            raise
