"""YooKassa Streamable HTTP client. Trace events contain metadata only.

The caller supplies receipt data; financial builders and manager approval belong
to later layers. Creation calls are sent once, even after an ambiguous failure.
"""

import asyncio
import json
import logging
import re
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext
from time import monotonic
from typing import Any, Literal, Self
from uuid import uuid4

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import MCPSettings

TOOLS = frozenset(
    {
        "create_payment",
        "get_payment",
        "get_payments_list",
        "create_invoice",
        "get_invoice",
        "create_refund",
        "get_refund",
        "get_refunds_list",
        "get_receipts",
    }
)
CREATION_TOOLS = frozenset({"create_payment", "create_invoice", "create_refund"})
TOOL_ALIASES = {"get_payments_list": "get_payments", "get_refunds_list": "get_refunds"}
PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = {"2025-03-26", PROTOCOL_VERSION}
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
logger = logging.getLogger(__name__)
type JsonObject = dict[str, Any]


@dataclass(frozen=True)
class TraceEvent:
    request_id: str
    method: str
    tool: str | None
    outcome: Literal["ok", "error"]
    duration_ms: int
    attempts: int
    error_code: str | None = None


@dataclass(frozen=True)
class MCPResult:
    ok: bool
    data: JsonObject | None = None
    instruction: str | None = None
    error_code: str | None = None


class _Failure(Exception):
    def __init__(self, code: str, instruction: str, *, transient: bool = False) -> None:
        super().__init__(instruction)
        self.code = code
        self.instruction = instruction
        self.transient = transient


def _invalid(instruction: str) -> _Failure:
    return _Failure("invalid_arguments", instruction)


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise _invalid("Передайте конечную сумму в Decimal или строке с двумя знаками.")
        return format(value, "f")
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise _invalid("Передайте объект с текстовыми именами полей.")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise _invalid("Передайте JSON-значения; для денег используйте Decimal или строку, без float.")


def _amount(value: Any) -> Decimal:
    if (
        not isinstance(value, dict)
        or value.get("currency") != "RUB"
        or not isinstance(value.get("value"), str)
        or not re.fullmatch(r"[0-9]{1,16}\.[0-9]{2}", value["value"])
    ):
        raise _invalid("Передайте amount с currency=RUB и value вида 1500.00 (строка).")
    amount = Decimal(value["value"])
    if amount <= 0:
        raise _invalid("Укажите положительную сумму операции и каждой позиции чека.")
    return amount


def _validate_receipt(arguments: JsonObject) -> None:
    receipt = arguments.get("receipt")
    if not isinstance(receipt, dict):
        raise _invalid(
            "Добавьте обязательный receipt: customer, items, internet и tax_system_code."
        )
    customer = receipt.get("customer")
    if not isinstance(customer, dict) or not (
        isinstance(customer.get("email"), str)
        and re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", customer["email"])
        or isinstance(customer.get("phone"), str)
        and re.fullmatch(r"\+?[1-9][0-9]{6,14}", customer["phone"])
    ):
        raise _invalid("Укажите в receipt.customer корректный email или телефон для чека.")
    tax = receipt.get("tax_system_code")
    if receipt.get("internet") is not True or type(tax) is not int or not 1 <= tax <= 6:
        raise _invalid("Укажите receipt.internet=true и tax_system_code от 1 до 6.")
    items = receipt.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise _invalid("Добавьте от 1 до 100 позиций в receipt.items.")
    total = Decimal("0.00")
    for item in items:
        if not isinstance(item, dict):
            raise _invalid("Передайте каждую позицию чека объектом.")
        description, quantity, vat = (
            item.get("description"),
            item.get("quantity"),
            item.get("vat_code"),
        )
        if (
            not isinstance(description, str)
            or not 1 <= len(description.strip()) <= 128
            or type(quantity) is not int
            or quantity <= 0
            or quantity > 999999999999999999
            or type(vat) is not int
            or not 1 <= vat <= 12
            or item.get("measure") != "piece"
            or not isinstance(item.get("payment_subject"), str)
            or not item["payment_subject"].strip()
            or item.get("payment_mode")
            not in {
                "full_prepayment",
                "partial_prepayment",
                "advance",
                "full_payment",
                "partial_payment",
                "credit",
                "credit_payment",
            }
        ):
            raise _invalid(
                "Исправьте позицию: description, quantity>0 (целое), vat_code 1–12, "
                "measure=piece, payment_subject и payment_mode обязательны."
            )
        if "mark_code_info" in item:
            mark, timezone = item["mark_code_info"], receipt.get("timezone")
            if (
                not isinstance(mark, dict)
                or not mark.get("gs_1m")
                or item.get("mark_mode") != "0"
                or type(timezone) is not int
                or not 1 <= timezone <= 11
            ):
                raise _invalid("Для маркировки укажите gs_1m, mark_mode='0' и timezone от 1 до 11.")
        with localcontext(Context(prec=50)):
            total += _amount(item.get("amount")) * quantity
    if total != _amount(arguments.get("amount")):
        raise _invalid(
            "Пересоберите receipt: сумма цен × количество должна равняться amount операции."
        )


def _validate(tool: str, arguments: JsonObject) -> None:
    if tool not in TOOLS:
        raise _invalid("Выберите один из 9 инструментов ЮKassa из tools/list.")
    if {"save_payment_method", "payment_method_id"} & arguments.keys():
        raise _invalid(
            "Уберите параметры сохранения способа оплаты: автоплатежи не поддерживаются."
        )
    if tool in CREATION_TOOLS:
        _validate_receipt(arguments)
    if tool == "get_receipts":
        ids = [arguments.get("payment_id"), arguments.get("refund_id")]
        if sum(value is not None for value in ids) != 1 or any(
            value is not None and (not isinstance(value, str) or not value.strip()) for value in ids
        ):
            raise _invalid("Для get_receipts передайте ровно один ID: payment_id либо refund_id.")
        # Null is not a second filter on the wire.
        for key in ("payment_id", "refund_id"):
            if arguments.get(key) is None:
                arguments.pop(key, None)
    required_id = {
        "get_payment": "payment_id",
        "get_invoice": "invoice_id",
        "get_refund": "refund_id",
        "create_refund": "payment_id",
    }.get(tool)
    if tool in {"get_payment", "get_invoice", "get_refund"} and "id" in arguments:
        if required_id in arguments:
            raise _invalid("Передайте один идентификатор операции, без дублирующих полей.")
        assert required_id is not None
        arguments[required_id] = arguments.pop("id")
    if required_id and (
        not isinstance(arguments.get(required_id), str) or not arguments[required_id].strip()
    ):
        raise _invalid(f"Укажите непустой {required_id} из проверенной локальной связки заказа.")


class YooKassaMCPClient:
    def __init__(
        self,
        settings: MCPSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        trace_sink: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self._settings = settings
        self._http = httpx.AsyncClient(
            timeout=settings.mcp_timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )
        self._lock = asyncio.Lock()
        self._session: str | None = None
        self._version: str | None = None
        self._initialized = False
        self._tools: dict[str, JsonObject] | None = None
        self._closed = False
        self._trace_sink = trace_sink
        self.trace_log: deque[TraceEvent] = deque(maxlen=200)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _emit(self, event: TraceEvent) -> None:
        self.trace_log.append(event)
        logger.info("MCP trace %s", asdict(event))
        if self._trace_sink:
            try:
                self._trace_sink(event)
            except Exception:
                # Trace/UI failures must never cause a second financial operation.
                logger.warning("MCP trace sink failed; operation result is preserved")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": "Bearer " + self._settings.yookassa_mcp_token.get_secret_value(),
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self._session:
            headers["Mcp-Session-Id"] = self._session
        if self._version:
            headers["MCP-Protocol-Version"] = self._version
        return headers

    @staticmethod
    def _message(value: Any, request_id: str) -> JsonObject | None:
        if not isinstance(value, dict) or value.get("jsonrpc") != "2.0":
            raise _Failure(
                "protocol", "Ответ MCP некорректен. Проверьте tools/list или передайте менеджеру."
            )
        if "method" in value:
            return None  # No sampling/elicitation capabilities are advertised.
        if value.get("id") != request_id:
            raise _Failure(
                "protocol", "ID ответа MCP не совпал. Проверьте операцию перед повтором."
            )
        if "error" in value:
            error = value["error"]
            code = error.get("code") if isinstance(error, dict) else None
            instruction = (
                "Уточните параметры по tools/list и заново соберите запрос с чеком."
                if code == -32602
                else "Проверьте tools/list и состояние операции; "
                "при повторном сбое передайте менеджеру."
            )
            raise _Failure("rpc_error", instruction)
        if not isinstance(value.get("result"), dict):
            raise _Failure(
                "protocol", "MCP не вернул результат. Проверьте операцию перед повтором."
            )
        result: JsonObject = value["result"]
        if result.get("isError") is True:
            raise _Failure(
                "tool_error",
                "Инструмент не выполнил запрос. Проверьте параметры, чек и состояние операции; "
                "передайте менеджеру.",
            )
        return result

    async def _post(self, payload: JsonObject) -> JsonObject:
        async with asyncio.timeout(self._settings.mcp_timeout_seconds):
            async with self._http.stream(
                "POST",
                self._settings.yookassa_mcp_url,
                headers=self._headers(),
                json=payload,
            ) as response:
                status = response.status_code
                if status in {401, 403}:
                    raise _Failure(
                        "authorization",
                        "Проверьте MCP-токен магазина в защищённых настройках; "
                        "не отправляйте его в чат.",
                    )
                if status == 404 and self._session:
                    self._session, self._version, self._initialized = None, None, False
                    self._tools = None
                    raise _Failure(
                        "session_expired",
                        "Сессия MCP истекла. Переподключитесь; "
                        "сначала проверьте состояние финансовой операции.",
                    )
                if status == 429 or status in {500, 502, 503, 504}:
                    raise _Failure(
                        "unavailable",
                        "ЮKassa временно недоступна. Проверьте состояние операции, "
                        "затем повторите чтение или передайте менеджеру.",
                        transient=True,
                    )
                if not 200 <= status < 300:
                    raise _Failure(
                        "http_error",
                        "Проверьте URL MCP, доступ магазина и параметры через tools/list; "
                        "передайте менеджеру при повторном сбое.",
                    )
                if ("method" in payload and "id" not in payload) or (
                    "method" not in payload and ("result" in payload or "error" in payload)
                ):
                    if status != 202:
                        raise _Failure(
                            "protocol",
                            "MCP не подтвердил инициализацию. Проверьте подключение "
                            "через tools/list.",
                        )
                    return {}
                if payload.get("method") == "initialize":
                    session = response.headers.get("Mcp-Session-Id")
                    if session and (
                        len(session) > 1024 or any(not 0x21 <= ord(c) <= 0x7E for c in session)
                    ):
                        raise _Failure(
                            "protocol", "MCP вернул некорректную сессию. Переподключитесь."
                        )
                    self._session = session
                request_id = str(payload["id"])
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
                if content_type == "text/event-stream":
                    data: list[str] = []
                    size = 0
                    async for line in response.aiter_lines():
                        size += len(line.encode("utf-8"))
                        if size > MAX_RESPONSE_BYTES:
                            break
                        if not line and data:
                            message = json.loads("\n".join(data))
                            data = []
                            if (
                                isinstance(message, dict)
                                and "method" in message
                                and "id" in message
                            ):
                                reply: JsonObject = {"jsonrpc": "2.0", "id": message["id"]}
                                if message["method"] == "ping":
                                    reply["result"] = {}
                                else:
                                    reply["error"] = {
                                        "code": -32601,
                                        "message": "Unsupported method",
                                    }
                                await self._post(reply)
                                continue
                            result = self._message(message, request_id)
                            if result is not None:
                                return result
                        elif line.startswith("data:"):
                            data.append(line[5:].removeprefix(" "))
                    raise _Failure(
                        "protocol",
                        "Поток MCP завершился без результата. "
                        "Сначала проверьте операцию, не создавайте дубликат.",
                    )
                if content_type != "application/json":
                    raise _Failure(
                        "protocol", "Ожидался JSON/SSE от MCP. Проверьте URL и tools/list."
                    )
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise _Failure(
                            "protocol", "Ответ MCP слишком велик. Уменьшите limit запроса."
                        )
                result = self._message(json.loads(body), request_id)
                if result is None:
                    raise _Failure(
                        "protocol",
                        "MCP вернул уведомление вместо результата. Проверьте tools/list.",
                    )
                return result

    async def _rpc(self, method: str, params: JsonObject, *, tool: str | None = None) -> JsonObject:
        request_id, started, attempts = uuid4().hex, monotonic(), 0
        payload: JsonObject = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }
        if method == "notifications/initialized":
            payload.pop("id")
        failure: _Failure | None = None
        try:
            retrying = AsyncRetrying(
                stop=stop_after_attempt(
                    1 if tool in CREATION_TOOLS else self._settings.mcp_read_attempts
                ),
                wait=wait_exponential(multiplier=0.1, max=1),
                retry=retry_if_exception(lambda exc: isinstance(exc, _Failure) and exc.transient),
                reraise=True,
            )
            async for attempt in retrying:
                with attempt:
                    attempts += 1
                    try:
                        if method == "initialize":
                            self._session, self._version = None, None
                        return await self._post(payload)
                    except (httpx.HTTPError, TimeoutError):
                        raise _Failure(
                            "transport",
                            "Нет подтверждённого ответа ЮKassa. Сначала проверьте статус операции; "
                            "не создавайте платёж/возврат повторно.",
                            transient=True,
                        ) from None
                    except (ValueError, KeyError, TypeError):
                        raise _Failure(
                            "protocol",
                            "MCP вернул непонятный ответ. Проверьте tools/list "
                            "и состояние операции; передайте менеджеру.",
                        ) from None
        except _Failure as exc:
            failure = exc
            raise
        except asyncio.CancelledError:
            failure = _Failure("cancelled", "Проверьте состояние операции после отмены ожидания.")
            raise
        finally:
            self._emit(
                TraceEvent(
                    request_id,
                    method,
                    tool,
                    "error" if failure else "ok",
                    int((monotonic() - started) * 1000),
                    attempts,
                    failure.code if failure else None,
                )
            )
        raise _Failure("transport", "Проверьте подключение MCP и повторите чтение.")

    async def _initialize(self) -> None:
        if self._initialized:
            return
        self._session, self._version = None, None
        result = await self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "returns-manager-mcp", "version": "0.1.0"},
            },
        )
        version = result.get("protocolVersion")
        if not isinstance(version, str) or version not in SUPPORTED_VERSIONS:
            raise _Failure(
                "protocol", "Версия MCP несовместима. Обновите клиент или передайте менеджеру."
            )
        self._version = version
        await self._rpc("notifications/initialized", {})
        self._initialized = True

    async def _wire_call(self, tool: str, arguments: JsonObject) -> JsonObject:
        if self._tools is None:
            tools: dict[str, JsonObject] = {}
            cursors: set[str] = set()
            params: JsonObject = {}
            for _ in range(20):
                page = await self._rpc("tools/list", params)
                entries = page.get("tools")
                if not isinstance(entries, list):
                    raise _Failure(
                        "protocol", "Переподключитесь: tools/list имеет неверный формат."
                    )
                for entry in entries:
                    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                        raise _Failure(
                            "protocol", "Переподключитесь: неверная схема инструмента MCP."
                        )
                    tools[entry["name"]] = entry
                cursor = page.get("nextCursor")
                if cursor is None:
                    break
                if not isinstance(cursor, str) or not cursor or cursor in cursors:
                    raise _Failure("protocol", "Проверьте сервер: неверная пагинация tools/list.")
                cursors.add(cursor)
                params = {"cursor": cursor}
            else:
                raise _Failure("protocol", "Проверьте сервер: слишком много страниц tools/list.")
            self._tools = tools
        name = tool if tool in self._tools else TOOL_ALIASES.get(tool, tool)
        if name not in self._tools:
            raise _Failure(
                "tool_unavailable", "Инструмент отсутствует в tools/list. Передайте менеджеру."
            )
        schema = self._tools[name].get("inputSchema", {})
        if not isinstance(schema, dict):
            raise _Failure("protocol", "Проверьте tools/list: некорректная схема инструмента.")
        args = dict(arguments)
        id_field = {
            "get_payment": "payment_id",
            "get_invoice": "invoice_id",
            "get_refund": "refund_id",
        }.get(tool)
        properties = schema.get("properties", {})
        if id_field and isinstance(properties, dict) and "id" in properties:
            args["id"] = args.pop(id_field)
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise _Failure("protocol", "Проверьте tools/list: некорректные обязательные поля.")
        if any(key not in args or args[key] is None for key in required):
            raise _invalid(
                "Добавьте обязательные поля по tools/list; для счёта нужны cart и expires_at."
            )
        return {"name": name, "arguments": args}

    async def _execute(self, tool: str | None, arguments: Mapping[str, Any]) -> MCPResult:
        try:
            args: JsonObject = _json_value(arguments)
            if tool is not None:
                _validate(tool, args)
            if self._closed:
                raise _Failure("closed", "Создайте новое подключение MCP: клиент уже закрыт.")
            token = self._settings.yookassa_mcp_token.get_secret_value()
            if not token.strip() or any(c.isspace() for c in token):
                raise _Failure(
                    "configuration", "Задайте YOOKASSA_MCP_TOKEN в защищённых настройках магазина."
                )
            async with self._lock:
                await self._initialize()
                for session_attempt in range(2):
                    try:
                        if tool:
                            data = await self._rpc(
                                "tools/call", await self._wire_call(tool, args), tool=tool
                            )
                        else:
                            data = await self._rpc("tools/list", args)
                        return MCPResult(True, data=data)
                    except _Failure as exc:
                        if (
                            exc.code != "session_expired"
                            or tool in CREATION_TOOLS
                            or session_attempt
                        ):
                            raise
                        await self._initialize()
        except _Failure as exc:
            if exc.code in {"invalid_arguments", "configuration", "closed"}:
                self._emit(
                    TraceEvent(
                        uuid4().hex,
                        "tools/call" if tool else "tools/list",
                        tool if tool in TOOLS else None,
                        "error",
                        0,
                        0,
                        exc.code,
                    )
                )
            return MCPResult(False, instruction=exc.instruction, error_code=exc.code)
        return MCPResult(False, instruction="Проверьте подключение MCP.", error_code="transport")

    async def list_tools(self, *, cursor: str | None = None) -> MCPResult:
        """Return one tools/list page; follow nextCursor when present."""
        return await self._execute(None, {"cursor": cursor} if cursor else {})

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> MCPResult:
        return await self._execute(name, arguments)

    async def create_payment(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("create_payment", arguments)

    async def get_payment(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_payment", arguments)

    async def get_payments_list(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_payments_list", arguments)

    async def create_invoice(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("create_invoice", arguments)

    async def get_invoice(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_invoice", arguments)

    async def create_refund(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("create_refund", arguments)

    async def get_refund(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_refund", arguments)

    async def get_refunds_list(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_refunds_list", arguments)

    async def get_receipts(self, **arguments: Any) -> MCPResult:
        return await self.call_tool("get_receipts", arguments)

    async def aclose(self) -> None:
        if self._closed:
            return
        try:
            if self._session:
                try:
                    await self._http.delete(
                        self._settings.yookassa_mcp_url, headers=self._headers()
                    )
                except httpx.HTTPError:
                    pass
        finally:
            self._closed = True
            await self._http.aclose()
