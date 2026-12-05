"""MCP protocol and privacy tests using httpx.MockTransport exclusively."""

import asyncio
import copy
import json
import logging
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from src.config import MCPSettings
from src.mcp_client import check_connection
from src.mcp_client.yookassa_mcp import (
    CREATION_TOOLS,
    PROTOCOL_VERSION,
    TOOL_ALIASES,
    TOOLS,
    JsonObject,
    YooKassaMCPClient,
)


def run[T](task: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(task)


def settings(**overrides: Any) -> MCPSettings:
    values: dict[str, Any] = {"_env_file": None, "yookassa_mcp_token": SecretStr("unit-token")}
    return MCPSettings(**(values | overrides))


def creation() -> JsonObject:
    return {
        "amount": {"value": "1500.00", "currency": "RUB"},
        "receipt": {
            "customer": {"email": "buyer@example.com"},
            "internet": True,
            "tax_system_code": 1,
            "items": [
                {
                    "description": "Exchange advance",
                    "amount": {"value": "1500.00", "currency": "RUB"},
                    "quantity": 1,
                    "vat_code": 1,
                    "measure": "piece",
                    "payment_subject": "commodity",
                    "payment_mode": "advance",
                }
            ],
        },
    }


def arguments(tool: str) -> JsonObject:
    if tool in CREATION_TOOLS:
        args = creation()
        if tool == "create_refund":
            args["payment_id"] = "payment-1"
        if tool == "create_invoice":
            args.update(
                cart=[
                    {
                        "description": "Exchange",
                        "quantity": 1,
                        "price": {"value": "1500.00", "currency": "RUB"},
                    }
                ],
                expires_at="2026-12-06T10:00:00Z",
            )
        return args
    field = {
        "get_payment": "payment_id",
        "get_invoice": "invoice_id",
        "get_refund": "refund_id",
        "get_receipts": "payment_id",
    }.get(tool)
    return {field: "operation-1"} if field else {"limit": 10}


class Server:
    def __init__(self, *, live_names: bool = True, session: bool = True) -> None:
        self.calls: list[JsonObject] = []
        self.headers: list[httpx.Headers] = []
        self.live_names = live_names
        self.session = session
        self.override: Callable[[httpx.Request, JsonObject], httpx.Response | None] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(405)
        payload: JsonObject = json.loads(request.content)
        self.calls.append(payload)
        self.headers.append(request.headers)
        if self.override:
            result = self.override(request, payload)
            if result is not None:
                return result
        method = payload.get("method")
        if method == "notifications/initialized":
            return httpx.Response(202)
        headers = {}
        if method == "initialize":
            data: JsonObject = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}}
            if self.session:
                headers["Mcp-Session-Id"] = "mock-session"
        elif method == "tools/list":
            entries = []
            for name in sorted(TOOLS):
                required = []
                props = {}
                if name in {"get_payment", "get_invoice", "get_refund"}:
                    key = "id" if self.live_names else next(iter(arguments(name)))
                    props[key] = {"type": "string"}
                    required = [key]
                elif name == "create_invoice":
                    required = ["amount", "cart", "expires_at"]
                entries.append(
                    {
                        "name": TOOL_ALIASES.get(name, name) if self.live_names else name,
                        "inputSchema": {
                            "type": "object",
                            "properties": props,
                            "required": required,
                        },
                    }
                )
            data = {"tools": entries}
        else:
            data = {
                "content": [{"type": "text", "text": '{"status":"succeeded"}'}],
                "structuredContent": {"status": "succeeded"},
                "isError": False,
            }
        return httpx.Response(
            200, headers=headers, json={"jsonrpc": "2.0", "id": payload["id"], "result": data}
        )


@pytest.mark.parametrize("tool", sorted(TOOLS))
@pytest.mark.parametrize("live_names", [True, False])
def test_all_nine_wrappers_and_wire_schema(tool: str, live_names: bool) -> None:
    server = Server(live_names=live_names)

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await getattr(client, tool)(**arguments(tool))
            assert result.ok
            assert [call["method"] for call in server.calls[:3]] == [
                "initialize",
                "notifications/initialized",
                "tools/list",
            ]
            call = server.calls[-1]
            assert call["params"]["name"] == (TOOL_ALIASES.get(tool, tool) if live_names else tool)
            if tool in {"get_payment", "get_invoice", "get_refund"}:
                assert ("id" in call["params"]["arguments"]) == live_names
            for headers in server.headers:
                assert headers["Authorization"] == "Bearer unit-token"
                assert "application/json" in headers["Accept"]
                assert "text/event-stream" in headers["Accept"]
            assert "Mcp-Session-Id" not in server.headers[0]
            assert server.headers[-1]["Mcp-Session-Id"] == "mock-session"
            assert server.headers[-1]["MCP-Protocol-Version"] == PROTOCOL_VERSION
            if tool in CREATION_TOOLS:
                assert call["params"]["arguments"]["receipt"] == arguments(tool)["receipt"]

    run(scenario())


@pytest.mark.parametrize("tool", sorted(CREATION_TOOLS))
def test_missing_receipt_never_reaches_network(tool: str) -> None:
    server = Server()
    args = arguments(tool)
    args.pop("receipt")

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await client.call_tool(tool, args)
            assert not result.ok and "receipt" in (result.instruction or "")
            assert server.calls == []

    run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        "contact",
        "vat",
        "measure",
        "mode",
        "subject",
        "internet",
        "tax",
        "quantity",
        "sum",
        "float",
        "nan",
        "items",
    ],
)
def test_receipt_contract_rejects_bad_data(change: str) -> None:
    args = creation()
    receipt, item = args["receipt"], args["receipt"]["items"][0]
    if change == "contact":
        receipt["customer"] = {}
    elif change == "vat":
        item["vat_code"] = 13
    elif change == "measure":
        item["measure"] = "kg"
    elif change == "mode":
        item["payment_mode"] = "wrong"
    elif change == "subject":
        item.pop("payment_subject")
    elif change == "internet":
        receipt["internet"] = 1
    elif change == "tax":
        receipt["tax_system_code"] = True
    elif change == "quantity":
        item["quantity"] = 0
    elif change == "sum":
        args["amount"]["value"] = "1000.00"
    elif change == "float":
        args["amount"]["value"] = 1500.0
    elif change == "nan":
        item["amount"]["value"] = Decimal("NaN")
    else:
        receipt["items"] = []

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(Server())) as client:
            result = await client.create_payment(**args)
            assert not result.ok and result.error_code == "invalid_arguments"

    run(scenario())


@pytest.mark.parametrize(
    "ids,ok",
    [
        ({}, False),
        ({"payment_id": "p", "refund_id": "r"}, False),
        ({"payment_id": " "}, False),
        ({"payment_id": "p"}, True),
        ({"refund_id": "r", "payment_id": None}, True),
    ],
)
def test_receipt_filter(ids: JsonObject, ok: bool) -> None:
    server = Server()

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await client.get_receipts(**ids)
            assert result.ok == ok
            if ok:
                assert len(server.calls[-1]["params"]["arguments"]) == 1

    run(scenario())


@pytest.mark.parametrize("field", ["save_payment_method", "payment_method_id"])
def test_autopay_parameters_are_blocked(field: str) -> None:
    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(Server())) as client:
            result = await client.create_payment(**creation(), **{field: "forbidden"})
            assert not result.ok

    run(scenario())


@pytest.mark.parametrize("failure", ["timeout", "503", "429"])
@pytest.mark.parametrize("tool", ["get_payment", *sorted(CREATION_TOOLS)])
def test_retries_only_reads_and_traces_attempts(failure: str, tool: str) -> None:
    server, attempts = Server(), 0

    def override(request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        nonlocal attempts
        if payload["method"] != "tools/call":
            return None
        attempts += 1
        if attempts > 1:
            return None
        if failure == "timeout":
            raise httpx.ReadTimeout("sensitive upstream message", request=request)
        return httpx.Response(int(failure), text="sensitive upstream message")

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await client.call_tool(tool, arguments(tool))
            assert result.ok == (tool == "get_payment")
            assert attempts == (2 if tool == "get_payment" else 1)
            assert client.trace_log[-1].attempts == attempts

    run(scenario())


@pytest.mark.parametrize(
    "failure", ["401", "403", "400", "redirect", "rpc", "tool", "bad_json", "wrong_id"]
)
def test_errors_and_logs_never_echo_upstream_pii(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    server = Server()
    secret = "unit-token buyer@example.com +79001234567 Иван Иванов"

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        if payload["method"] != "tools/call":
            return None
        if failure.isdigit():
            return httpx.Response(int(failure), text=secret)
        if failure == "redirect":
            return httpx.Response(307, headers={"Location": "https://elsewhere.test/"})
        if failure == "bad_json":
            return httpx.Response(200, headers={"Content-Type": "application/json"}, text=secret)
        body: JsonObject = {"jsonrpc": "2.0", "id": payload["id"]}
        if failure == "rpc":
            body["error"] = {"code": -32602, "message": secret}
        else:
            body["result"] = {"isError": True, "content": [{"type": "text", "text": secret}]}
        if failure == "wrong_id":
            body["id"] = secret
        return httpx.Response(200, json=body)

    server.override = override
    caplog.set_level(logging.INFO)

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await client.create_payment(**creation())
            assert not result.ok and result.instruction
            output = repr(result) + caplog.text + repr([asdict(e) for e in client.trace_log])
            for value in ["unit-token", "buyer@example.com", "+79001234567", "Иван"]:
                assert value not in output
            assert len([c for c in server.calls if c["method"] == "tools/call"]) == 1

    run(scenario())


class EventStream(httpx.AsyncByteStream):
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b': heartbeat\r\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\r\n\r\n'
        response = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self.request_id,
                "result": {"structuredContent": {"status": "succeeded"}},
            }
        )
        yield ("event: message\ndata: " + response + "\n\n").encode()
        raise AssertionError("Client must return without waiting for SSE EOF")


def test_sse_response_returns_before_stream_closes() -> None:
    server = Server()

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        if payload["method"] == "tools/call":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=EventStream(payload["id"]),
            )
        return None

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            result = await client.get_payment(payment_id="p")
            assert result.ok and result.data == {"structuredContent": {"status": "succeeded"}}

    run(scenario())


@pytest.mark.parametrize("creation_call", [False, True])
def test_expired_session_reconnects_without_replaying_creations(creation_call: bool) -> None:
    server, expired = Server(), False

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        nonlocal expired
        if payload["method"] == "tools/call" and not expired:
            expired = True
            return httpx.Response(404)
        return None

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            tool = "create_payment" if creation_call else "get_payment"
            result = await client.call_tool(tool, arguments(tool))
            assert result.ok != creation_call
            assert len([c for c in server.calls if c["method"] == "tools/call"]) == (
                1 if creation_call else 2
            )

    run(scenario())


def test_sink_failure_does_not_change_financial_result(caplog: pytest.LogCaptureFixture) -> None:
    def broken_sink(_event: object) -> None:
        raise RuntimeError("buyer@example.com")

    async def scenario() -> None:
        async with YooKassaMCPClient(
            settings(), transport=httpx.MockTransport(Server()), trace_sink=broken_sink
        ) as client:
            assert (await client.create_payment(**creation())).ok
            assert "buyer@example.com" not in caplog.text

    run(scenario())


def test_settings_load_dotenv_without_revealing_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("YOOKASSA_MCP_TOKEN", raising=False)
    path = tmp_path / ".env"
    path.write_text(
        "YOOKASSA_MCP_TOKEN=private-example-token\nUNRELATED_SETTING=x\n", encoding="utf-8"
    )
    values: dict[str, Any] = {"_env_file": path}
    config = MCPSettings(**values)
    assert config.yookassa_mcp_token.get_secret_value() == "private-example-token"
    assert "private-example-token" not in repr(config)
    with pytest.raises(ValidationError):
        settings(yookassa_mcp_url="http://unsafe.test")


def test_live_checker_is_explicit_and_handles_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    client = YooKassaMCPClient(settings(), transport=httpx.MockTransport(Server()))
    monkeypatch.setattr(check_connection, "YooKassaMCPClient", lambda _: client)
    assert run(check_connection.check_connection(settings())) == 0


def test_decimal_receipt_and_phone_contact_are_preserved() -> None:
    args = creation()
    args["receipt"]["customer"] = {"phone": "79001234567"}
    args["amount"]["value"] = Decimal("1500.00")
    original = copy.deepcopy(args)
    server = Server(session=False)

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            assert (await client.create_payment(**args)).ok
            assert server.calls[-1]["params"]["arguments"]["amount"]["value"] == "1500.00"
            assert args == original

    run(scenario())


def test_missing_token_returns_instruction_without_network() -> None:
    server = Server()

    async def scenario() -> None:
        async with YooKassaMCPClient(
            settings(yookassa_mcp_token=SecretStr("")), transport=httpx.MockTransport(server)
        ) as client:
            result = await client.list_tools()
            assert not result.ok and result.error_code == "configuration"
            assert server.calls == []

    run(scenario())


def test_server_ping_during_sse_gets_a_reply() -> None:
    class PingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"jsonrpc":"2.0","method":"ping","id":"server-ping"}\n\n'
            yield (
                "data: "
                + json.dumps({"jsonrpc": "2.0", "id": request_ids[-1], "result": {"content": []}})
                + "\n\n"
            ).encode()

    server, request_ids = Server(), []

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        if "result" in payload:
            assert payload["id"] == "server-ping"
            return httpx.Response(202)
        if payload["method"] == "tools/call":
            request_ids.append(payload["id"])
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=PingStream()
            )
        return None

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            assert (await client.get_payment(payment_id="p")).ok
            assert any(c.get("id") == "server-ping" and "result" in c for c in server.calls)

    run(scenario())


def test_sse_heartbeats_cannot_extend_total_timeout() -> None:
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            while True:
                yield b": heartbeat\n\n"
                await asyncio.sleep(0.005)

    server = Server()

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        if payload["method"] == "tools/call":
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=SlowStream()
            )
        return None

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(
            settings(mcp_timeout_seconds=0.03, mcp_read_attempts=1),
            transport=httpx.MockTransport(server),
        ) as client:
            result = await client.get_payment(payment_id="p")
            assert not result.ok and result.error_code == "transport"

    run(scenario())


def test_discovery_follows_tools_list_pagination() -> None:
    server = Server()

    def override(_request: httpx.Request, payload: JsonObject) -> httpx.Response | None:
        if payload["method"] != "tools/list":
            return None
        data: JsonObject = {"tools": []}
        if payload["params"].get("cursor") == "page2":
            data["tools"] = [{"name": "get_payments", "inputSchema": {}}]
        else:
            data["nextCursor"] = "page2"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": data})

    server.override = override

    async def scenario() -> None:
        async with YooKassaMCPClient(settings(), transport=httpx.MockTransport(server)) as client:
            assert (await client.get_payments_list(limit=10)).ok
            assert server.calls[-1]["params"]["name"] == "get_payments"

    run(scenario())
