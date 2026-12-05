"""Explicit read-only live check: python -m src.mcp_client.check_connection.

Loads the token from the environment/.env without printing it. No financial
tools are called. Unit tests do not invoke this module or access the network.
"""

import asyncio
import json

from pydantic import ValidationError
from pydantic_settings import SettingsError

from src.config import MCPSettings
from src.mcp_client.yookassa_mcp import TOOL_ALIASES, TOOLS, YooKassaMCPClient


async def check_connection(settings: MCPSettings) -> int:
    if not settings.yookassa_mcp_token.get_secret_value().strip():
        print("SKIP: задайте YOOKASSA_MCP_TOKEN в .env или окружении.")
        return 0
    found: set[str] = set()
    cursors: set[str] = set()
    cursor: str | None = None
    async with YooKassaMCPClient(settings) as client:
        for _ in range(20):
            result = await client.list_tools(cursor=cursor)
            if not result.ok:
                print(result.instruction)
                return 1
            data = result.data or {}
            tools = data.get("tools")
            if not isinstance(tools, list):
                print("MCP вернул некорректный список инструментов. Проверьте подключение.")
                return 1
            names = {
                tool["name"]
                for tool in tools
                if isinstance(tool, dict) and isinstance(tool.get("name"), str)
            }
            found.update(tool for tool in TOOLS if tool in names or TOOL_ALIASES.get(tool) in names)
            cursor = data.get("nextCursor")
            if cursor is None:
                break
            if not isinstance(cursor, str) or not cursor or cursor in cursors:
                print("MCP вернул некорректную пагинацию tools/list.")
                return 1
            cursors.add(cursor)
        else:
            print("Превышено число страниц tools/list. Проверьте сервер.")
            return 1
    missing = TOOLS - found
    print(
        json.dumps(
            {"ok": not missing, "available_tools": sorted(found), "missing_tools": sorted(missing)},
            ensure_ascii=False,
        )
    )
    return 1 if missing else 0


def main() -> int:
    try:
        settings = MCPSettings()
    except (ValidationError, SettingsError, ValueError, OSError, UnicodeError):
        print("Проверьте настройки MCP в .env; URL должен использовать HTTPS.")
        return 1
    try:
        return asyncio.run(check_connection(settings))
    except KeyboardInterrupt:
        print("Проверка подключения остановлена.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
