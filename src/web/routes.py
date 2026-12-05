"""Read-only, merchant-scoped trace dashboard. No customer context is exposed."""

import asyncio
import json
import re
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Mapping
from dataclasses import asdict
from hmac import compare_digest
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from src.db import Database
from src.mcp_client.yookassa_mcp import TraceEvent

type Frame = dict[str, str]


class EventFeed:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.epoch = uuid4().hex
        self._traces: dict[str, deque[tuple[int, TraceEvent]]] = defaultdict(
            lambda: deque(maxlen=200)
        )
        self._sequences: dict[str, int] = defaultdict(int)

    def trace_sink(self, shop_id: str) -> Callable[[TraceEvent], None]:
        # Scope is captured by the trusted client factory, never by event arguments.
        def publish(event: TraceEvent) -> None:
            self._sequences[shop_id] += 1
            self._traces[shop_id].append((self._sequences[shop_id], event))

        return publish

    def cursor(self, agent_id: int, trace_id: int) -> str:
        return f"{self.epoch}:{agent_id}:{trace_id}"

    def parse_cursor(self, value: str | None) -> tuple[int, int]:
        if not value:
            return 0, 0
        if not re.fullmatch(r"[a-f0-9]{32}:[0-9]{1,18}:[0-9]{1,18}", value):
            raise HTTPException(400, "Переподключитесь без устаревшего курсора событий.")
        epoch, agent, trace = value.split(":")
        return int(agent), int(trace) if epoch == self.epoch else 0

    async def batch(self, shop_id: str, cursor: str | None = None) -> tuple[list[Frame], str]:
        agent_id, trace_id = self.parse_cursor(cursor)
        frames: list[Frame] = []
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT id,case_id,kind,state,from_agent,to_agent FROM agent_events "
                "WHERE shop_id=? AND id>? ORDER BY id LIMIT 100",
                (shop_id, agent_id),
            ) as query:
                events = await query.fetchall()
        for row in events:
            agent_id = int(row[0])
            frames.append(
                {
                    "id": self.cursor(agent_id, trace_id),
                    "event": "agent",
                    "data": json.dumps(
                        dict(
                            zip(
                                ("id", "case_id", "kind", "state", "from_agent", "to_agent"),
                                row,
                                strict=True,
                            )
                        ),
                        ensure_ascii=False,
                    ),
                }
            )
        traces = list(self._traces[shop_id])
        if traces and trace_id < traces[0][0] - 1:
            trace_id = traces[0][0] - 1
            frames.append(
                {
                    "id": self.cursor(agent_id, trace_id),
                    "event": "gap",
                    "data": json.dumps({"message": "Часть старых MCP-событий удалена из буфера."}),
                }
            )
        for sequence, event in traces:
            if sequence > trace_id:
                trace_id = sequence
                frames.append(
                    {
                        "id": self.cursor(agent_id, trace_id),
                        "event": "mcp",
                        "data": json.dumps(asdict(event), ensure_ascii=False),
                    }
                )
        return frames, self.cursor(agent_id, trace_id)


async def event_stream(
    request: Request, feed: EventFeed, shop_id: str, cursor: str | None
) -> AsyncGenerator[Frame, None]:
    yield {"comment": "connected"}
    while not await request.is_disconnected():
        frames, cursor = await feed.batch(shop_id, cursor)
        for frame in frames:
            yield frame
        await asyncio.sleep(1)


def create_web_router(feed: EventFeed, dashboard_tokens: Mapping[str, str]) -> APIRouter:
    """Tokens map to shops on the server. No shop/customer scope comes from the URL."""
    router = APIRouter()
    tokens = tuple((token.encode(), shop) for token, shop in dashboard_tokens.items() if token)

    async def authorize(authorization: str | None = Header(default=None)) -> str:
        if authorization and authorization.startswith("Bearer "):
            candidate = authorization[7:].encode()
            for token, shop in tokens:
                if compare_digest(candidate, token):
                    return shop
        raise HTTPException(
            401,
            "Введите ключ доступа к дашборду магазина.",
            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
        )

    @router.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(
            Path(__file__)
            .with_name("templates")
            .joinpath("admin.html")
            .read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
        )

    @router.get("/api/events")
    async def history(
        response: Response,
        shop_id: str = Depends(authorize),
        last_event_id: str | None = Header(default=None),
    ) -> dict[str, object]:
        response.headers["Cache-Control"] = "no-store"
        frames, cursor = await feed.batch(shop_id, last_event_id)
        return {"events": frames, "cursor": cursor}

    @router.get("/events")
    async def events(
        request: Request,
        shop_id: str = Depends(authorize),
        last_event_id: str | None = Header(default=None),
    ) -> EventSourceResponse:
        feed.parse_cursor(last_event_id)
        return EventSourceResponse(
            event_stream(request, feed, shop_id, last_event_id),
            ping=15,
            send_timeout=10,
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return router
