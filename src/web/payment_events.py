"""Webhook wakeups and durable, read-only payment reconciliation.

The saved return flow is the durable polling queue, even if a webhook arrives
before payment creation has finished. Checkpoint IDs survive a restart between
router confirmation and notification delivery. No creation/refund API is used.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import time_ns
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request

from src.agent.orchestrator import Payments, unpack
from src.agent.router import SingleChatRouter
from src.agent.state import FlowReply, State
from src.compliance.webhooks import MAX_NOTIFICATION_BYTES, payment_hint, source_allowed
from src.db import Database

logger = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS payment_checks (
    shop_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    payment_id TEXT NOT NULL,
    event_id TEXT,
    done INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0,1)),
    checked_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (shop_id,customer_id,case_id,payment_id),
    FOREIGN KEY (shop_id,customer_id) REFERENCES sessions(shop_id,customer_id)
) STRICT;
"""


@dataclass(frozen=True)
class PaymentCase:
    shop_id: str
    customer_id: str = field(repr=False)
    case_id: str
    payment_id: str = field(repr=False)
    state: str
    event_id: str | None = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.shop_id, self.customer_id, self.case_id, self.payment_id


class PaymentMonitor:
    def __init__(
        self,
        database: Database,
        router: SingleChatRouter,
        payments: Payments,
        *,
        shop_id: str,
        notify: Callable[[PaymentCase, FlowReply], Awaitable[None]],
        interval: float = 3,
    ) -> None:
        self.database, self.router, self.payments = database, router, payments
        self.shop_id, self.notify, self.interval = shop_id, notify, interval
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self._capacity = asyncio.Semaphore(4)

    async def initialize(self) -> None:
        async with self.database.connect() as connection:
            await connection.executescript(SCHEMA)

    async def signal(self, payment_id: str) -> None:
        async with self.database.connect() as connection:
            async with connection.execute(
                "SELECT 1 FROM return_flows WHERE shop_id=? "
                "AND json_extract(context_json,'$.payment_id')=? "
                "AND json_extract(context_json,'$.state')='AWAITING_PAYMENT' LIMIT 1",
                (self.shop_id, payment_id),
            ) as cursor:
                known = await cursor.fetchone()
        if known:
            self._wake.set()

    async def _pending(self) -> list[PaymentCase]:
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                """INSERT INTO payment_checks(shop_id,customer_id,case_id,payment_id)
                SELECT f.shop_id,f.customer_id,json_extract(f.context_json,'$.case_id'),
                    json_extract(f.context_json,'$.payment_id')
                FROM return_flows f JOIN shops s ON s.id=f.shop_id
                WHERE f.shop_id=? AND s.is_demo=0
                    AND json_extract(f.context_json,'$.state')='AWAITING_PAYMENT'
                    AND json_extract(f.context_json,'$.is_demo')=0
                    AND json_extract(f.context_json,'$.case_id') IS NOT NULL
                    AND json_extract(f.context_json,'$.payment_id') IS NOT NULL
                ON CONFLICT DO NOTHING""",
                (self.shop_id,),
            )
            async with connection.execute(
                """SELECT c.shop_id,c.customer_id,c.case_id,c.payment_id,
                    json_extract(f.context_json,'$.state'),c.event_id
                FROM payment_checks c JOIN return_flows f
                    ON f.shop_id=c.shop_id AND f.customer_id=c.customer_id
                JOIN shops s ON s.id=c.shop_id
                WHERE c.shop_id=? AND c.done=0 AND f.owner_token IS NULL AND s.is_demo=0
                    AND json_extract(f.context_json,'$.is_demo')=0
                    AND c.case_id=json_extract(f.context_json,'$.case_id')
                    AND c.payment_id=json_extract(f.context_json,'$.payment_id')
                    AND json_extract(f.context_json,'$.state') IN
                        ('AWAITING_PAYMENT','AWAITING_FULFILLMENT','MANAGER_REVIEW')
                ORDER BY c.checked_at,c.rowid LIMIT 50""",
                (self.shop_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        return [PaymentCase(*row) for row in rows]

    async def _checkpoint(self, case: PaymentCase) -> str:
        async with self.database.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                "UPDATE payment_checks SET event_id=COALESCE(event_id,?) "
                "WHERE shop_id=? AND customer_id=? AND case_id=? AND payment_id=?",
                (uuid4().hex, *case.key),
            )
            async with connection.execute(
                "SELECT event_id FROM payment_checks "
                "WHERE shop_id=? AND customer_id=? AND case_id=? AND payment_id=?",
                case.key,
            ) as cursor:
                row = await cursor.fetchone()
        assert row is not None
        return str(row[0])

    async def _check(self, case: PaymentCase) -> None:
        async with self._capacity:
            try:
                async with self.database.connect() as connection:
                    await connection.execute(
                        "UPDATE payment_checks SET checked_at=? "
                        "WHERE shop_id=? AND customer_id=? AND case_id=? AND payment_id=?",
                        (time_ns(), *case.key),
                    )
                if case.event_id is None:
                    if case.state != State.AWAITING_PAYMENT:
                        return
                    # A cheap read avoids producing router cache rows for every
                    # pending poll and keeps transient provider outages retryable.
                    payment = unpack(await self.payments.get_payment(payment_id=case.payment_id))
                    if payment.get("id") != case.payment_id or payment.get("status") != "succeeded":
                        return
                event_id = await self._checkpoint(case)
                reply = await self.router.confirm_payment(
                    case.shop_id,
                    case.customer_id,
                    case_id=case.case_id,
                    event_id=event_id,
                )
                if reply.state == State.AWAITING_PAYMENT:
                    # A receipt can still be pending. Use a fresh cache key next time.
                    async with self.database.connect() as connection:
                        await connection.execute(
                            "UPDATE payment_checks SET event_id=NULL "
                            "WHERE shop_id=? AND customer_id=? AND case_id=? AND payment_id=? "
                            "AND event_id=?",
                            (*case.key, event_id),
                        )
                    return
                if reply.case_id != case.case_id or reply.state not in {
                    State.AWAITING_FULFILLMENT,
                    State.MANAGER_REVIEW,
                }:
                    return
                # The sink durably enqueues before this row is marked done. A replay
                # after a crash uses the same notice ID and never sends it twice.
                await self.notify(case, reply)
                async with self.database.connect() as connection:
                    await connection.execute(
                        "UPDATE payment_checks SET done=1 "
                        "WHERE shop_id=? AND customer_id=? AND case_id=? AND payment_id=? "
                        "AND event_id=?",
                        (*case.key, event_id),
                    )
            except Exception:
                logger.warning("Payment check deferred; private provider details suppressed")

    async def tick(self) -> None:
        async with self._lock:
            await asyncio.gather(*(self._check(case) for case in await self._pending()))

    async def run(self) -> None:
        while True:
            self._wake.clear()
            try:
                await self.tick()
            except Exception:
                logger.warning("Payment polling temporarily unavailable")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.interval)
            except TimeoutError:
                pass


def create_payment_webhook(
    *,
    allow_tunnel_proxy: bool = False,
    proxy_token: str = "",
) -> APIRouter:
    router = APIRouter()

    @router.post("/webhooks/yookassa")
    async def notification(request: Request) -> dict[str, str]:
        if not source_allowed(
            request.client.host if request.client else None,
            allow_tunnel_proxy=allow_tunnel_proxy,
            proxy_token=proxy_token,
            presented_token=request.headers.get("X-Webhook-Proxy-Token", ""),
        ):
            raise HTTPException(403, "Источник уведомления не подтверждён.")
        body = bytearray()
        try:
            async with asyncio.timeout(5):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > MAX_NOTIFICATION_BYTES:
                        raise HTTPException(413, "Уменьшите размер уведомления.")
                    body.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "Повторите передачу уведомления целиком.") from None
        try:
            payment_id = payment_hint(bytes(body))
        except ValueError:
            raise HTTPException(400, "Передайте корректное JSON-уведомление ЮKassa.") from None
        if payment_id is not None:
            try:
                monitor: PaymentMonitor = request.app.state.payment_monitor
                await monitor.signal(payment_id)
            except Exception:
                raise HTTPException(503, "Повторите уведомление позже.") from None
        # Always the same 200 for known, duplicate, early and irrelevant events.
        return {"status": "accepted"}

    return router
