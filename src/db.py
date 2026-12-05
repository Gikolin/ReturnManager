"""SQLite persistence and offline fixtures: python -m src.db --database demo.db seed-demo.

Each operation owns a connection/transaction. Money is TEXT in SQLite and Decimal
in Python. Demo payment IDs are never returned for calls to the payment provider.
"""

import argparse
import asyncio
import csv
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

import aiosqlite

CATALOG_HEADER = ("sku", "name", "category", "size", "color", "price_rub", "stock_qty", "is_upsell")
SCHEMA = """
CREATE TABLE IF NOT EXISTS shops (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    connection_mode TEXT NOT NULL DEFAULT 'standalone'
        CHECK (connection_mode IN ('standalone', 'handoff')),
    trust_mode TEXT NOT NULL DEFAULT 'auto_exchange'
        CHECK (trust_mode IN ('auto_exchange', 'cautious')),
    logistics_mode TEXT NOT NULL DEFAULT 'safe' CHECK (logistics_mode IN ('safe', 'vip')),
    vat_code INTEGER NOT NULL DEFAULT 1 CHECK (vat_code BETWEEN 1 AND 12),
    tax_system_code INTEGER NOT NULL DEFAULT 1 CHECK (tax_system_code BETWEEN 1 AND 6),
    max_auto_discount_percent TEXT NOT NULL DEFAULT '0.00',
    manager_telegram_id INTEGER,
    llm_provider TEXT NOT NULL DEFAULT 'yandex',
    is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;
CREATE TABLE IF NOT EXISTS products (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    sku TEXT NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    size TEXT NOT NULL,
    color TEXT NOT NULL,
    price_rub TEXT NOT NULL,
    stock_qty INTEGER NOT NULL CHECK (stock_qty >= 0),
    is_upsell INTEGER NOT NULL CHECK (is_upsell IN (0, 1)),
    PRIMARY KEY (shop_id, sku)
) STRICT;
CREATE TABLE IF NOT EXISTS orders (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    payment_id TEXT,
    payment_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (payment_status IN ('pending', 'succeeded', 'canceled', 'demo')),
    total_rub TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'RUB' CHECK (currency = 'RUB'),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (shop_id, id),
    UNIQUE (shop_id, payment_id),
    UNIQUE (shop_id, id, customer_id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(shop_id, customer_id);
CREATE TABLE IF NOT EXISTS order_items (
    shop_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_rub TEXT NOT NULL,
    PRIMARY KEY (shop_id, order_id, sku),
    FOREIGN KEY (shop_id, order_id) REFERENCES orders(shop_id, id),
    FOREIGN KEY (shop_id, sku) REFERENCES products(shop_id, sku)
) STRICT;
CREATE TABLE IF NOT EXISTS sessions (
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    current_agent TEXT NOT NULL DEFAULT 'sales'
        CHECK (current_agent IN ('sales', 'returns_manager')),
    state TEXT NOT NULL DEFAULT 'SALES',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (shop_id, customer_id)
) STRICT;
CREATE TABLE IF NOT EXISTS return_requests (
    shop_id TEXT NOT NULL,
    id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_manager',
    requested_amount_rub TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    refund_id TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (shop_id, id),
    UNIQUE (shop_id, idempotency_key),
    UNIQUE (shop_id, refund_id),
    FOREIGN KEY (shop_id, order_id, customer_id)
        REFERENCES orders(shop_id, id, customer_id)
) STRICT;
CREATE TABLE IF NOT EXISTS return_flows (
    shop_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    context_json TEXT NOT NULL,
    owner_token TEXT,
    PRIMARY KEY (shop_id, customer_id),
    FOREIGN KEY (shop_id, customer_id) REFERENCES sessions(shop_id, customer_id)
) STRICT;
CREATE TABLE IF NOT EXISTS routed_messages (
    shop_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    reply_json TEXT NOT NULL,
    PRIMARY KEY (shop_id, customer_id, message_id),
    FOREIGN KEY (shop_id, customer_id) REFERENCES sessions(shop_id, customer_id)
) STRICT;
CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    shop_id TEXT NOT NULL REFERENCES shops(id),
    customer_id TEXT NOT NULL,
    case_id TEXT,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    from_agent TEXT NOT NULL,
    to_agent TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;
"""


class CatalogError(ValueError):
    """Catalog validation failure without echoing user-supplied values."""


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    category: str
    size: str
    color: str
    price_rub: Decimal
    stock_qty: int
    is_upsell: bool


def parse_catalog(path: str | Path) -> list[Product]:
    """Validate the entire UTF-8 CSV before allowing any database writes."""
    products: list[Product] = []
    seen: set[str] = set()
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if tuple(next(reader, [])) != CATALOG_HEADER:
                raise CatalogError("Исправьте CSV: используйте заголовок из демо-каталога.")
            for row in reader:
                line = reader.line_num
                if len(row) != len(CATALOG_HEADER) or any(
                    not cell or cell != cell.strip() or "\x00" in cell for cell in row
                ):
                    raise CatalogError(f"Исправьте строку {line}: заполните ровно 8 полей.")
                sku, name, category, size, color, price, stock, upsell = row
                if sku in seen:
                    raise CatalogError(f"Исправьте строку {line}: SKU не должен повторяться.")
                if not re.fullmatch(r"[0-9]{1,16}\.[0-9]{2}", price) or Decimal(price) <= 0:
                    raise CatalogError(f"Исправьте строку {line}: нужна цена вида 11900.00 > 0.")
                if not re.fullmatch(r"[0-9]{1,18}", stock):
                    raise CatalogError(f"Исправьте строку {line}: остаток должен быть целым >= 0.")
                if upsell not in {"true", "false"}:
                    raise CatalogError(
                        f"Исправьте строку {line}: is_upsell должен быть true/false."
                    )
                products.append(
                    Product(
                        sku,
                        name,
                        category,
                        size,
                        color,
                        Decimal(price),
                        int(stock),
                        upsell == "true",
                    )
                )
                seen.add(sku)
    except (UnicodeError, csv.Error) as exc:
        raise CatalogError("Сохраните корректный UTF-8 CSV с разделителем-запятой.") from exc
    if not products:
        raise CatalogError("Добавьте в каталог хотя бы один товар.")
    return products


def _product_values(shop_id: str, product: Product) -> tuple[str | int, ...]:
    return (
        shop_id,
        product.sku,
        product.name,
        product.category,
        product.size,
        product.color,
        format(product.price_rub, ".2f"),
        product.stock_qty,
        int(product.is_upsell),
    )


PRODUCT_INSERT = """
INSERT INTO products
    (shop_id, sku, name, category, size, color, price_rub, stock_qty, is_upsell)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


class Database:
    """File-backed persistence with tenant-scoped keys and foreign keys enabled."""

    def __init__(self, path: str | Path) -> None:
        if str(path) == ":memory:":
            raise ValueError("Укажите SQLite-файл: операции используют разные соединения.")
        self.path = Path(path)

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Commit on success and roll back on failure, including cancellation."""
        async with aiosqlite.connect(self.path, timeout=5) as connection:
            connection.row_factory = aiosqlite.Row
            await connection.execute("PRAGMA foreign_keys = ON")
            try:
                yield connection
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise

    async def initialize(self) -> None:
        """Create schema idempotently; no demo data or credentials are inserted."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with self.connect() as connection:
            async with connection.execute("PRAGMA journal_mode = WAL") as cursor:
                await cursor.fetchone()
            await connection.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nCOMMIT;")

    async def create_shop(
        self,
        shop_id: str,
        name: str,
        *,
        trust_mode: Literal["auto_exchange", "cautious"] = "auto_exchange",
        connection_mode: Literal["standalone", "handoff"] = "standalone",
    ) -> None:
        if not shop_id.strip() or not name.strip():
            raise ValueError("Укажите непустые ID и название магазина.")
        async with self.connect() as connection:
            await connection.execute(
                "INSERT INTO shops (id, name, trust_mode, connection_mode) VALUES (?, ?, ?, ?)",
                (shop_id, name, trust_mode, connection_mode),
            )

    async def import_catalog(self, shop_id: str, path: str | Path) -> int:
        """Atomically upsert products; retain missing SKUs for order history.

        Reimport intentionally updates price/stock from the supplied snapshot.
        """
        products = await asyncio.to_thread(parse_catalog, path)
        async with self.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.executemany(
                PRODUCT_INSERT
                + """ ON CONFLICT(shop_id, sku) DO UPDATE SET
                    name=excluded.name, category=excluded.category, size=excluded.size,
                    color=excluded.color, price_rub=excluded.price_rub,
                    stock_qty=excluded.stock_qty, is_upsell=excluded.is_upsell""",
                [_product_values(shop_id, product) for product in products],
            )
        return len(products)

    async def get_product(self, shop_id: str, sku: str) -> Product | None:
        async with self.connect() as connection:
            async with connection.execute(
                "SELECT * FROM products WHERE shop_id = ? AND sku = ?", (shop_id, sku)
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return Product(
            sku=str(row["sku"]),
            name=str(row["name"]),
            category=str(row["category"]),
            size=str(row["size"]),
            color=str(row["color"]),
            price_rub=Decimal(str(row["price_rub"])),
            stock_qty=int(row["stock_qty"]),
            is_upsell=bool(row["is_upsell"]),
        )

    async def get_customer_payment_ids(self, shop_id: str, customer_id: str) -> list[str]:
        """Return locally linked payment IDs, excluding offline demo fixtures."""
        async with self.connect() as connection:
            async with connection.execute(
                """SELECT payment_id FROM orders WHERE shop_id = ? AND customer_id = ?
                   AND payment_id IS NOT NULL AND payment_status != 'demo' ORDER BY id""",
                (shop_id, customer_id),
            ) as cursor:
                return [str(row[0]) for row in await cursor.fetchall()]

    async def seed_demo(self, data_dir: str | Path) -> None:
        """Insert two offline shops/orders once; never reset existing demo state."""
        fixtures = (
            ("demo_clothing", "Демо: одежда", "demo_clothing.csv", "JKT-BASE-M"),
            ("demo_shoes", "Демо: обувь", "demo_shoes.csv", "SNK-CITY-42"),
        )
        catalogs = [
            await asyncio.to_thread(parse_catalog, Path(data_dir) / filename)
            for _, _, filename, _ in fixtures
        ]
        await self.initialize()
        async with self.connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            for (shop_id, name, _, sku), products in zip(fixtures, catalogs, strict=True):
                async with connection.execute(
                    "SELECT is_demo FROM shops WHERE id = ?", (shop_id,)
                ) as cursor:
                    existing = await cursor.fetchone()
                if existing is not None and not existing[0]:
                    raise ValueError("Демо-ID занят настоящим магазином. Используйте отдельную БД.")
                await connection.execute(
                    "INSERT INTO shops (id, name, is_demo) VALUES (?, ?, 1) ON CONFLICT DO NOTHING",
                    (shop_id, name),
                )
                await connection.executemany(
                    PRODUCT_INSERT + " ON CONFLICT(shop_id, sku) DO NOTHING",
                    [_product_values(shop_id, product) for product in products],
                )
                async with connection.execute(
                    "SELECT price_rub FROM products WHERE shop_id = ? AND sku = ?", (shop_id, sku)
                ) as cursor:
                    product_row = await cursor.fetchone()
                assert product_row is not None
                price = str(product_row[0])
                await connection.execute(
                    """INSERT INTO orders
                       (shop_id, id, customer_id, payment_id, payment_status, total_rub)
                       VALUES (?, 'demo_order', 'demo_customer', ?, 'demo', ?)
                       ON CONFLICT(shop_id, id) DO NOTHING""",
                    (shop_id, f"offline_{shop_id}", price),
                )
                await connection.execute(
                    """INSERT INTO order_items (shop_id, order_id, sku, quantity, unit_price_rub)
                       VALUES (?, 'demo_order', ?, 1, ?)
                       ON CONFLICT(shop_id, order_id, sku) DO NOTHING""",
                    (shop_id, sku, price),
                )
                await connection.execute(
                    """INSERT INTO sessions (shop_id, customer_id)
                       VALUES (?, 'demo_customer') ON CONFLICT DO NOTHING""",
                    (shop_id,),
                )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="returns_manager.db")
    parser.add_argument("command", choices=["init", "seed-demo"])
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    args = parser.parse_args(argv)
    database = Database(args.database)
    if args.command == "seed-demo":
        asyncio.run(database.seed_demo(args.data_dir))
    else:
        asyncio.run(database.initialize())
    print(f"SQLite: {args.command} completed.")


if __name__ == "__main__":
    main()
