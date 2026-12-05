"""Persistence tests against real temporary SQLite files, without external services."""

import asyncio
import csv
import sqlite3
from collections.abc import Coroutine
from decimal import Decimal
from pathlib import Path

import pytest

from src.db import CATALOG_HEADER, CatalogError, Database, parse_catalog

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def run[T](task: Coroutine[object, object, T]) -> T:
    return asyncio.run(task)


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "nested" / "test.db")
    run(database.initialize())
    run(database.create_shop("shop_a", "Shop A"))
    run(database.create_shop("shop_b", "Shop B", trust_mode="cautious"))
    return database


def write_catalog(tmp_path: Path, rows: list[list[str]]) -> Path:
    path = tmp_path / "catalog.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CATALOG_HEADER)
        writer.writerows(rows)
    return path


def product_row(sku: str = "TEST", price: str = "0.10") -> list[str]:
    return [sku, "Test, product", "Clothing", "M", "Black", price, "2", "false"]


async def scalar(database: Database, sql: str, params: tuple[str, ...] = ()) -> object:
    async with database.connect() as connection:
        async with connection.execute(sql, params) as cursor:
            row = await cursor.fetchone()
            assert row is not None
            return row[0]


def test_initialize_is_repeatable_and_keeps_settings(db: Database) -> None:
    run(db.initialize())
    assert run(scalar(db, "SELECT count(*) FROM shops")) == 2
    assert run(scalar(db, "SELECT trust_mode FROM shops WHERE id = 'shop_b'")) == "cautious"
    assert run(scalar(db, "PRAGMA foreign_keys")) == 1
    assert run(scalar(db, "PRAGMA journal_mode")) == "wal"
    assert run(scalar(db, "SELECT count(*) FROM orders")) == 0


def test_import_roundtrip_preserves_decimal_and_scopes_skus(db: Database, tmp_path: Path) -> None:
    path = write_catalog(tmp_path, [product_row()])
    assert run(db.import_catalog("shop_a", path)) == 1
    product = run(db.get_product("shop_a", "TEST"))
    assert product is not None
    assert product.price_rub == Decimal("0.10")
    assert product.name == "Test, product"
    assert product.is_upsell is False
    assert run(db.get_product("shop_b", "TEST")) is None
    path = write_catalog(tmp_path, [product_row(price="0.29")])
    run(db.import_catalog("shop_b", path))
    other = run(db.get_product("shop_b", "TEST"))
    assert other is not None and other.price_rub == Decimal("0.29")
    assert run(scalar(db, "SELECT typeof(price_rub) FROM products LIMIT 1")) == "text"


def test_reimport_updates_without_duplicates_or_deleting_history(
    db: Database, tmp_path: Path
) -> None:
    run(db.import_catalog("shop_a", write_catalog(tmp_path, [product_row(), product_row("KEEP")])))
    run(db.import_catalog("shop_a", write_catalog(tmp_path, [product_row(price="10.99")])))
    product = run(db.get_product("shop_a", "TEST"))
    assert product is not None and product.price_rub == Decimal("10.99")
    assert run(scalar(db, "SELECT count(*) FROM products WHERE shop_id = 'shop_a'")) == 2


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        (5, "NaN"),
        (5, "Infinity"),
        (5, "1e2"),
        (5, "1.001"),
        (5, "0.00"),
        (5, "-1.00"),
        (6, "-1"),
        (6, "1.5"),
        (6, "999999999999999999999"),
        (7, "yes"),
        (0, ""),
        (1, " padded "),
    ],
)
def test_bad_row_leaves_catalog_unchanged(
    db: Database,
    tmp_path: Path,
    field: int,
    invalid: str,
) -> None:
    run(db.import_catalog("shop_a", DATA_DIR / "demo_clothing.csv"))
    bad_row = product_row("BAD")
    bad_row[field] = invalid
    path = write_catalog(tmp_path, [product_row(), bad_row])
    with pytest.raises(CatalogError, match="Исправьте"):
        run(db.import_catalog("shop_a", path))
    assert run(db.get_product("shop_a", "TEST")) is None
    assert run(scalar(db, "SELECT count(*) FROM products")) == 7


@pytest.mark.parametrize("kind", ["empty", "header", "duplicate", "columns", "encoding", "quotes"])
def test_rejects_malformed_catalog(tmp_path: Path, kind: str) -> None:
    path = write_catalog(tmp_path, [])
    if kind == "header":
        path.write_text("sku,name\nX,Y\n", encoding="utf-8")
    elif kind == "duplicate":
        path = write_catalog(tmp_path, [product_row(), product_row()])
    elif kind == "columns":
        path = write_catalog(tmp_path, [product_row() + ["extra"]])
    elif kind == "encoding":
        path.write_bytes(b"\xff\xfe\xff")
    elif kind == "quotes":
        path.write_text(",".join(CATALOG_HEADER) + '\n"unclosed', encoding="utf-8")
    with pytest.raises(CatalogError):
        parse_catalog(path)


def test_import_accepts_utf8_bom(tmp_path: Path) -> None:
    path = write_catalog(tmp_path, [product_row()])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert parse_catalog(path)[0].price_rub == Decimal("0.10")


def test_database_failure_rolls_back_whole_import(db: Database, tmp_path: Path) -> None:
    async def scenario() -> None:
        async with db.connect() as connection:
            await connection.execute("""CREATE TRIGGER reject_bad BEFORE INSERT ON products
                WHEN NEW.sku = 'BAD' BEGIN SELECT RAISE(ABORT, 'rejected'); END""")
        path = write_catalog(tmp_path, [product_row(), product_row("BAD")])
        with pytest.raises(sqlite3.IntegrityError, match="rejected"):
            await db.import_catalog("shop_a", path)
        assert await scalar(db, "SELECT count(*) FROM products") == 0

    run(scenario())


def test_unknown_shop_cannot_receive_products(db: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        run(db.import_catalog("missing", DATA_DIR / "demo_shoes.csv"))
    assert run(scalar(db, "SELECT count(*) FROM products")) == 0


def test_seed_is_idempotent_and_preserves_modified_state(db: Database) -> None:
    async def scenario() -> None:
        await db.seed_demo(DATA_DIR)
        async with db.connect() as connection:
            await connection.execute("UPDATE products SET stock_qty = 0 WHERE sku = 'JKT-BASE-M'")
            await connection.execute("""UPDATE sessions SET current_agent = 'returns_manager'
                WHERE shop_id = 'demo_clothing'""")
        await db.seed_demo(DATA_DIR)
        assert await scalar(db, "SELECT count(*) FROM products") == 12
        assert await scalar(db, "SELECT count(*) FROM orders") == 2
        assert await scalar(db, "SELECT count(*) FROM order_items") == 2
        assert await scalar(db, "SELECT count(*) FROM sessions") == 2
        assert await scalar(db, "SELECT stock_qty FROM products WHERE sku = 'JKT-BASE-M'") == 0
        assert await scalar(db, "SELECT total_rub FROM orders WHERE shop_id = 'demo_clothing'") == (
            "11900.00"
        )
        assert await scalar(db, "SELECT total_rub FROM orders WHERE shop_id = 'demo_shoes'") == (
            "9900.00"
        )
        assert await scalar(
            db, "SELECT current_agent FROM sessions WHERE shop_id='demo_clothing'"
        ) == ("returns_manager")
        assert await db.get_customer_payment_ids("demo_clothing", "demo_customer") == []
        assert await scalar(db, "SELECT count(*) FROM pragma_foreign_key_check") == 0

    run(scenario())


def test_seed_collision_rolls_back_both_shops(db: Database) -> None:
    run(db.create_shop("demo_shoes", "Real shop"))
    with pytest.raises(ValueError, match="Демо-ID"):
        run(db.seed_demo(DATA_DIR))
    assert run(scalar(db, "SELECT count(*) FROM products")) == 0
    assert run(scalar(db, "SELECT count(*) FROM shops WHERE id = 'demo_clothing'")) == 0


def test_seed_validates_both_files_before_writing(db: Database, tmp_path: Path) -> None:
    (tmp_path / "demo_clothing.csv").write_bytes((DATA_DIR / "demo_clothing.csv").read_bytes())
    (tmp_path / "demo_shoes.csv").write_text("bad", encoding="utf-8")
    with pytest.raises(CatalogError):
        run(db.seed_demo(tmp_path))
    assert run(scalar(db, "SELECT count(*) FROM shops")) == 2


def test_customer_payment_mapping_is_tenant_scoped(db: Database) -> None:
    async def scenario() -> None:
        async with db.connect() as connection:
            await connection.executemany(
                """INSERT INTO orders (shop_id, id, customer_id, payment_id, total_rub)
                   VALUES (?, ?, ?, ?, '0.10')""",
                [
                    ("shop_a", "1", "c", "pay1"),
                    ("shop_a", "2", "c", "pay2"),
                    ("shop_b", "1", "c", "pay3"),
                    ("shop_a", "3", "other", "pay4"),
                ],
            )
        assert await db.get_customer_payment_ids("shop_a", "c") == ["pay1", "pay2"]
        assert await db.get_customer_payment_ids("shop_b", "c") == ["pay3"]
        assert await db.get_customer_payment_ids("shop_a", "' OR 1=1 --") == []

    run(scenario())


def test_order_item_cannot_reference_another_shops_product(db: Database) -> None:
    async def scenario() -> None:
        await db.import_catalog("shop_a", DATA_DIR / "demo_clothing.csv")
        async with db.connect() as connection:
            await connection.execute("""INSERT INTO orders (shop_id, id, customer_id, total_rub)
                VALUES ('shop_b', '1', 'c', '11900.00')""")
        with pytest.raises(sqlite3.IntegrityError):
            async with db.connect() as connection:
                await connection.execute("""INSERT INTO order_items
                    (shop_id, order_id, sku, quantity, unit_price_rub)
                    VALUES ('shop_b', '1', 'JKT-BASE-M', 1, '11900.00')""")

    run(scenario())


def test_return_requires_order_owner_and_unique_idempotency_key(db: Database) -> None:
    async def scenario() -> None:
        await db.seed_demo(DATA_DIR)
        sql = """INSERT INTO return_requests
            (shop_id, id, order_id, customer_id, requested_amount_rub, idempotency_key)
            VALUES ('demo_clothing', ?, 'demo_order', ?, '11900.00', ?)"""
        async with db.connect() as connection:
            await connection.execute(sql, ("r1", "demo_customer", "key1"))
        for params in [("r2", "other_customer", "key2"), ("r3", "demo_customer", "key1")]:
            with pytest.raises(sqlite3.IntegrityError):
                async with db.connect() as connection:
                    await connection.execute(sql, params)
        assert await scalar(db, "SELECT count(*) FROM return_requests") == 1

    run(scenario())
