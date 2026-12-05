"""Validate the demo catalog inputs before implementing the CSV loader."""

import csv
import re
from decimal import Decimal
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HEADER = ["sku", "name", "category", "size", "color", "price_rub", "stock_qty", "is_upsell"]


@pytest.mark.parametrize("filename", ["demo_clothing.csv", "demo_shoes.csv"])
def test_demo_catalog_is_clean_csv(filename: str) -> None:
    """Require UTF-8, consistent columns, unique SKUs and valid catalog values."""
    path = DATA_DIR / filename
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "CSV must not contain a UTF-8 BOM"
    content = raw.decode("utf-8")
    assert "```" not in content
    assert "\x00" not in content
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))

    assert rows[0] == HEADER
    assert len(rows) > 1, "Catalog must contain products"
    skus: set[str] = set()
    for row in rows[1:]:
        assert len(row) == len(HEADER), f"Invalid column count: {row}"
        assert all(value and value == value.strip() for value in row)
        sku, _name, _category, _size, _color, price, stock, upsell = row
        assert sku not in skus, f"Duplicate SKU: {sku}"
        skus.add(sku)
        assert re.fullmatch(r"[0-9]+\.[0-9]{2}", price), f"Invalid price: {price}"
        assert Decimal(price) > 0
        assert re.fullmatch(r"[0-9]+", stock), f"Invalid stock: {stock}"
        assert upsell in {"true", "false"}
