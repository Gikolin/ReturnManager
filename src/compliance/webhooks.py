"""YooKassa notification source checks and minimal, untrusted payload parsing."""

import json
import re
from hmac import compare_digest
from ipaddress import IPv6Address, ip_address, ip_network
from typing import Any

YOOKASSA_NETWORKS = tuple(
    ip_network(value)
    for value in (
        "185.71.76.0/27",
        "185.71.77.0/27",
        "77.75.153.0/25",
        "77.75.156.11/32",
        "77.75.156.35/32",
        "77.75.154.128/25",
        "2a02:5180::/32",
    )
)
MAX_NOTIFICATION_BYTES = 64 * 1024


def source_allowed(
    peer: str | None,
    *,
    allow_tunnel_proxy: bool = False,
    proxy_token: str = "",
    presented_token: str = "",
) -> bool:
    """Use the socket peer only. Forwarded/X-Forwarded-For are never trusted.

    A local tunnel must replace X-Webhook-Proxy-Token with a private origin-side
    secret. Merely enabling the flag or connecting from loopback grants nothing.
    """
    if not peer or "%" in peer:
        return False
    try:
        address = ip_address(peer)
    except ValueError:
        return False
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if any(address in network for network in YOOKASSA_NETWORKS):
        return True
    return (
        allow_tunnel_proxy
        and address.is_loopback
        and len(proxy_token) >= 32
        and compare_digest(proxy_token.encode(), presented_token.encode())
    )


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Повторяющиеся поля уведомления.")
        result[key] = value
    return result


def payment_hint(body: bytes) -> str | None:
    """Read only an object ID; status, amount, metadata and PII are discarded."""
    if len(body) > MAX_NOTIFICATION_BYTES:
        raise ValueError("Уменьшите размер уведомления.")
    try:
        data = json.loads(body, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError):
        raise ValueError("Передайте корректное JSON-уведомление.") from None
    if (
        not isinstance(data, dict)
        or data.get("type") != "notification"
        or not isinstance(data.get("event"), str)
        or not isinstance(data.get("object"), dict)
    ):
        raise ValueError("Передайте type, event и object уведомления.")
    if data["event"] != "payment.succeeded":
        return None
    payment_id = data["object"].get("id")
    if not isinstance(payment_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", payment_id):
        raise ValueError("Передайте идентификатор платежа в object.id.")
    return payment_id
