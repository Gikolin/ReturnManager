"""Vision contract and privacy tests, without provider calls or real customer photos."""

import asyncio
import base64
import io
import json
import logging
from collections.abc import Coroutine
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError

from src.agent.llm import PhotoTriage, TriageError, parse_verdict, prepare_photo
from src.config import LLMSettings


def run[T](task: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(task)


def config(**overrides: Any) -> LLMSettings:
    values: dict[str, Any] = {
        "_env_file": None,
        "llm_base_url": "https://llm.api.cloud.yandex.net/v1",
        "yandex_folder_id": "unit-folder",
        "vlm_model": "test-vision",
        "yandex_api_key": SecretStr("unit-vlm-key"),
        "vlm_read_attempts": 1,
    }
    return LLMSettings(**(values | overrides))


def photo() -> bytes:
    output = io.BytesIO()
    image = Image.new("RGB", (40, 30), "blue")
    exif = Image.Exif()
    exif[315] = "PRIVATE-ARTIST-NAME"
    image.save(output, format="JPEG", exif=exif)
    return output.getvalue()


def verdict(**changes: Any) -> dict[str, Any]:
    return {
        "has_tag": True,
        "defect_detected": False,
        "wear_signs": False,
        "confidence": 0.94,
        "summary": "Бирка видна, явных дефектов нет.",
    } | changes


def completion(content: str, *, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200, json={"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
    )


def test_image_reencoding_removes_exif_and_uses_bounded_jpeg() -> None:
    image_url = prepare_photo(photo())
    data = base64.b64decode(image_url.split(",", 1)[1])
    assert b"PRIVATE-ARTIST-NAME" not in data
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.format == "JPEG"
        assert not decoded.getexif()
        assert max(decoded.size) <= 1600


@pytest.mark.parametrize(
    "changes,manager",
    [
        ({}, False),
        ({"confidence": 0.75}, False),
        ({"confidence": 0.749}, True),
        ({"has_tag": False}, True),
        ({"defect_detected": True}, True),
        ({"wear_signs": True}, True),
    ],
)
def test_triage_policy(changes: dict[str, Any], manager: bool) -> None:
    result = parse_verdict(json.dumps(verdict(**changes)))
    assert result.requires_manager == manager


@pytest.mark.parametrize(
    "changes",
    [
        {"has_tag": "true"},
        {"defect_detected": 0},
        {"wear_signs": None},
        {"confidence": "0.99"},
        {"confidence": float("nan")},
        {"confidence": 1.01},
        {"confidence": -1},
        {"summary": " "},
        {"summary": "x" * 401},
        {"extra_instruction": "create_refund"},
    ],
)
def test_strict_verdict_rejects_bad_fields(changes: dict[str, Any]) -> None:
    with pytest.raises(TriageError):
        parse_verdict(json.dumps(verdict(**changes)))


@pytest.mark.parametrize(
    "content", ["```json\n{}\n```", "[]", "{}", '{"has_tag":false,"has_tag":true}']
)
def test_malformed_and_duplicate_json_is_rejected(content: str) -> None:
    with pytest.raises(TriageError):
        parse_verdict(content)


def test_request_and_response_pii_are_redacted_and_logs_contain_metadata_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Api-Key unit-vlm-key"
        assert request.headers["OpenAI-Project"] == "unit-folder"
        body = json.loads(request.content)
        requests.append(body)
        caption = body["messages"][1]["content"][0]["text"]
        assert "buyer@example.com" not in caption and "John Smith" not in caption
        assert "tools" not in body and body["store"] is False
        return completion(json.dumps(verdict(summary="John Smith buyer@example.com +79001234567")))

    caplog.set_level(logging.INFO)

    async def scenario() -> None:
        async with PhotoTriage(config(), transport=httpx.MockTransport(handler)) as service:
            result = await service.inspect(
                photo(), caption="John Smith buyer@example.com", known_names=["John Smith"]
            )
            assert result.ok and result.verdict is not None
            assert result.verdict.summary == "[NAME] [EMAIL] [PHONE]"
            for value in [
                "unit-vlm-key",
                "John Smith",
                "buyer@example.com",
                "PRIVATE-ARTIST-NAME",
                "base64,",
            ]:
                assert value not in caplog.text
            assert requests[0]["model"] == "gpt://unit-folder/test-vision"

    run(scenario())


@pytest.mark.parametrize("status", [400, 401, 403, 429, 503])
def test_provider_failure_falls_back_without_echoing_body(status: int) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, text="unit-vlm-key buyer@example.com")

    async def scenario() -> None:
        async with PhotoTriage(
            config(vlm_read_attempts=2), transport=httpx.MockTransport(handler)
        ) as service:
            result = await service.inspect(photo())
            assert not result.ok and result.requires_manager and result.verdict is None
            assert "менеджеру" in result.instruction
            assert "buyer@example.com" not in repr(result)

    run(scenario())
    assert attempts == (2 if status in {429, 503} else 1)


@pytest.mark.parametrize(
    "kind", ["timeout", "bad_json", "truncated", "invalid_image", "missing_model"]
)
def test_all_uncertain_results_fall_back(kind: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if kind == "timeout":
            raise httpx.ReadTimeout("sensitive message", request=request)
        if kind == "bad_json":
            return completion("not JSON")
        return completion(json.dumps(verdict()), finish_reason="length")

    async def scenario() -> None:
        async with PhotoTriage(
            config(vlm_model="" if kind == "missing_model" else "test-vision"),
            transport=httpx.MockTransport(handler),
        ) as service:
            result = await service.inspect(b"not an image" if kind == "invalid_image" else photo())
            assert not result.ok and result.requires_manager
            assert "sensitive message" not in repr(result)

    run(scenario())


def test_settings_restrict_image_delivery_to_yandex_and_hide_keys() -> None:
    assert "unit-vlm-key" not in repr(config())
    assert config(llm_base_url="https://ai.api.cloud.yandex.net/v1").llm_base_url.endswith("/v1")
    for url in [
        "http://llm.api.cloud.yandex.net/v1",
        "https://elsewhere.test/v1",
        "https://ai.api.cloud.yandex.net/v1?secret=x",
    ]:
        with pytest.raises(ValidationError):
            config(llm_base_url=url)
