"""Plain-text transcription formats (text, srt, vtt) from the provider to the client."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

from src.api import main
from src.core.config_manager import Settings
from src.core.config_schema import ModelEntry, ProviderEntry
from src.providers.base import Provider

SRT = "1\n00:00:00,000 --> 00:00:01,200\nПривет.\n\n"


async def _transcribe(answer: httpx.Response, **params):
    """Provider.transcriptions against an upstream giving `answer`; returns (result, sent body)."""
    sent = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request.read())
        return answer

    provider = Provider(ProviderEntry(type="openai", base_url="http://stt/v1"), Settings(), "stt")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        provider.pool.client = client
        body = {"audio": {"filename": "a.wav", "content_type": "audio/wav", "data": b"x"}, "params": params}
        return await provider.transcriptions(body, "m", ModelEntry(provider="stt")), sent[0]


class TestProvider:

    @pytest.mark.asyncio
    @pytest.mark.parametrize("response_format", ["text", "srt", "vtt"])
    @pytest.mark.parametrize("content_type", ["text/plain; charset=utf-8", "text/vtt", "application/x-subrip"])
    async def test_plain_text_answer_is_returned_as_is(self, response_format, content_type):
        answer = httpx.Response(200, content=SRT.encode(), headers={"content-type": content_type})
        result, sent = await _transcribe(answer, response_format=response_format)
        assert result == SRT
        assert f'name="response_format"\r\n\r\n{response_format}\r\n'.encode() in sent

    @pytest.mark.asyncio
    async def test_json_answer_to_a_text_format_stays_json(self):
        """An upstream that ignores response_format keeps working as before."""
        result, _ = await _transcribe(httpx.Response(200, json={"text": "ok"}), response_format="srt")
        assert result == {"text": "ok"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("params", "content_type"), [
        ({"response_format": "json"}, "text/plain"),
        ({"response_format": "text", "return_timestamps": True}, "text/plain"),
        ({"response_format": "text"}, "text/html"),
    ])
    async def test_unexpected_non_json_is_still_refused(self, params, content_type):
        answer = httpx.Response(200, content=b"<html>", headers={"content-type": content_type})
        with pytest.raises(HTTPException) as exc_info:
            await _transcribe(answer, **params)
        assert exc_info.value.status_code == 502


class TestRoute:

    @pytest.mark.asyncio
    async def test_text_is_sent_unquoted_and_json_unchanged(self, monkeypatch):
        service = MagicMock()
        monkeypatch.setattr(main.app.state, "transcription_service", service, raising=False)
        call = {"request": SimpleNamespace(), "auth_context": MagicMock()}

        service.create_transcription = AsyncMock(return_value=SRT)
        response = await main.create_transcription(**call)
        assert response.body.decode() == SRT
        assert response.headers["content-type"] == "text/plain; charset=utf-8"

        service.create_transcription = AsyncMock(return_value={"text": "ok"})
        assert await main.create_transcription(**call) == {"text": "ok"}
