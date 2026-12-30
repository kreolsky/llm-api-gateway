"""Transcription multipart: plain-text answers (text, srt, vtt) to the client, form fields to the provider."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from src.api import main
from src.core.config_manager import Settings
from src.core.config_schema import ModelEntry, ProviderEntry, parse_config
from src.providers.base import Provider
from src.services.transcription_service import TranscriptionService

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


async def _forwarded_fields(monkeypatch, fields: dict) -> list[tuple[str, str]]:
    """Post `fields` with a file to the real route; returns the form fields the provider received."""
    sent = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request.read().decode())
        return httpx.Response(200, json={"text": "ok"})

    config_manager = MagicMock(settings=Settings())
    config_manager.get_config.return_value = parse_config({
        "models": {"stt/m": {"provider": "stt", "provider_model_name": "m"}},
        "providers": {"stt": {"type": "openai", "base_url": "http://stt/v1"}},
        "user_keys": {"proj": {"api_key": "k", "allowed_models": ["stt/m"]}},
    })
    provider = Provider(ProviderEntry(type="openai", base_url="http://stt/v1"), Settings(), "stt")
    service = TranscriptionService(config_manager, MagicMock(get=MagicMock(return_value=provider)))
    monkeypatch.setattr(main.app.state, "transcription_service", service, raising=False)
    # WHY: the real routes without the middleware, which would write a usage row.
    app = FastAPI()
    app.include_router(main.app.router)
    app.state.config_manager = config_manager

    async with (httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as provider.pool.client,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client):
        response = await client.post("/v1/audio/transcriptions", headers={"authorization": "Bearer k"},
                                     data={"model": "stt/m", **fields}, files={"file": ("a.wav", b"x", "audio/wav")})
    assert response.status_code == 200, response.text
    return re.findall(r'name="([^"]+)"\r\n\r\n(.*?)\r\n--', sent[0], re.DOTALL)


class TestForwardedFields:

    BASE = [("temperature", "0.0"), ("response_format", "json"), ("model", "m")]

    @pytest.mark.asyncio
    async def test_fields_the_client_left_out_are_not_sent(self, monkeypatch):
        assert await _forwarded_fields(monkeypatch, {}) == self.BASE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("fields", "forwarded"), [
        ({"include[]": "emotion"}, [("include[]", "emotion")]),
        ({"include[]": ["emotion", "logprobs"]}, [("include[]", "emotion"), ("include[]", "logprobs")]),
        ({"include": "emotion"}, [("include[]", "emotion")]),
        ({"include[]": "logprobs", "include": "emotion"}, [("include[]", "logprobs"), ("include[]", "emotion")]),
        ({"num_speakers": "2"}, [("num_speakers", "2")]),
        ({"min_speakers": "2"}, [("min_speakers", "2")]),
        ({"max_speakers": "4"}, [("max_speakers", "4")]),
        ({"num_speakers": "0"}, [("num_speakers", "0")]),
        ({"num_speakers": "two"}, [("num_speakers", "two")]),
    ])
    async def test_client_fields_are_sent_as_given(self, monkeypatch, fields, forwarded):
        """The provider checks the values, so a bad one goes through too."""
        received = await _forwarded_fields(monkeypatch, fields)
        assert sorted(received) == sorted(self.BASE + forwarded)
