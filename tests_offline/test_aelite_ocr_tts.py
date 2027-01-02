"""Aelite OCR (multipart upload, format sniffing) and TTS (smart buffering, event protocol)."""
from __future__ import annotations

import asyncio
import json
import pathlib

import pytest

from _fakes import FakeWebSocket, error_reply, reply
from slet_sdk.aelite.manifest import AgentManifest, PiperTTSConfig, SileroTTSConfig, STTConfig
from slet_sdk.aelite.schemas.manifest import ConnectionManifest
from slet_sdk.aelite.resources.ocr import OCRResource
from slet_sdk.aelite.schemas.ocr import OCRResponse, VLOCRResponse, VLTask
from slet_sdk.aelite.types import TTSStreamConfig
from slet_sdk.exceptions import SletClientError

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
TIFF_LE = b"II*\x00" + b"\x00" * 16
TIFF_BE = b"MM\x00*" + b"\x00" * 16
BMP = b"BM" + b"\x00" * 16
WEBP = b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 8

OCR_IMAGE = "/ocr/image"


# ======================================================================== OCR


@pytest.mark.parametrize(
    "data, expected",
    [
        (PNG, ("png", "image/png")),
        (JPEG, ("jpg", "image/jpeg")),
        (TIFF_LE, ("tiff", "image/tiff")),
        (TIFF_BE, ("tiff", "image/tiff")),
        (BMP, ("bmp", "image/bmp")),
        (WEBP, ("webp", "image/webp")),
    ],
    ids=["png", "jpeg", "tiff-le", "tiff-be", "bmp", "webp"],
)
def test_detect_format(data, expected):
    assert OCRResource._detect_format(data) == expected


@pytest.mark.parametrize(
    "data, fragment",
    [
        (b"abc", "too short"),
        (b"GIF89a-not-supported", "Unsupported or unrecognized"),
        (b"RIFF\x00\x00\x00\x00WAVE" + b"\x00" * 8, "Unsupported or unrecognized"),
    ],
    ids=["too-short", "gif", "riff-but-not-webp"],
)
def test_detect_format_rejects_unknown_data(data, fragment):
    with pytest.raises(ValueError, match=fragment):
        OCRResource._detect_format(data)


async def test_normalize_image_accepts_bytes_bytearray_and_path(tmp_path: pathlib.Path):
    path = tmp_path / "scan.bin"  # the extension is irrelevant, content decides
    path.write_bytes(PNG)
    for source in (PNG, bytearray(PNG), path):
        files = await OCRResource._normalize_image(source)
        name, stream, mime = files["file"]
        assert (name, mime) == ("image.png", "image/png")
        assert stream.read() == PNG


async def test_normalize_image_rejects_unsupported_sources():
    with pytest.raises(TypeError, match="Unsupported image source type: str"):
        await OCRResource._normalize_image("photo.png")  # type: ignore[arg-type]


VL_ANSWER = {
    "pipeline": "vl",
    "plain_text": "Hello",
    "combined_text": None,
    "parsed": None,
    "spotting": [{"text": "Hello", "bbox": [1, 2, 3, 4], "polygon": [[1, 2], [3, 2], [3, 4], [1, 4]]}],
}


async def test_extract_text_sends_multipart_with_defaults(client, server):
    server.on("POST", OCR_IMAGE, reply(VL_ANSWER))

    result = await client.aelite.ocr.extract_text(PNG)

    assert isinstance(result, VLOCRResponse) and result.plain_text == "Hello"
    assert result.spotting[0].bbox == [1, 2, 3, 4]
    req = server.requests[0]
    assert req.headers["content-type"].startswith("multipart/form-data")
    parts = req.multipart()
    assert parts["pipeline"].body == b"vl"
    assert parts["combine_line_breaks"].body == b"false"
    assert "task" not in parts
    assert (parts["file"].filename, parts["file"].content_type) == ("image.png", "image/png")
    assert parts["file"].body == PNG


async def test_extract_text_options(client, server):
    server.on("POST", OCR_IMAGE, reply(VL_ANSWER))
    await client.aelite.ocr.extract_text(JPEG, combine_line_breaks=True, task="table")
    parts = server.requests[0].multipart()
    assert parts["combine_line_breaks"].body == b"true"
    assert parts["task"].body == b"table"
    assert parts["file"].filename == "image.jpg"


async def test_extract_text_rejects_unknown_task_before_sending(client, server):
    with pytest.raises(ValueError):
        await client.aelite.ocr.extract_text(PNG, task="handwriting")  # type: ignore[arg-type]
    assert server.requests == []


async def test_bad_image_never_reaches_the_server(client, server):
    with pytest.raises(ValueError):
        await client.aelite.ocr.extract_text(b"definitely not an image")
    with pytest.raises(TypeError):
        await client.aelite.ocr.extract_blocks(123)  # type: ignore[arg-type]
    assert server.requests == []


async def test_extract_spotting_uses_the_spotting_task(client, server):
    server.on("POST", OCR_IMAGE, reply(VL_ANSWER))
    await client.aelite.ocr.extract_spotting(PNG, combine_line_breaks=True)
    parts = server.requests[0].multipart()
    assert parts["task"].body == VLTask.spotting.value.encode()
    assert parts["combine_line_breaks"].body == b"true"


async def test_extract_blocks_uses_classic_pipeline(client, server):
    server.on(
        "POST",
        OCR_IMAGE,
        reply(
            {
                "pipeline": "classic",
                "blocks": [{"text": "A", "confidence": 0.93, "bbox": [0, 0, 5, 5]}],
                "plain_text": "A",
            }
        ),
    )
    result = await client.aelite.ocr.extract_blocks(WEBP)
    assert isinstance(result, OCRResponse)
    assert result.blocks[0].confidence == pytest.approx(0.93)
    parts = server.requests[0].multipart()
    assert parts["pipeline"].body == b"classic" and "task" not in parts


async def test_extract_blocks_validates_confidence_range(client, server):
    server.on(
        "POST",
        OCR_IMAGE,
        reply(
            {
                "pipeline": "classic",
                "blocks": [{"text": "A", "confidence": 1.7, "bbox": [0, 0, 1, 1]}],
                "plain_text": "A",
            }
        ),
    )
    with pytest.raises(SletClientError) as exc:
        await client.aelite.ocr.extract_blocks(PNG)
    assert exc.value.message == "Response does not match schema"


async def test_ocr_server_error_is_mapped(client, server):
    server.on("POST", OCR_IMAGE, error_reply(413, "payload_too_large", "too big"))
    with pytest.raises(SletClientError) as exc:
        await client.aelite.ocr.extract_text(PNG)
    assert (exc.value.status, exc.value.message) == (413, "too big")


# ======================================================================== TTS


async def texts(*parts: str):
    for p in parts:
        yield p


def tts_server(*, audio: tuple[bytes, ...] = (b"\x01\x02",), config=(22050, 2, 1)):
    """Responder: answers the session-config frame with ``config`` and the
    final text frame (``last``) with audio + ``done``."""

    def responder(payload: dict, sock: FakeWebSocket) -> None:
        if "engine" in payload:
            sock.push(
                {
                    "event": "config",
                    "sample_rate": config[0],
                    "sample_width": config[1],
                    "channels": config[2],
                }
            )
        elif payload.get("last"):
            for chunk in audio:
                sock.push(chunk)
            sock.push({"event": "done"})

    return responder


async def run_tts(client, ws, source, responder=None, **kwargs):
    sock = FakeWebSocket(responder or tts_server())
    ws.plan(sock)
    items = [i async for i in client.aelite.tts.stream_tts(source, **kwargs)]
    return sock, items


async def test_tts_yields_config_then_audio_and_connects_with_auth(client, ws):
    sock, items = await run_tts(client, ws, texts("Hello."))

    assert items == [TTSStreamConfig(22050, 2, 1), b"\x01\x02"]
    call = ws.connect_calls[0]
    assert call.url == "ws://slet.test/aelite/v1/tts/ws"
    assert call.headers["Authorization"] == f"Bearer {client.access_token}"
    assert call.kwargs["max_size"] is None
    assert sock.closed  # the context manager closed it


async def test_tts_first_frame_is_the_session_config(client, ws):
    sock, _ = await run_tts(client, ws, texts("Hi."))
    assert sock.sent_json[0] == {"engine": "piper"}

    sock, _ = await run_tts(
        client, ws, texts("Hi."), tts_config=SileroTTSConfig(speaker="xenia", speed="fast")
    )
    first = sock.sent_json[0]
    assert first["engine"] == "silero" and first["speaker"] == "xenia" and first["speed"] == "fast"
    assert "sample_rate" not in first  # None values are dropped


async def test_smart_buffering_splits_on_sentence_ends(client, ws):
    sock, _ = await run_tts(client, ws, texts("Hello wor", "ld. How are ", "you? Fine"))
    assert sock.sent_json[1:] == [
        {"text": "Hello world. "},
        {"text": "How are you? "},
        {"text": "Fine", "last": True},
    ]


async def test_smart_buffering_splits_on_newlines(client, ws):
    sock, _ = await run_tts(client, ws, texts("line one\nline two"))
    assert sock.sent_json[1:] == [{"text": "line one\n"}, {"text": "line two", "last": True}]


async def test_smart_buffering_flushes_long_text_without_punctuation(client, ws):
    sock, _ = await run_tts(
        client, ws, texts("aaaa bbbb cccc dddd"), smart_buffer_max_chunk_size=10
    )
    assert sock.sent_json[1:] == [{"text": "aaaa bbbb cccc"}, {"text": " dddd", "last": True}]


async def test_smart_buffering_flushes_a_single_long_word_whole(client, ws):
    sock, _ = await run_tts(client, ws, texts("x" * 30), smart_buffer_max_chunk_size=10)
    assert sock.sent_json[1:] == [{"text": "x" * 30}, {"text": "", "last": True}]


async def test_passthrough_sends_chunks_unchanged_and_skips_empty_ones(client, ws):
    sock, _ = await run_tts(client, ws, texts("one", "", "two. three"), smart_buffering=False)
    assert sock.sent_json[1:] == [{"text": "one"}, {"text": "two. three"}, {"last": True}]


async def test_ssml_requires_smart_buffering_to_be_off(client, ws):
    cfg = SileroTTSConfig(ssml=True)
    with pytest.raises(ValueError, match="smart_buffering must be disabled"):
        async for _ in client.aelite.tts.stream_tts(texts("<speak/>"), cfg):
            pass
    assert ws.connect_calls == []

    sock, _ = await run_tts(client, ws, texts("<speak/>"), tts_config=cfg, smart_buffering=False)
    assert sock.sent_json[0]["ssml"] is True


async def test_unchanged_config_event_is_reported_only_once(client, ws):
    def responder(payload, sock):
        if "engine" in payload:
            cfg = {"event": "config", "sample_rate": 16000, "sample_width": 2, "channels": 1}
            sock.push(cfg)
            sock.push(b"a")
            sock.push(cfg)  # identical -> no second TTSStreamConfig
            sock.push(b"b")
            sock.push({**cfg, "sample_rate": 24000})  # changed -> reported
            sock.push(b"c")
            sock.push({"event": "done"})

    _, items = await run_tts(client, ws, texts("x"), responder, smart_buffering=False)
    assert items == [
        TTSStreamConfig(16000, 2, 1),
        b"a",
        b"b",
        TTSStreamConfig(24000, 2, 1),
        b"c",
    ]


async def test_progress_events_are_ignored(client, ws):
    def responder(payload, sock):
        if "engine" in payload:
            sock.push({"event": "config", "sample_rate": 1, "sample_width": 2, "channels": 1})
            sock.push({"event": "synthesis_start", "index": 0})
            sock.push(b"audio")
            sock.push({"event": "synthesis_end", "index": 0})
            sock.push({"event": "something_new"})
            sock.push({"event": "done"})

    _, items = await run_tts(client, ws, texts("x"), responder, smart_buffering=False)
    assert items == [TTSStreamConfig(1, 2, 1), b"audio"]


async def test_server_error_event_raises(client, ws, logger):
    def responder(payload, sock):
        if "engine" in payload:
            sock.push({"event": "error", "message": "model exploded"})

    with pytest.raises(RuntimeError, match="TTS Server Error: model exploded"):
        await run_tts(client, ws, texts("x"), responder)
    assert logger.has("error", "model exploded")


async def test_audio_before_config_raises(client, ws):
    def responder(payload, sock):
        if "engine" in payload:
            sock.push(b"raw audio too early")

    with pytest.raises(RuntimeError, match="before a 'config' event"):
        await run_tts(client, ws, texts("x"), responder)


async def test_connection_closed_by_server_ends_the_stream(client, ws, logger):
    def responder(payload, sock):
        if "engine" in payload:
            sock.push({"event": "config", "sample_rate": 1, "sample_width": 2, "channels": 1})
            sock.push(b"partial")
            sock.drop()

    _, items = await run_tts(client, ws, texts("x"), responder, smart_buffering=False)
    assert items == [TTSStreamConfig(1, 2, 1), b"partial"]
    assert logger.has("warning", "closed by server")


async def test_abandoning_the_stream_stops_the_sender(client, ws):
    produced: list[str] = []

    async def endless():
        i = 0
        while True:
            produced.append(str(i))
            yield f"word{i} "
            i += 1
            await asyncio.sleep(0.005)

    def responder(payload, sock):
        if "engine" in payload:
            sock.push({"event": "config", "sample_rate": 1, "sample_width": 2, "channels": 1})

    sock = FakeWebSocket(responder)
    ws.plan(sock)
    gen = client.aelite.tts.stream_tts(endless(), smart_buffering=False)
    assert await gen.__anext__() == TTSStreamConfig(1, 2, 1)
    await asyncio.wait_for(gen.aclose(), timeout=2)

    count = len(produced)
    await asyncio.sleep(0.05)
    assert len(produced) <= count + 1  # sender cancelled, no further consumption
    assert sock.closed


# ======================================================================== STT

STT = "/stt/transcribe"


async def test_transcribe_sends_the_audio_as_the_body(client, server):
    server.on("POST", STT, reply({"text": "Привет.", "duration_ms": 1000, "asr_ms": 5}))

    result = await client.aelite.stt.transcribe(b"\x01\x00" * 100, head="raw")

    assert result.text == "Привет."
    req = server.requests[0]
    assert req.headers["content-type"] == "application/octet-stream"
    assert req.headers["authorization"].startswith("Bearer ")
    assert req.query == {"sample_rate": ["16000"], "head": ["raw"]}
    assert req.content == b"\x01\x00" * 100


def stt_server(payload: dict, socket: FakeWebSocket) -> None:
    """Answers every utterance with the number of bytes it got."""
    if payload["type"] == "end":
        size = 0
        for item in socket.sent:
            if isinstance(item, bytes):
                size += len(item)
            elif json.loads(item)["type"] == "start":
                size = 0
        socket.push({"type": "final", "id": payload["id"], "text": str(size)})


async def test_stt_session_reuses_one_connection(client, ws):
    ws.default_responder = stt_server
    async with client.aelite.stt.session() as session:
        for utterance in (1, 2):
            await session.start(utterance)
            await session.send(utterance, b"\x00" * 100)
            await session.send(utterance, b"\x00" * 60)
            assert await session.finish(utterance) == "160"
    assert len(ws.connect_calls) == 1
    assert ws.connect_calls[0].url.endswith("/stt/transcribe/ws")


async def test_stt_session_sends_the_utterance_again_after_a_lost_connection(client, ws):
    ws.default_responder = stt_server
    async with client.aelite.stt.session() as session:
        await session.start(1)
        await session.send(1, b"\x00" * 100)
        ws.sockets[0].drop()
        await asyncio.sleep(0.01)
        await session.send(1, b"\x00" * 60)
        assert await session.finish(1) == "160"
    assert len(ws.connect_calls) == 2


async def test_stt_session_resends_an_utterance_interrupted_by_a_retry(client, ws):
    """The server collects one utterance at a time."""
    ws.default_responder = stt_server
    async with client.aelite.stt.session() as session:
        await session.start(1)
        await session.send(1, b"\x00" * 100)
        await session.start(2)
        await session.send(2, b"\x00" * 60)
        assert await session.finish(1) == "100"
        await session.send(2, b"\x00" * 40)
        assert await session.finish(2) == "100"


async def test_stt_session_reports_a_server_error(client, ws):
    def failing(payload, socket):
        if payload["type"] == "end":
            socket.push({"type": "error", "id": payload["id"], "message": "boom"})

    ws.default_responder = failing
    async with client.aelite.stt.session() as session:
        await session.start(1)
        with pytest.raises(RuntimeError, match="boom"):
            await session.finish(1)


def test_stt_component_reaches_clients_that_cannot_read_the_manifest():
    manifest = AgentManifest(
        id="voice",
        models=[{"base_url": "http://llm", "model": "m", "api_key": "k"}],
        components={"stt": {"mode": "server", "wake_words": ["ассистент"]}},
    )
    minimal = ConnectionManifest.from_manifest(manifest)
    assert minimal.components.stt.wake_words == ["ассистент"]
    assert minimal.components.stt.vad_threshold is None


def test_stt_config_rejects_values_out_of_range():
    with pytest.raises(ValueError):
        STTConfig(vad_threshold=1.5)
