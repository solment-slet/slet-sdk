"""
Speech recognition on the server (GigaAM).

Audio is 16-bit little-endian mono PCM; ``transcribe`` and ``transcribe_stream``
also take WAV files of any sample rate.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Any, AsyncGenerator, AsyncIterator, Literal, Union

import httpx
from websockets.exceptions import ConnectionClosed, WebSocketException

from slet_sdk.core.mixins import BaseResource
from slet_sdk.aelite.schemas.stt import STTEvent, Transcription
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas.errors import NetworkError

AudioSource = Union[bytes, bytearray, pathlib.Path]
Head = Literal["e2e", "raw"]

SAMPLE_RATE = 16_000
#: Largest binary WebSocket message: one second.
_FRAME_BYTES = SAMPLE_RATE * 2


def _params(**values: Any) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _frames(pcm: bytes):
    for start in range(0, len(pcm), _FRAME_BYTES):
        yield pcm[start : start + _FRAME_BYTES]


class STTResource(BaseResource):
    async def transcribe(
        self,
        audio: AudioSource,
        *,
        sample_rate: int = SAMPLE_RATE,
        head: Head | None = None,
    ) -> Transcription:
        """
        The text of a whole recording.

        Args:
            audio: A WAV file or raw PCM, as bytes or a path.
            sample_rate: Of raw PCM; a WAV file carries its own.
            head: ``"e2e"`` gives punctuation and normalized text, ``"raw"``
                plain words. None: the server default.
        """
        return await self._request(
            "POST",
            "/transcribe",
            schema=Transcription,
            content=await self._read(audio),
            params=_params(sample_rate=sample_rate, head=head),
            headers={"Content-Type": "application/octet-stream"},
        )

    async def transcribe_stream(
        self,
        audio: AudioSource,
        *,
        sample_rate: int = SAMPLE_RATE,
        head: Head | None = None,
    ) -> AsyncGenerator[STTEvent, None]:
        """
        Like ``transcribe`` for long recordings: the text arrives while the
        server works through the audio. Yields a ``segment`` event for every
        part (about 20 seconds at most), then ``final`` with the whole text.

        Raises:
            SletClientError: The request was rejected or the network failed.
            RuntimeError: Recognition failed on the server.
        """
        url = f"{self._route_prefix}/transcribe/stream"
        content = await self._read(audio)
        for attempt in range(2):
            token = await self._get_access_token()
            try:
                async with self._client._client.stream(
                    "POST",
                    url,
                    content=content,
                    params=_params(sample_rate=sample_rate, head=head),
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/octet-stream",
                    },
                ) as response:
                    if response.status_code == 401 and attempt == 0 and self._refresh_token:
                        await self._client.refresh_if_stale(token)
                        continue
                    if not response.is_success:
                        await response.aread()
                        raise SletClientError(self._client._build_error(response))
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event = STTEvent.model_validate_json(line)
                        if event.type == "error":
                            raise RuntimeError(f"STT server error: {event.message}")
                        yield event
                        if event.type == "final":
                            return
                    raise RuntimeError("The STT server ended the answer too early")
            except httpx.TransportError as e:
                raise SletClientError(NetworkError(message=str(e))) from e

    async def stream(
        self,
        audio: AsyncIterator[bytes],
        *,
        head: Head | None = None,
        partial_ms: int = 500,
        segment_silence_ms: int = 700,
    ) -> AsyncGenerator[STTEvent, None]:
        """
        Live recognition: audio goes in as it is recorded, text comes out.

        Args:
            audio: Chunks of 16 kHz PCM, e.g. 100 ms each. Its end ends the text.
            partial_ms: How much new audio between two ``partial`` events, the
                current guess for the part being spoken. 0: no partials.
            segment_silence_ms: A pause of this length finishes a part
                (``segment`` event). 0: only the length limit of the model does.

        Yields:
            ``partial`` and ``segment`` events, then one ``final``.

        Raises:
            RuntimeError: The server reported an error.
            ConnectionError: The connection was lost before the final text.
        """
        ws = await self._connect_ws(f"{self.base_ws_url}/transcribe/ws", max_size=None)
        async with ws:
            await ws.send(json.dumps(_params(
                type="start",
                id=1,
                head=head,
                partial_ms=partial_ms,
                segment_silence_ms=segment_silence_ms,
            )))

            async def send() -> None:
                try:
                    async for chunk in audio:
                        for frame in _frames(chunk):
                            await ws.send(frame)
                    await ws.send(json.dumps({"type": "end", "id": 1}))
                except ConnectionClosed:
                    pass  # reported by the receiving side
                except BaseException:
                    await ws.close()
                    raise

            sender = asyncio.create_task(send())
            try:
                while True:
                    try:
                        event = STTEvent.model_validate_json(await ws.recv())
                    except ConnectionClosed as e:
                        if sender.done() and sender.exception():
                            raise sender.exception() from None
                        raise ConnectionError("STT connection lost") from e
                    if event.type == "error":
                        raise RuntimeError(f"STT server error: {event.message}")
                    yield event
                    if event.type == "final":
                        return
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    def session(self, *, head: Head | None = None) -> STTSession:
        """
        One connection for many short utterances, as in a voice dialogue: no
        handshake per utterance, and a lost connection is repaired by sending
        the utterance again.

            async with client.aelite.stt.session() as stt:
                await stt.start(1)
                await stt.send(1, pcm)
                text = await stt.finish(1)
        """
        return STTSession(self, head)

    @staticmethod
    async def _read(audio: AudioSource) -> bytes:
        if isinstance(audio, pathlib.Path):
            audio = await asyncio.to_thread(audio.read_bytes)
        if not isinstance(audio, (bytes, bytearray)):
            raise TypeError(
                f"Unsupported audio source type: {type(audio).__name__}. "
                "Expected bytes, bytearray, or pathlib.Path."
            )
        return bytes(audio)


class _Utterance:
    def __init__(self) -> None:
        self.audio = bytearray()
        #: The connection that has all of ``audio``.
        self.connection: Any = None
        #: An upload failed: ``finish`` tries again, ``send`` only collects.
        self.failed = False


class STTSession:
    """
    Utterances are spoken one after another: ``start``, ``send``..., then
    ``finish`` or ``cancel``. A ``finish`` may still be awaited while the next
    utterance is being sent.
    """

    def __init__(self, resource: STTResource, head: Head | None) -> None:
        self._resource = resource
        self._head = head
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._utterances: dict[int, _Utterance] = {}
        self._answers: dict[int, asyncio.Future] = {}
        #: The utterance the server is collecting now.
        self._open: int | None = None
        self._closing: set[asyncio.Task] = set()

    async def __aenter__(self) -> STTSession:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        """Connects ahead of time, so that the first utterance does not wait."""
        async with self._lock:
            await self._connection()

    async def start(self, utterance: int) -> None:
        self._utterances[utterance] = _Utterance()
        await self._try_upload(utterance, b"")

    async def send(self, utterance: int, pcm: bytes) -> None:
        """16 kHz PCM. Network failures are reported by ``finish``."""
        state = self._utterances[utterance]
        state.audio += pcm
        await self._try_upload(utterance, pcm)

    async def finish(self, utterance: int) -> str:
        """
        The text of the utterance.

        Raises:
            RuntimeError: Recognition failed on the server.
            ConnectionError, OSError, websockets errors: The server could not be
                reached, also on the second attempt.
        """
        try:
            for attempt in range(2):
                answer = asyncio.get_running_loop().create_future()
                try:
                    async with self._lock:
                        ws = await self._upload(utterance, b"")
                        self._answers[utterance] = answer
                        await ws.send(json.dumps({"type": "end", "id": utterance}))
                        self._open = None
                    event: STTEvent = await answer
                except (ConnectionClosed, ConnectionError, OSError):
                    self._drop(self._ws)
                    if attempt:
                        raise
                    continue
                except asyncio.CancelledError:
                    # Given up on the answer: the connection may be dead.
                    if utterance in self._answers:
                        self._drop(self._ws)
                    raise
                if event.type == "error":
                    raise RuntimeError(f"STT server error: {event.message}")
                return event.text
            raise AssertionError("unreachable")
        finally:
            self._answers.pop(utterance, None)
            self._utterances.pop(utterance, None)

    async def cancel(self, utterance: int) -> None:
        self._utterances.pop(utterance, None)
        async with self._lock:
            if self._open == utterance and self._ws is not None:
                self._open = None
                try:
                    await self._ws.send(json.dumps({"type": "cancel", "id": utterance}))
                except (ConnectionClosed, OSError):
                    self._drop(self._ws)

    async def close(self) -> None:
        self._drop(self._ws)
        await asyncio.gather(*self._closing, return_exceptions=True)

    async def _connection(self) -> Any:
        if self._ws is None:
            ws = await self._resource._connect_ws(
                f"{self._resource.base_ws_url}/transcribe/ws", max_size=None
            )
            self._ws, self._open = ws, None
            self._reader = asyncio.create_task(self._read_answers(ws))
        return self._ws

    async def _upload(self, utterance: int, new: bytes) -> Any:
        """
        Brings the server up to date with the utterance: only the new audio, or
        everything after a reconnect or another utterance in between. Needs the lock.
        """
        state = self._utterances[utterance]
        ws = await self._connection()
        if state.connection is not ws or self._open != utterance:
            await ws.send(json.dumps(_params(type="start", id=utterance, head=self._head)))
            self._open, state.connection = utterance, ws
            new = bytes(state.audio)
        for frame in _frames(new):
            await ws.send(frame)
        return ws

    async def _try_upload(self, utterance: int, new: bytes) -> None:
        async with self._lock:
            state = self._utterances.get(utterance)
            if state is None or state.failed:
                return
            try:
                await self._upload(utterance, new)
            except (WebSocketException, OSError, SletClientError) as e:
                self._resource.logger.warning(f"STT upload failed, will retry: {e}")
                # Not with every piece: a slow connection attempt would pile up.
                state.failed = True
                self._drop(self._ws)

    async def _read_answers(self, ws: Any) -> None:
        try:
            async for message in ws:
                event = STTEvent.model_validate_json(message)
                if event.type not in ("final", "error"):
                    continue
                answer = self._answers.pop(event.id, None)
                if answer and not answer.done():
                    answer.set_result(event)
        except ConnectionClosed:
            pass
        except Exception:
            self._resource.logger.exception("STT connection failed")
        finally:
            self._drop(ws)

    def _drop(self, ws: Any) -> None:
        """Forgets a broken connection; whoever waits on it will retry."""
        if ws is None or ws is not self._ws:
            return
        self._ws, self._open = None, None
        for answer in self._answers.values():
            if not answer.done():
                answer.set_exception(ConnectionError("STT connection lost"))
        self._answers.clear()
        task = asyncio.create_task(ws.close())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
