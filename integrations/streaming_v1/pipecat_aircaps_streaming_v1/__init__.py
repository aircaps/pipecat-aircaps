"""Private Pipecat integration for all-speaker AirCaps Streaming v1."""

import asyncio
import json
from dataclasses import dataclass, replace
from urllib.parse import urlsplit, urlunsplit

from pipecat.utils.types import NOT_GIVEN, NotGiven

from pipecat_aircaps import AirCapsLiveSTTService, AirCapsLiveSTTSettings

from .keyterms import KeytermUpdates
from .speaker_frames import SpeakerFrames

_MODEL = "a5s-streaming-v1"


@dataclass
class StreamingV1Settings(AirCapsLiveSTTSettings):
    """Streaming v1 keywords."""

    keyterms: list[str] | None | NotGiven = NOT_GIVEN


def _keyterms(value):
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("keyterms must be a list of phrases")
    terms = {}
    for term in value:
        if not isinstance(term, str):
            raise ValueError("Each key term must be text")
        term = " ".join(term.split())
        if not 1 <= len(term) <= 100 or "<|" in term or "|>" in term:
            raise ValueError("Each key term must contain 1–100 characters and no model delimiters")
        terms.setdefault(term.casefold(), term)
    if len(terms) > 40:
        raise ValueError("Streaming v1 accepts at most 40 key terms")
    return list(terms.values())


class AirCapsStreamingV1STTService(SpeakerFrames, KeytermUpdates, AirCapsLiveSTTService):
    """A5S Streaming v1 with a Pipecat frame for each diarized utterance."""

    Settings = StreamingV1Settings

    def __init__(self, *, settings=None, end_of_turn=False, ttfs_p99_latency=None, **kwargs):
        """Create the model-specific Pipecat service."""
        if end_of_turn:
            raise ValueError("Streaming v1 all-speaker mode uses Pipecat turn detection")
        options = self.Settings(model=_MODEL, keyterms=None)
        if settings is not None:
            options.apply_update(settings)
        super().__init__(
            settings=self._validated(options),
            end_of_turn=False,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._speaker_finished = asyncio.Event()

    @staticmethod
    def _validated(settings):
        if settings.model != _MODEL:
            raise ValueError(f"This service uses {_MODEL}")
        return replace(settings, keyterms=_keyterms(settings.keyterms))

    _validate_update = _validated

    normalize_terms = staticmethod(_keyterms)

    async def _websocket_url(self):
        url = urlsplit(self._base_url)
        return urlunsplit(
            (
                "wss" if url.scheme == "https" else "ws",
                url.netloc,
                url.path.rstrip("/") + "/v1/realtime",
                "",
                "",
            )
        )

    async def _start_session(self, websocket):
        start = {
            "type": "start",
            "model": _MODEL,
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "channels": 1,
            "language": "en",
            "diarization": True,
        }
        if self._settings.keyterms:
            start.update(
                custom_vocabulary_enabled=True,
                custom_vocabulary=[{"text": term} for term in self._settings.keyterms],
            )
        await websocket.send(json.dumps(start))
        async with asyncio.timeout(15):
            async for message in websocket:
                data = json.loads(message)
                if data.get("type") == "ready":
                    self._updates_supported = data.get("supports_vocabulary_updates") is True
                    self._speaker_finished.clear()
                    self._speakers.clear()
                    return
                if data.get("type") == "error":
                    raise ConnectionError(f"{data.get('code')}: {data.get('message')}")
        raise ConnectionError("Streaming v1 connection closed before ready")
