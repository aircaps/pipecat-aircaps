"""Private Pipecat integration for target-speaker AirCaps Focus."""

import asyncio
import json
from dataclasses import dataclass, replace
from typing import Literal

from pipecat.utils.types import NOT_GIVEN, NotGiven

from pipecat_aircaps import AirCapsLiveSTTService, AirCapsLiveSTTSettings

from .keyterms import KeytermUpdates
from .speaker_frames import SpeakerFrames

_MODEL = "aircaps-focus-preview"


@dataclass
class FocusSettings(AirCapsLiveSTTSettings):
    """Focus keywords and diarization latency preset."""

    keyterms: list[str] | None | NotGiven = NOT_GIVEN
    latency_mode: Literal["low_latency", "balanced", "high_accuracy"] | NotGiven = NOT_GIVEN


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
        if not 1 <= len(term) <= 80 or "<|" in term or "|>" in term:
            raise ValueError("Each key term must contain 1–80 characters and no model delimiters")
        terms.setdefault(term.casefold(), term)
    if len(terms) > 40:
        raise ValueError("Focus accepts at most 40 key terms")
    return list(terms.values())


class AirCapsFocusSTTService(SpeakerFrames, KeytermUpdates, AirCapsLiveSTTService):
    """Focus preview with native target-speaker interim and final transcripts."""

    Settings = FocusSettings

    def __init__(self, *, settings=None, end_of_turn=False, ttfs_p99_latency=None, **kwargs):
        """Create the model-specific Pipecat service."""
        if end_of_turn:
            raise ValueError("This Focus adapter uses Pipecat turn detection")
        options = self.Settings(model=_MODEL, keyterms=None, latency_mode="high_accuracy")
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
        if settings.latency_mode not in ("low_latency", "balanced", "high_accuracy"):
            raise ValueError("Choose a supported Focus latency mode")
        return replace(settings, keyterms=_keyterms(settings.keyterms))

    _validate_update = _validated

    normalize_terms = staticmethod(_keyterms)

    async def _start_session(self, websocket):
        start = {
            "type": "start",
            "model": _MODEL,
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "channels": 1,
            "language": "en",
            "latency_mode": self._settings.latency_mode,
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
        raise ConnectionError("Focus connection closed before ready")

    async def _process_message(self, data):
        if data.get("type") == "transcript":
            await self._on_transcript(data)
            return
        await super()._process_message(data)

    async def _push_final(self, turn, data, finalized=False):
        await super()._push_final(
            turn, data, finalized=finalized or bool(data and data.get("is_final"))
        )
