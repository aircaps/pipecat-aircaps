"""Private Pipecat integration for AirCaps Streaming Preview."""

import asyncio
import json
from dataclasses import dataclass, replace
from typing import Literal

from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

from pipecat_aircaps import AirCapsLiveSTTService, AirCapsLiveSTTSettings

from .keyterms import KeytermUpdates

_MODEL = "aircaps-streaming-preview"
_END_OF_TURN_OVERRIDES = (
    "end_of_turn_threshold",
    "min_turn_silence_ms",
    "max_turn_silence_ms",
    "vad_threshold",
)


@dataclass
class PreviewSettings(AirCapsLiveSTTSettings):
    """Kiosk keyword phrases and optional finalization delay."""

    keyterms: list[str] | None | NotGiven = NOT_GIVEN
    final_delay_ms: Literal[0, 1000] | None | NotGiven = NOT_GIVEN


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
    if len(terms) > 50:
        raise ValueError("Kiosk accepts at most 50 key terms")
    return list(terms.values())


class AirCapsStreamingPreviewSTTService(KeytermUpdates, AirCapsLiveSTTService):
    """Square Kiosk‑1 with Pipecat VAD or model-detected turn ends."""

    Settings = PreviewSettings

    def __init__(self, *, settings=None, end_of_turn=False, ttfs_p99_latency=None, **kwargs):
        """Create the model-specific Pipecat service."""
        options = self.Settings(model=_MODEL, keyterms=None, final_delay_ms=None)
        if settings is not None:
            options.apply_update(settings)
        options = self._validated(options, end_of_turn)
        super().__init__(
            settings=options,
            end_of_turn=end_of_turn,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._register_event_handler("on_end_of_turn_candidate")

    @staticmethod
    def _validated(settings, end_of_turn):
        if settings.model != _MODEL:
            raise ValueError(f"This service uses {_MODEL}")
        delay = settings.final_delay_ms
        if delay is not None and (
            type(delay) is not int or delay not in (0, 1000) or not end_of_turn
        ):
            raise ValueError("final_delay_ms must be 0 or 1000 with end_of_turn=True")
        return replace(settings, keyterms=_keyterms(settings.keyterms))

    def _validate_update(self, settings):
        return self._validated(settings, self._end_of_turn)

    normalize_terms = staticmethod(_keyterms)

    async def _start_session(self, websocket):
        start = {
            "type": "start",
            "model": _MODEL,
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "channels": 1,
            "language": "en",
            "end_of_turn": self._end_of_turn,
        }
        if self._end_of_turn:
            start["end_of_turn_mode"] = self._settings.end_of_turn_mode
            for name in (*_END_OF_TURN_OVERRIDES, "final_delay_ms"):
                value = getattr(self._settings, name)
                if is_given(value) and value is not None:
                    start[name] = value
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
                    return
                if data.get("type") == "error":
                    raise ConnectionError(f"{data.get('code')}: {data.get('message')}")
        raise ConnectionError("Kiosk connection closed before ready")

    async def _process_message(self, data):
        if data.get("type") == "eou_candidate":
            await self._call_event_handler("on_end_of_turn_candidate", data)
            return
        await super()._process_message(data)
