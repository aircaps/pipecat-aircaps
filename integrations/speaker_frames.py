"""Native final and interim speaker events for the streaming ASR models."""

import asyncio

from loguru import logger
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601


class SpeakerFrames:
    """Forward each diarized utterance and drain native finals on shutdown."""

    async def _finalize(self):
        # Focus finalizes its own utterances. VAD stops must keep the socket open.
        return

    async def stop(self, frame):
        """Drain Focus finals before the Pipecat pipeline ends."""
        if self._is_open():
            self._disconnecting = True
            websocket = self._websocket
            await self._send_json({"type": "finish"})
            try:
                await asyncio.wait_for(self._speaker_finished.wait(), 8)
            except TimeoutError:
                logger.warning(f"{self}: timed out waiting for final speaker segments")
            await websocket.close()
        await super().stop(frame)

    async def _process_message(self, data):
        if data.get("type") == "finished":
            self._speaker_finished.set()
            return
        if data.get("type") != "transcript":
            await super()._process_message(data)
            return
        for utterance in data.get("utterances", []):
            text = utterance.get("text", "").strip()
            if not text:
                continue
            speaker = self._speaker(utterance.get("speaker"))
            args = (text, self._user_id, time_now_iso8601(), Language.EN)
            kwargs = {"result": utterance, "speaker": speaker}
            if utterance.get("is_final"):
                await self.emit_stt_usage_metrics()
                await self.push_frame(TranscriptionFrame(*args, **kwargs, finalized=True))
                await self._handle_transcription(text, True, Language.EN)
            else:
                await self.push_frame(InterimTranscriptionFrame(*args, **kwargs))
