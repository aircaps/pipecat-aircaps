"""Acknowledged, session-local keyterm replacement for AirCaps Pipecat services."""

import asyncio
import json
from dataclasses import fields, replace
from uuid import uuid4

from pipecat.utils.types import NOT_GIVEN, is_given


class KeytermUpdates:
    """Share acknowledged keyterm updates across model-specific services."""

    def __init__(self, **kwargs):
        """Initialize connection-local control state."""
        self._updates_supported = False
        self._pending_terms = None
        super().__init__(**kwargs)

    async def update_keyterms(self, terms):
        """Replace all terms on this socket. An empty list clears biasing."""
        terms = self.normalize_terms(terms) or []
        if not self._is_open() or not self._updates_supported:
            raise RuntimeError("This connection does not advertise vocabulary updates")
        if self._pending_terms:
            raise RuntimeError("Another vocabulary update is awaiting confirmation")
        uid = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending_terms = (uid, terms, future)
        websocket = self._websocket
        try:
            await websocket.send(
                json.dumps(
                    dict(
                        type="update_vocabulary",
                        update_id=uid,
                        custom_vocabulary=[{"text": t} for t in terms],
                    )
                )
            )
            return await asyncio.wait_for(future, 30)
        except (TimeoutError, asyncio.CancelledError):
            # Its application is ambiguous. Reconnect with the last confirmed list.
            await websocket.close()
            raise
        finally:
            self._pending_terms = None

    async def _update_settings(self, delta):
        candidate = replace(self._settings)
        candidate.apply_update(delta)
        validated = self._validate_update(candidate)
        if is_given(getattr(delta, "keyterms", NOT_GIVEN)):
            delta = replace(delta, keyterms=validated.keyterms)
        changed = [
            f.name
            for f in fields(delta)
            if is_given(getattr(delta, f.name))
            and getattr(delta, f.name) != getattr(self._settings, f.name)
        ]
        if changed == ["keyterms"] and self._is_open():
            previous = self._settings.keyterms
            await self.update_keyterms(delta.keyterms)
            return {"keyterms": previous}
        return await super()._update_settings(delta)

    async def _process_message(self, data):
        if data.get("type") in ("vocabulary_updated", "vocabulary_rejected"):
            pending = self._pending_terms
            if pending and data.get("update_id") == pending[0] and not pending[2].done():
                if data["type"] == "vocabulary_updated":
                    self._settings.keyterms = pending[1]
                    pending[2].set_result(data)
                else:
                    pending[2].set_exception(ValueError(data.get("message", "Vocabulary rejected")))
            return
        await super()._process_message(data)

    async def _receive_messages(self):
        try:
            await super()._receive_messages()
        finally:
            pending = self._pending_terms
            if pending and not pending[2].done():
                pending[2].set_exception(
                    ConnectionError("Disconnected before vocabulary confirmation")
                )
