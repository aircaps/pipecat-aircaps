"""Exercise all three installed wheels over one real local socket per model."""

import asyncio
import json

import websockets
from pipecat_aircaps_focus import AirCapsFocusSTTService
from pipecat_aircaps_preview import AirCapsStreamingPreviewSTTService
from pipecat_aircaps_streaming_v1 import AirCapsStreamingV1STTService


async def exercise(service):
    """Check successful and rejected updates with the audio connection open."""
    received = []

    async def server(ws):
        start = json.loads(await ws.recv())
        assert "return_all_speakers" not in start
        assert start["custom_vocabulary"] == [{"text": "soup"}]
        await ws.send(
            json.dumps(
                dict(
                    type="ready",
                    supports_vocabulary_updates=True,
                    diarization=start.get("diarization", False),
                )
            )
        )
        async for message in ws:
            if isinstance(message, bytes):
                received.append(message)
                continue
            update = json.loads(message)
            assert update["type"] == "update_vocabulary"
            terms = update["custom_vocabulary"]
            received.append(terms)
            reject = terms == [{"text": "reject"}]
            await ws.send(
                json.dumps(
                    dict(
                        type="vocabulary_rejected" if reject else "vocabulary_updated",
                        update_id=update["update_id"],
                        effective_from_audio_ms=20,
                    )
                )
            )

    async with websockets.serve(server, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            client = service(api_key="test", settings=service.Settings(keyterms=["soup"]))
            await client._start_session(ws)
            client._websocket = ws

            async def read():
                async for msg in ws:
                    await client._process_message(json.loads(msg))

            reader = asyncio.create_task(read())
            try:
                await ws.send(bytes(640))
                prev = await asyncio.wait_for(
                    client._update_settings(service.Settings(keyterms=["horchata"])), 2
                )
                assert prev == {"keyterms": ["soup"]}
                assert client._settings.keyterms == ["horchata"]
                try:
                    await client.update_keyterms(["reject"])
                except ValueError:
                    assert client._settings.keyterms == ["horchata"]
                else:
                    raise AssertionError("rejection was lost")
                await ws.send(bytes(320))
                ack = await client.update_keyterms([])
                assert ack["effective_from_audio_ms"] == 20 and client._settings.keyterms == []
                assert received == [
                    bytes(640),
                    [{"text": "horchata"}],
                    [{"text": "reject"}],
                    bytes(320),
                    [],
                ]
            finally:
                await ws.close()
                await reader


async def main():
    """Run the same protocol checks on every installed wheel."""
    for service in (
        AirCapsStreamingV1STTService,
        AirCapsFocusSTTService,
        AirCapsStreamingPreviewSTTService,
    ):
        await exercise(service)
        print(service.__name__, "PASS")


if __name__ == "__main__":
    asyncio.run(main())
