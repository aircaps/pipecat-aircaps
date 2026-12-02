# Streaming model wheels for Pipecat

Install the wheel for your model with pip. Each uses Pipecat 1.16.0 and pipecat-aircaps 0.1.1. The account needs access to the chosen model.

| Model | Import | Service | Maximum terms |
| --- | --- | --- | ---: |
| A5S Streaming v1 (English) | pipecat_aircaps_streaming_v1 | AirCapsStreamingV1STTService | 40 |
| Focus (all speaker tracks) | pipecat_aircaps_focus | AirCapsFocusSTTService | 40 |
| Kiosk-1 | pipecat_aircaps_preview | AirCapsStreamingPreviewSTTService | 50 |

Configure the initial list when constructing the service. While its session is open, replace the whole list with the same method on each service.

```python
from pipecat_aircaps_preview import AirCapsStreamingPreviewSTTService as Kiosk

stt = Kiosk(api_key=api_key, settings=Kiosk.Settings(keyterms=["bulgogi"]))
# In the screen-change handler, after the pipeline connects:
ack = await stt.update_keyterms(["horchata", "Jarritos"])
effective_from_ms = ack["effective_from_audio_ms"]
await stt.update_keyterms([])  # clear the list
```

A keyterms-only Pipecat settings update uses the same WebSocket control. Send one update at a time. Success means the server acknowledged the change. The reported time is an audio position in the session, and unfinished utterances may be revised. Unsupported connections and rejected updates raise an exception. The last confirmed list is used on reconnect.

From this repository root, build with `uv build --wheel integrations/focus`, `uv build --wheel integrations/preview`, and `uv build --wheel integrations/streaming_v1`. To run the socket checks, install all three wheels and run `python integrations/tests/check_installed_updates.py`.
