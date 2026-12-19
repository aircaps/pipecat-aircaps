# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.2] - 2026-12-19

### Fixed

- Setting `background_suppression=True` now sends `true` to Live-1, including after reconnects.
  Earlier releases omitted this value. Explicit `False` still sends `false`.

### Changed

- Leaving suppression unset or setting it to `None` inherits the [Live-1 default](https://aircaps.ai/docs/changelog), now off.
- Endpoint discovery and WebSocket connections identify the Pipecat integration and its installed version.

## [0.2.1] - 2026-12-08

### Fixed

- A settings update no longer loses words: before the new session opens, the old one transcribes all the audio it
  has heard (every `finalize` sent on it gets its final, waited for up to 1 s). Before, words it had heard but not yet
  transcribed were lost.
- Transcripts keep the language of the session they come from: after an update, words from the old session are no
  longer labelled with the new language.
- The endpoint lookup and the start message always name the same language, even when settings change while the
  session connects.

## [0.2.0] - 2026-12-08

### Added

- Languages: `Settings.language` now reaches AirCaps Live 1. English (the default), Spanish, French, German,
  Portuguese, Hindi, Japanese, Korean and Chinese; regional variants map to their language; `None` or `"auto"`
  detects the language, including code-switching. The endpoint lookup names the same language as the session, so the
  session reaches the engine for it.
- `Settings.keyterms` (up to 60, each up to 100 characters), `Settings.smart_format` (experimental, English only) and
  `Settings.background_suppression` (on by default).
- Each `TranscriptionFrame` carries its language: the session's, or with detection the final's dominant language
  (from its `token_languages`, which stay available in `frame.result`).

### Changed

- Settings the API would refuse (an unsupported language, too many or invalid key terms, `smart_format` outside
  English) raise `ValueError` at construction; a refused settings update is reported and the session keeps its
  settings.
- The closing punctuation of the previous turn is also recognised in Japanese, Chinese and Hindi text.

## [0.1.2] - 2026-12-07

### Fixed

- Skip leading all-zero PCM frames buffered while the service starts, preventing a startup-silence burst from
  exceeding the real-time API limit. The first frame containing nonzero audio and every later frame, including
  silence needed for finalization and turn detection, are forwarded unchanged. This works directly from the
  package, including in Pipecat's STT benchmark, without a benchmark-specific subclass.

## [0.1.1] - 2026-11-20

### Changed

- The company is named AirCaps AI in the README, docstrings, log and error messages, and the package metadata.
  No change in behavior.

## [0.1.0] - 2026-11-19

### Added

- `AirCapsLiveSTTService`: streaming speech-to-text with AirCaps Live 1 (`aircaps-live-1`). Interim transcripts while
  the user speaks; a final transcript per turn, asked for when VAD reports the end of speech; endpoint lookup before
  each connection; automatic reconnection; keepalive pings while no audio is sent.
- `end_of_turn=True`: the model detects the end of each turn. The service pushes
  `ProposedUserStartedSpeakingFrame` / `ProposedUserStoppedSpeakingFrame` around each turn's final transcript and
  recommends `ExternalUserTurnStrategies`. A new turn's first transcript waits (up to 0.5 s) until Pipecat has started
  the turn. `end_of_turn_mode` setting (`min_latency`, `balanced`, `max_accuracy`), and `end_of_turn_threshold`,
  `min_turn_silence_ms`, `max_turn_silence_ms`, `vad_threshold` to override single values of the mode.
- Words VAD did not hear are finalized one second after the last new words, so the user turn they started ends.
- Text that is only punctuation is never pushed; punctuation that closes the previous turn is not repeated at the
  start of the next one.
- Foundational example `examples/voice-agent.py`.
- Tests against a local fake of the AirCaps API.

Tested with Pipecat v1.16.0.

[Unreleased]: https://github.com/aircaps/pipecat-aircaps/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/aircaps/pipecat-aircaps/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/aircaps/pipecat-aircaps/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/aircaps/pipecat-aircaps/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/aircaps/pipecat-aircaps/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/aircaps/pipecat-aircaps/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/aircaps/pipecat-aircaps/releases/tag/v0.1.0
