# Echo cancellation for quickhands voice

## Why

The microphone hears the Mac's own spoken replies. Every defence so far tells the person's voice from the Mac's by comparing transcribed words, and each one also throws away real speech: answers that repeat a question's words, a "yes" said near the end of a reply, anything said over the Mac that isn't an interrupt word. The person has lost answers repeatedly and wants the engineering fix, not another word filter.

## Goal

Anything the microphone hears while the Mac is talking is the person. They can answer or cut in at any moment, and the reply stops as soon as they speak.

Non-goals: changing the wake word, the follow-up window, Kokoro or Whisper. Anti-goal: a version where the Mac hears and obeys its own voice.

## What the spike showed (2026-12-15, MacBook Pro speakers)

- macOS voice processing (`AVAudioEngine`, `inputNode.setVoiceProcessingEnabled(true)`) cut the Mac's voice in the mic by about 12 dB. Whisper (small.en) recognised 30 of 30 words of an 11 s Kokoro sentence without it and 2 of 30 with it, twice in a row.
- It only cancels audio played through the same engine. The same sentence played by `afplay` with voice processing on still gave 19 of 30 words. So playback has to move into the same process as recording.
- What's left of the echo sits about 25 dB above the noise floor, so the speech gate still matters.
- Voice processing ducks other system audio by about 20 dB by default (configurable).
- Mic format with it on: 9 channels, 48 kHz, Float32, deinterleaved. Channel 0 is the processed voice. `mainMixerNode` must be touched before enabling it, or `engine.start()` fails with -10875.
- Not measured: latency, and quality when the person talks over the Mac (needs a person).

Spike code: `aec.swift` in the session scratchpad (`aec-spike/`).

## Approaches

1. **A Swift helper that owns both mic and speaker through voice processing (chosen).** It's the same mechanism FaceTime uses, tuned by Apple for each Mac's speakers and mics, and the spike proves it on this machine. Cost: a compiled helper and moving playback out of `speak_worker`.
2. **Voice processing from Python via PyObjC.** No compile step, but audio callbacks run in Python, and the speaker and the listener are separate processes anyway, so it still needs the same hand-off. No real saving.
3. **Software echo cancellation (WebRTC or Speex) in Python, fed the Kokoro samples as the reference.** Portable, but the reference has to be lined up in time with the mic across two processes, and it's generally weaker on laptop speakers than Apple's tuned version.
4. **Headphones only.** Works today, but it isn't a fix.

## Design

**`voiceio` helper** (`quickhands/server/voiceio/voiceio.swift`), compiled with `swiftc` on first use into `~/.quickhands/voice/bin/voiceio`, and rebuilt when the source changes.

- One `AVAudioEngine` with voice processing on. Other-audio ducking is set to the minimum, so music and videos don't drop 20 dB.
- **Mic out:** channel 0, resampled to 16 kHz mono int16, written to stdout in 30 ms frames. The listener reads that in place of its `sounddevice` stream.
- **Speaker in:** a Unix socket at `~/.quickhands/voice/voiceio.sock`. Messages: `play <id> <rate>` followed by float32 samples, `stop`. Events back: `started <id> <t>`, `finished <id> <t>`, `stopped <id> <t>`. Audio plays through an `AVAudioPlayerNode` on the same engine, so it is the echo reference.
- Started and owned by the listener, which already holds the one-per-Mac lock. If the listener isn't running, there is no helper and speech falls back to today's path.

**Speaking.** `speak_worker` keeps synthesising with Kokoro. When the socket exists, it sends each sentence's samples to the helper instead of playing them with `sounddevice`. Otherwise it plays them as now. `speaking.json` takes its `at` and `until` from the helper's `started` and `finished` events, so the listener's idea of "the Mac is talking" matches the real sound. That fixes today's window bug at the source.

**Listening.** With the helper active, the listener stops dropping non-interrupt speech while the Mac talks. Speech heard during a reply is treated as the person cutting in: it sends `stop` to the helper and delivers what they said as a follow-up. A narrow text check stays only as a backstop for loud leftover echo: at least three words, nearly all of them from the reply. The VAD and RMS gate thresholds get re-tuned against the leftover echo level.

**Fallbacks.** No `swiftc`, not macOS, the helper crashes, or the mic permission is refused: quickhands works exactly as it does today, and the listener log says why.

## Risks to check during the build

- **Bluetooth headsets.** Voice processing can switch AirPods into call mode, which has low audio quality. Detect Bluetooth output and skip voice processing there, since headphones don't echo anyway.
- **Talking over the Mac.** Real tests with a person speaking during replies are the acceptance test.
- **Latency** of the extra hop.
- **Mic permission** for the helper binary, if macOS attributes it differently from the terminal.

## Testing

- Python side: unit tests with a fake helper that speaks the socket protocol and feeds scripted frames. Cover playback events driving `speaking.json`, barge-in stopping playback and delivering the text, and the fallback when the helper is missing.
- Helper: a scripted check (from the spike's `measure.py`) that plays a known sentence and asserts Whisper recognises at most 20% of its words.
- Acceptance, with the person: answer "yes" straight after a reply, talk over a long reply, and say "stop" mid-reply, five times each, with no drops.

## Left to the builder

Socket framing details, resampling method, the exact re-tuned gate values, and how the listener restarts a crashed helper.
