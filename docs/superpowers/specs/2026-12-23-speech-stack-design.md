# Speech stack: replace webrtcvad, the fixed pause and Whisper

Date: 2026-12-23. Status: proposed.

## Why

quickhands keeps cutting the person off mid-thought, keeps hearing its own voice, and takes about a second to transcribe each piece. On 2026-12-16 a whole day went to tuning a fixed end-of-speech pause (0.75 s, then 4 s, then 2 s) and echo thresholds on top of components that are not the best available. Purpose-built, open, on-device models now exist for each of those jobs, and established Mac voice apps (Skyfall, Voice Ink, Spokenly, Wisp, Hex) already use them. This design replaces the weak parts instead of tuning them further.

## Goals

- A thought spoken with natural pauses of up to about 3 s arrives as one message, never split mid-sentence.
- A short answer ("yes", "push it") arrives within about 0.6 s of the person stopping, not 2 s.
- Fewer misheard words than Whisper small.en, and "Claude" recognised reliably.
- Less of the Mac's own voice reaching the transcript than today.
- Everything stays on the Mac, and the listener's memory use goes down, not up (the Mac ran out of memory on 2026-12-18 and the listener was stopped).

## Non-goals

- Moving Claude's planning onto a local model. quickhands gives Claude hands. A rules-first fast path for screen actions is a separate design.
- A dedicated wake-word model. "Claude" stays a word in the transcript, with vocabulary boosting.
- Languages other than English for now.

## Anti-goals

- Another fixed pause length tuned by hand.
- Adopting a model on reputation alone. Every swap must beat the current part on recordings of the person's own voice.

## What the survey found

| Job | Today | Best available on a Mac | Evidence |
|---|---|---|---|
| Is someone speaking? | webrtcvad plus a loudness gate | Silero VAD | The standard choice in Pipecat, FluidAudio, Skyfall and most Mac voice apps. |
| Has the person finished? | a fixed silence (now 2 s) | Smart Turn v3 (Pipecat, BSD-2) | An 8 MB model that reads the waveform's intonation, not the text, to tell a finished turn from a thinking pause. About 12 ms per check on a CPU. Used with Silero VAD: a short pause triggers a check, and "not finished" keeps listening. |
| Words | faster-whisper small.en, beam 5, CPU | Apple SpeechAnalyzer (macOS 26+), or Parakeet TDT Ultra via FluidAudio (Apache-2.0) | SpeechAnalyzer: 2.12% WER on LibriSpeech test-clean against 3.74% for Whisper Small, and faster. Parakeet Ultra: 2.13% test-clean and 3.81% test-other at about 150x real time on the Neural Engine. An independent benchmark put the two within 0.11% WER of each other. |
| The Mac's own voice | Apple voice processing in voiceio, leaving -38 to -30 dBFS of echo | Keep voice processing, add LocalVQE (FluidAudio, Apache-2.0) if needed | LocalVQE is a 4.8M-parameter neural echo canceller that takes the mic and the audio being played and returns clean speech with 16 ms latency. voiceio already holds the played audio. |

Sources: Skyfall README (github.com/PycKamil/skyfall), FluidAudio README and Documentation/Benchmarks.md, the Smart Turn v3 model card (huggingface.co/pipecat-ai/smart-turn-v3), and the SpeechAnalyzer vs Whisper benchmark reported by get-inscribe.com.

## Approaches considered

1. **Swap the parts, keep the listener.** Silero VAD and Smart Turn run in the Python listener through onnxruntime. Transcription moves to the winner of SpeechAnalyzer and Parakeet, inside the existing Swift helper voiceio. The gate, the inbox and the 195 tests stay. *Chosen.* It replaces exactly the parts that fail and keeps the parts that work.
2. **Rewrite the whole listener in Swift on FluidAudio.** One process and one SDK, but it throws away the tested gate and inbox logic for no user-visible gain, and it is weeks of work.
3. **One streaming model that also detects the end of speech (Parakeet EOU 120M).** Elegant, but it is English only, its streaming accuracy is worse (4.88% WER at 320 ms chunks against 2.13% for batch Ultra), and its end-of-utterance signal is not judged on thinking pauses the way Smart Turn is.

## Design

### Flow

```
mic -> voiceio (Apple voice processing, optional LocalVQE)
    -> listener: Silero VAD per 32 ms window
    -> speech pauses for 200 ms -> Smart Turn on the last 8 s
         finished      -> utterance ends now
         not finished  -> keep listening, check again at the next pause
         silent for max_pause_s (default 3 s) -> utterance ends regardless
    -> voiceio: TRANSCRIBE -> text and confidence
    -> gate (unchanged) -> inbox
```

### Parts

- **Silero VAD** replaces the `Vad` class in `listen.py`. It keeps the same role: one speech flag per frame for the `Segmenter`. The adaptive loudness gate stays, because it is what separates the person from residual echo.
- **Smart Turn v3** becomes the `Segmenter`'s end condition: a 200 ms pause asks it whether the turn is complete, and a hard cap of `max_pause_s` (default 3 s, in `config.json`) applies when it keeps saying no. The fixed `end_silence` goes away. While the Mac is speaking, the short barge-in segments stay as they are.
- **Transcription** moves into voiceio behind one new socket request: `TRANSCRIBE id n` followed by n int16 samples, answered with `TEXT id confidence json-text`. The listener's `Transcriber` becomes a thin client. "Claude" and "quickhands" go in as custom vocabulary (contextual strings for SpeechAnalyzer, CTC boosting for Parakeet). faster-whisper stays as the fallback when voiceio can't transcribe, for example on macOS before 26.
- **The gate** is unchanged. Its decisions already rest on loudness and text. Whisper's `avg_logprob`, `no_speech_prob` and `compression_ratio` are only used when the level is unknown, and voiceio always provides the level. The engine's mean confidence takes the place of `avg_logprob` there.
- **LocalVQE** is added after Apple voice processing only if the measurement below shows residual echo still reaching transcripts.

### Choosing the engine by measurement

SpeechAnalyzer needs no download and runs in a system process, which helps memory. Parakeet Ultra gives more control and works on macOS 14+. Neither is chosen on reputation. A small harness runs both, plus today's Whisper, over a test set of the person's own voice, and the winner is the engine that is best on these, in order:

1. Words wrong on the person's recordings, and "Claude" recognised.
2. Time from the end of speech to text.
3. Memory resident in our processes.

### The test set

About ten minutes of the person reading prompts aloud, recorded through voiceio so it carries the same processing as real use:

- 20 rambles with deliberate pauses of 1 to 3 s in the middle.
- 20 short answers.
- 10 commands that start with "Claude".
- 10 replies played by the Mac while the person stays silent, to measure echo.

The prompts are the reference transcripts. The same set measures the end-of-turn logic: count rambles split mid-thought and time short answers.

## Acceptance

- No ramble in the test set split mid-thought. Today, a 0.75 s pause split most of them.
- Short answers end within 0.6 s of the last word, on the median.
- Fewer words wrong than Whisper small.en on the test set, and "Claude" recognised in at least 19 of 20 commands.
- No more echo words reaching transcripts than today on the 10 silent replies.
- Listener plus voiceio memory no higher than today's listener.

## Rollout

1. Record the test set and build the harness. Measure today's stack as the baseline.
2. Silero VAD plus Smart Turn in the listener. Measure, then ship behind `turn_detection: "smart"` with the fixed pause as the fallback setting.
3. Run the engine comparison, then build `TRANSCRIBE` for the winner only.
4. LocalVQE only if step 1's echo numbers call for it.

Each step ships on its own and is judged against the baseline.

## Left to the builder

- How voiceio loads and warms the chosen model, and where downloaded models live (alongside `~/.quickhands/voice/models`).
- How the harness is invoked. A `--bench` flag on the listener is enough.
- The exact Silero threshold, tuned once on the test set.

## Risks

- Smart Turn was trained on general conversational speech. If it misjudges this person's pauses, the 3 s cap still ends the turn, which is no worse than today's 2 s pause.
- SpeechAnalyzer limits quickhands to macOS 26+ unless the Whisper fallback stays, so it stays.
- onnxruntime adds a dependency of about 15 MB to the listener.
