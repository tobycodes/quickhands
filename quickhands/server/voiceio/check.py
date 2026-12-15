# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "kokoro-onnx>=0.4,<1",
#   "faster-whisper>=1.0",
#   "numpy",
# ]
# ///
"""Integration check for the voiceio helper. Plays out loud, so run it at the Mac.

Builds the helper to a temp path, plays a Kokoro sentence through it while recording its mic
stream, and checks that the echo is cancelled, that STARTED/FINISHED match the audio length,
and that STOP cuts playback quickly while the mic keeps flowing.

Usage: uv run --script check.py [--no-vp] [--echo-only] [--save-recording PATH]
  --no-vp           show the echo without voice processing
  --echo-only       skip the STOP check, one play instead of two
  --save-recording  write what the mic heard during playback as a 16 kHz WAV
"""
from __future__ import annotations

import json
import os
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave

import numpy as np

SENTENCE = ("The weather in the mountains changed quickly this afternoon, so the hikers packed "
            "their tents and followed the river trail back down to the valley.")
VOICE_DIR = os.path.expanduser("~/.quickhands/voice")
MIC_RATE = 16000
MAX_WORDS_HEARD = 0.2
TIMING_TOLERANCE = 0.5
STOP_LATENCY_LIMIT = 0.3


def main() -> int:
    args = sys.argv[1:]
    no_vp = "--no-vp" in args
    echo_only = "--echo-only" in args
    save_path = args[args.index("--save-recording") + 1] if "--save-recording" in args else None

    samples, rate = synthesise(SENTENCE)
    audio_seconds = len(samples) / rate
    print(f"sentence: {audio_seconds:.2f} s of audio at {rate} Hz")

    with tempfile.TemporaryDirectory(prefix="voiceio-") as tmp:
        helper = Helper.start(build(tmp), os.path.join(tmp, "s.sock"), no_vp)
        try:
            print(f"helper: {helper.ready}")
            results = check_echo_and_timing(helper, samples, rate, audio_seconds, save_path)
            if not echo_only:
                results += check_stop(helper, samples, rate)
        finally:
            helper.close()

    for passed, message in results:
        print(f"{'PASS' if passed else 'FAIL'}  {message}")
    return 0 if all(passed for passed, _ in results) else 1


def synthesise(text: str) -> tuple[np.ndarray, int]:
    from kokoro_onnx import Kokoro

    models = os.path.join(VOICE_DIR, "models", "kokoro")
    kokoro = Kokoro(os.path.join(models, "kokoro-v1.0.onnx"), os.path.join(models, "voices-v1.0.bin"))
    samples, rate = kokoro.create(text, voice="af_heart", speed=1.0)
    return np.asarray(samples, dtype=np.float32), rate


def build(directory: str) -> str:
    binary = os.path.join(directory, "voiceio")
    subprocess.run([os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.sh"), binary],
                   check=True, stderr=subprocess.DEVNULL)
    return binary


def check_echo_and_timing(helper: Helper, samples: np.ndarray, rate: int, audio_seconds: float,
                          save_path: str | None):
    mark_speaking(SENTENCE)
    helper.play("echo", samples, rate)
    started = helper.expect("STARTED", "echo", timeout=3)
    finished = helper.expect("FINISHED", "echo", timeout=audio_seconds + 3)
    time.sleep(0.6)  # the mic stream arrives in ~85 ms chunks, and the tail of the echo matters

    recording = helper.mic_between(started, finished + 0.6)
    if save_path:
        save_wav(save_path, recording)
    heard = transcribe(recording)
    share = words_recognised(heard)
    level = 20 * np.log10(np.sqrt(np.mean((recording / 32768.0) ** 2)) + 1e-12)
    print(f"heard during playback ({level:.1f} dBFS): {heard!r}")

    error = (finished - started) - audio_seconds
    return [
        (share <= MAX_WORDS_HEARD, f"echo: {share:.0%} of the sentence's words recognised (limit {MAX_WORDS_HEARD:.0%})"),
        (abs(error) <= TIMING_TOLERANCE,
         f"timing: FINISHED - STARTED = {finished - started:.3f} s for {audio_seconds:.3f} s of audio ({error:+.3f} s)"),
    ]


def check_stop(helper: Helper, samples: np.ndarray, rate: int):
    mark_speaking(SENTENCE)
    helper.play("stop", samples, rate)
    helper.expect("STARTED", "stop", timeout=3)
    time.sleep(2)

    sent = time.time()
    helper.send("STOP")
    helper.expect("STOPPED", "stop", timeout=2)
    latency = time.time() - sent

    before = helper.mic_bytes()
    time.sleep(1)
    flowing = (helper.mic_bytes() - before) / 2 / MIC_RATE
    return [
        (latency <= STOP_LATENCY_LIMIT, f"stop: STOPPED arrived {latency * 1000:.0f} ms after STOP"),
        (flowing >= 0.8, f"stop: mic kept flowing, {flowing:.2f} s of audio in the next second"),
    ]


def save_wav(path: str, pcm16: np.ndarray) -> None:
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(MIC_RATE)
        f.writeframes(pcm16.tobytes())


# The live quickhands listener ignores the mic while speaking.json says the Mac is talking.
def mark_speaking(text: str) -> None:
    now = time.time()
    fd, tmp = tempfile.mkstemp(dir=VOICE_DIR, prefix=".tmp-")
    with os.fdopen(fd, "w") as f:
        json.dump({"until": now + 20, "text": text, "at": now}, f)
    os.replace(tmp, os.path.join(VOICE_DIR, "speaking.json"))


def transcribe(pcm16: np.ndarray) -> str:
    from faster_whisper import WhisperModel

    model = WhisperModel("small.en", device="cpu", compute_type="int8",
                         download_root=os.path.join(VOICE_DIR, "models"))
    segments, _ = model.transcribe(pcm16.astype(np.float32) / 32768, language="en", beam_size=5,
                                   temperature=0.0, condition_on_previous_text=False, without_timestamps=True,
                                   vad_filter=True, vad_parameters={"min_silence_duration_ms": 300})
    return " ".join(segment.text.strip() for segment in segments)


def words_recognised(heard: str) -> float:
    sentence_words = set(words(SENTENCE))
    return len(sentence_words & set(words(heard))) / len(sentence_words)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


class Helper:
    """A running voiceio process: its READY line, a socket connection, its events and its mic stream."""

    def __init__(self, process: subprocess.Popen, connection: socket.socket, ready: str):
        self.process = process
        self.connection = connection
        self.ready = ready
        self.events: queue.Queue[list[str]] = queue.Queue()
        self.mic_chunks: list[tuple[float, bytes]] = []
        threading.Thread(target=self._read_events, daemon=True).start()
        threading.Thread(target=self._read_mic, daemon=True).start()
        threading.Thread(target=self._print_log, daemon=True).start()

    @classmethod
    def start(cls, binary: str, socket_path: str, no_vp: bool) -> Helper:
        process = subprocess.Popen([binary, "--socket", socket_path, *(["--no-vp"] if no_vp else [])],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ready = process.stderr.readline().decode().strip()
        if not ready.startswith("READY"):
            raise SystemExit(f"helper did not start: {ready!r}")

        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.connect(socket_path)
        connection.sendall(b"PING\n")
        if connection.recv(5) != b"PONG\n":
            raise SystemExit("helper did not answer PING")
        return cls(process, connection, ready)

    def play(self, item_id: str, samples: np.ndarray, rate: int) -> None:
        header = f"PLAY {item_id} {rate} {len(samples)}\n".encode()
        self.connection.sendall(header + samples.astype("<f4").tobytes())

    def send(self, command: str) -> None:
        self.connection.sendall(f"{command}\n".encode())

    def expect(self, kind: str, item_id: str, timeout: float) -> float:
        """Waits for `kind` for `item_id` and returns its unix time."""
        deadline = time.time() + timeout
        while True:
            try:
                event = self.events.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                raise SystemExit(f"no {kind} {item_id} within {timeout} s") from None
            if event[:2] == [kind, item_id]:
                return float(event[2])

    def mic_between(self, start: float, end: float) -> np.ndarray:
        data = b"".join(chunk for arrived, chunk in self.mic_chunks if start <= arrived <= end)
        return np.frombuffer(data, dtype="<i2")

    def mic_bytes(self) -> int:
        return sum(len(chunk) for _, chunk in self.mic_chunks)

    def close(self) -> None:
        self.connection.close()
        self.process.stdin.close()
        self.process.wait(timeout=5)

    def _read_events(self) -> None:
        for line in self.connection.makefile("rb"):
            self.events.put(line.decode().split())

    def _read_mic(self) -> None:
        while chunk := self.process.stdout.read1(65536):
            self.mic_chunks.append((time.time(), chunk))

    def _print_log(self) -> None:
        for line in self.process.stderr:
            print(f"helper: {line.decode().rstrip()}")


if __name__ == "__main__":
    sys.exit(main())
