# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "kokoro-onnx>=0.4,<1",
#   "numpy",
#   "sounddevice",
# ]
# ///
"""quickhands spoken replies with Kokoro, an open-source neural voice that runs on this Mac.

server.speak() starts one worker per reply. It speaks sentence by sentence, synthesising the
next sentence while the current one plays, so the first words come quickly. SIGTERM stops
the sound at once, which is how a spoken "stop" cuts a reply off. It prints "until <time>"
when its sound ends, so the listener can hear an answer at once.

When the listener's voiceio helper is running, the sound plays through it, so the microphone
can cancel it, and the worker also prints "at <time>" when the sound really starts.

Usage: speak_worker.py [--voice af_heart] [--speed 1.0] -- TEXT   (or the text on stdin)
       speak_worker.py --warmup            download the model once and synthesise a word silently
       speak_worker.py --dry-run -- TEXT   synthesise without playing and print the timing
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import voice_logic as vl  # noqa: E402

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
MODEL_URL = RELEASE + "kokoro-v1.0.onnx"
VOICES_URL = RELEASE + "voices-v1.0.bin"
DEFAULT_VOICE = "af_heart"


def main():
    args = parse_args()
    started = time.time()
    kokoro = load_kokoro(models_dir())
    voice = args.voice if args.voice in kokoro.get_voices() else DEFAULT_VOICE

    if args.warmup:
        kokoro.create("Ready.", voice=voice, speed=args.speed)
        print(f"voice model ready in {time.time() - started:.1f}s")
        return

    text = " ".join(args.text) or sys.stdin.read()
    speak(kokoro, split_sentences(text), voice, args.speed, play=not args.dry_run, started=started,
          helper_socket=vl.voiceio_socket(vl.voice_dir()))


def parse_args():
    p = argparse.ArgumentParser(description="Speak text with Kokoro.")
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("text", nargs="*")
    return p.parse_args()


def models_dir() -> str:
    return os.path.join(vl.voice_dir(), "models", "kokoro")


def model_paths(folder: str) -> list[str]:
    return [os.path.join(folder, os.path.basename(url)) for url in (MODEL_URL, VOICES_URL)]


def load_kokoro(folder: str):
    from kokoro_onnx import Kokoro

    for url, path in zip((MODEL_URL, VOICES_URL), model_paths(folder)):
        if not os.path.exists(path):
            download(url, path)

    return Kokoro(*model_paths(folder))


def download(url: str, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    try:
        urllib.request.urlretrieve(url, part)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s]


def speak(kokoro, sentences: list[str], voice: str, speed: float, play: bool, started: float,
          helper_socket: str | None = None) -> None:
    helper = connect_to_helper(helper_socket) if play and helper_socket else None
    if helper:
        speak_through_helper(helper, helper_socket, kokoro, sentences, voice, speed)
        return

    import sounddevice as sd

    for i, sentence in enumerate(sentences, 1):
        samples, rate = kokoro.create(sentence, voice=voice, speed=speed)

        if not play:
            words = len(sentence.split())
            print(f"sentence {i} ready at {time.time() - started:.2f}s: "
                  f"{len(samples) / rate:.1f}s of audio, {words / (len(samples) / rate) * 60:.0f} wpm")
            continue

        sd.wait()  # the previous sentence finishes while this one was synthesised
        sd.play(pad_end(samples, rate), rate)
        if i == len(sentences):
            print(f"until {time.time() + sd.get_stream().latency + len(samples) / rate:.3f}", flush=True)

    if play:
        sd.wait()


def connect_to_helper(socket_path: str) -> socket.socket | None:
    """A connection to the listener's voiceio helper, or None when it isn't running."""
    helper = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        helper.settimeout(1)
        helper.connect(socket_path)
        helper.sendall(b"PING\n")
        if helper.recv(5) == b"PONG\n":
            helper.settimeout(None)
            return helper
    except OSError:
        pass
    helper.close()
    return None


def speak_through_helper(helper: socket.socket, socket_path: str, kokoro, sentences: list[str], voice: str,
                         speed: float) -> None:
    """Queue each sentence in voiceio as soon as it is synthesised, and report when the sound starts and ends."""
    if not sentences:
        return

    stop_helper_on_sigterm(socket_path)
    playback_over = threading.Event()
    threading.Thread(target=report_playback, args=(helper, str(len(sentences) - 1), playback_over),
                     daemon=True).start()

    for i, sentence in enumerate(sentences):
        samples, rate = kokoro.create(sentence, voice=voice, speed=speed)
        if playback_over.is_set():  # the listener stopped the reply, or the helper went away
            return
        header = f"PLAY {i} {rate} {len(samples)}\n".encode()
        helper.sendall(header + samples.astype("<f4").tobytes())

    playback_over.wait()


def report_playback(helper: socket.socket, last_id: str, playback_over: threading.Event) -> None:
    try:
        for line in helper.makefile("r"):
            event, item_id, at = line.split()
            if event == "STARTED" and item_id == "0":
                print(f"at {at}", flush=True)
            elif event == "FINISHED" and item_id == last_id:
                print(f"until {at}", flush=True)
                return
            elif event == "STOPPED":
                return
    finally:
        playback_over.set()


def stop_helper_on_sigterm(socket_path: str) -> None:
    """The helper plays what is queued until told to stop, even after this worker has gone."""
    def stop(signum, frame):
        stop_playback(socket_path)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)


def stop_playback(socket_path: str) -> None:
    """Tell voiceio to drop everything it is playing or has queued."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as helper:
            helper.settimeout(1)
            helper.connect(socket_path)
            helper.sendall(b"STOP\n")
    except OSError:
        pass


TAIL_SILENCE_S = 0.3


def pad_end(samples, rate: int):
    """Append silence, since the audio device drops the last fraction of a second when playback stops."""
    import numpy as np

    return np.concatenate([samples, np.zeros(int(rate * TAIL_SILENCE_S), dtype=samples.dtype)])


if __name__ == "__main__":
    main()
