# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "sounddevice",
#   "onnxruntime",
#   "faster-whisper>=1.0",
#   "pyobjc-framework-Quartz; sys_platform == 'darwin'",
# ]
# ///
"""quickhands voice listener. Runs for the whole session as a Claude Code monitor.

Microphone → Silero VAD → Smart Turn end of turn → on-device Parakeet (Whisper as the fallback)
→ wake word / session rules → inbox. The quickhands mod and PostToolUse hook hand the inbox to Claude.
Nothing you say leaves the Mac. Audio is written to disk only with /listen debug on, and for
speech heard over an echo-cancelled reply, kept in voice/debug to calibrate the echo checks.

On macOS the microphone is the voiceio helper, which also plays the spoken replies, so macOS
voice processing cancels them from what the mic hears and the person can talk over them.

It prints to stdout (which reaches Claude) only when something needs fixing, such
as microphone permission. Everything else goes to ~/.quickhands/voice/listener.log.

Usage: listen.py            run
       listen.py --warmup   download the speech models and exit
"""
from __future__ import annotations

import fcntl
import functools
import itertools
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import speak_worker  # noqa: E402
import speech_models  # noqa: E402
import voice_logic as vl  # noqa: E402

RATE = 16000
FRAME_MS = 30
FRAME_BYTES = RATE * FRAME_MS // 1000 * 2  # int16 mono

SOUNDS = {  # macOS system sounds for cues
    "listening": "/System/Library/Sounds/Tink.aiff",
    "sent": "/System/Library/Sounds/Pop.aiff",
    "stopped": "/System/Library/Sounds/Bottle.aiff",
}


LOG_MAX_BYTES = 1_000_000


def log(d: str, msg: str):
    path = os.path.join(d, "listener.log")
    try:
        if os.path.getsize(path) > LOG_MAX_BYTES:
            os.replace(path, path + ".1")
    except OSError:
        pass
    try:
        with open(path, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def tell_claude(msg: str):
    """One line to stdout reaches Claude as a monitor notification. Use sparingly."""
    print(f"[voice] {msg}", flush=True)


# ------------------------------------------------------------------ components

class FrameQueue:
    """30 ms int16 frames waiting for the listener, filled from an audio thread."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue(maxsize=2000)

    def _push(self, b: bytes):
        try:
            self.q.put_nowait(b)
        except queue.Full:
            pass

    def _clear(self):
        while not self.q.empty():
            self.q.get_nowait()

    def queued_seconds(self) -> float:
        """How much captured audio is still waiting, i.e. how far the frame loop runs behind the mic."""
        return self.q.qsize() * FRAME_MS / 1000

    def frames(self, timeout=0.05):
        try:
            yield self.q.get(timeout=timeout)
        except queue.Empty:
            return
        while True:
            try:
                yield self.q.get_nowait()
            except queue.Empty:
                return


class Mic(FrameQueue):
    """sounddevice input stream delivering 30 ms int16 frames into a queue."""

    def __init__(self, device: str = ""):
        import sounddevice as sd
        super().__init__()
        self._sd = sd
        self.stream = None
        self.want_device = device
        self.device_name = ""

    def _pick(self):
        """Index of the configured input device (by name fragment), or None for the default."""
        if not self.want_device:
            return None
        for i, dev in enumerate(self._sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0 and self.want_device.lower() in dev["name"].lower():
                return i
        return None

    def open(self):
        if self.stream is None:
            idx = self._pick()
            info = self._sd.query_devices(idx if idx is not None else self._sd.default.device[0])
            self.device_name = info.get("name", "?")
            self.stream = self._sd.RawInputStream(
                samplerate=RATE, channels=1, dtype="int16", blocksize=RATE * FRAME_MS // 1000,
                device=idx, callback=lambda data, frames, t, status: self._push(bytes(data)))
            self.stream.start()

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            finally:
                self.stream = None
                self._clear()

    @property
    def is_open(self):
        return self.stream is not None


VOICEIO_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voiceio", "voiceio.swift")


class HelperFailed(Exception):
    """voiceio could not be built or started."""


class Voiceio(FrameQueue):
    """The voiceio helper as the microphone. It plays the spoken replies too, so with voice
    processing on (`voice_processing`) the mic doesn't hear them."""

    want_device = ""         # voiceio records only the default input
    ready_timeout = 10.0
    restart_backoff = 1.0    # seconds before restarting a helper that died, doubling while it keeps dying

    def __init__(self, d: str, start_process):
        super().__init__()
        self.d = d
        self.socket_path = vl.voiceio_socket(d)
        self.start_process = start_process
        self.process = None
        self.voice_processing = False
        self.device_name = "default input via voiceio"
        self._started_at = 0.0
        self._restart_at = None
        self._quick_exits = 0

    @property
    def is_open(self):
        return self.process is not None

    def open(self):
        self.process = self.start_process(self.socket_path)
        self._started_at = time.monotonic()
        ready: queue.Queue = queue.Queue()
        threading.Thread(target=self._read_log, args=(self.process, ready), daemon=True).start()

        try:
            line = ready.get(timeout=self.ready_timeout)
        except queue.Empty:
            line = f"no READY within {self.ready_timeout:.0f}s"
        if not line.startswith("READY"):
            self.close()
            raise HelperFailed(f"voiceio did not start: {line or 'it exited'}")

        self._note_voice_processing(line)
        threading.Thread(target=self._read_mic, args=(self.process,), daemon=True).start()

    def close(self):
        process, self.process, self._restart_at = self.process, None, None
        if process is None:
            return
        try:
            process.stdin.close()  # the helper exits when its stdin closes
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
        self._clear()

    def frames(self, timeout=0.05):
        self._restart_if_exited()
        return super().frames(timeout)

    def _restart_if_exited(self):
        code = self.process.poll()
        if code is None:
            return

        now = time.monotonic()
        if self._restart_at is None:
            self._quick_exits = 0 if now - self._started_at > 60 else self._quick_exits + 1
            delay = min(self.restart_backoff * 2 ** (self._quick_exits - 1), 60) if self._quick_exits else 0
            self._restart_at = now + delay
            log(self.d, f"voiceio exited with code {code}, restarting in {delay:.0f}s")

        if now >= self._restart_at:
            self.close()
            self.open()

    def _read_log(self, process, ready: queue.Queue):
        """The first line is READY, later ones are the helper's own log, including RESTARTED after a device change."""
        lines = (raw.decode(errors="replace").strip() for raw in process.stderr)
        ready.put(next(lines, ""))
        for line in lines:
            if line.startswith("RESTARTED"):
                self._note_voice_processing(line)
            else:
                log(self.d, f"voiceio: {line}")

    def _note_voice_processing(self, line: str):
        self.voice_processing = "vp=1" in line.split()
        self.device_name = f"default input, voice processing {'on' if self.voice_processing else 'off'}"
        log(self.d, f"voiceio {line}")

    def _read_mic(self, process):
        """Cut the helper's stream, which arrives in ~85 ms chunks, into 30 ms frames."""
        pending = b""
        while chunk := process.stdout.read1(65536):
            pending += chunk
            whole = len(pending) - len(pending) % FRAME_BYTES
            for start in range(0, whole, FRAME_BYTES):
                self._push(pending[start:start + FRAME_BYTES])
            pending = pending[whole:]


def choose_mic(d: str, cfg: dict):
    """voiceio where it can run, so the mic doesn't hear the Mac's own replies, else the plain microphone."""
    if sys.platform != "darwin":
        return Mic(cfg.get("input_device", ""))
    try:
        binary = build_voiceio(d)
    except (HelperFailed, OSError) as e:
        log(d, f"using the plain microphone: {e}")
        return Mic(cfg.get("input_device", ""))
    return Voiceio(d, start_process=functools.partial(launch_voiceio, binary))


def build_voiceio(d: str) -> str:
    """The helper's path, compiled first if its Swift source is newer than the last build."""
    return build_helper(d, "voiceio", [VOICEIO_SOURCE])


def build_helper(d: str, name: str, sources: list[str], timeout: float = 600) -> str:
    """voice/bin/`name`, built first by the build.sh beside `sources` if any of them is newer than the last build."""
    binary = os.path.join(d, "bin", name)
    if os.path.exists(binary) and os.path.getmtime(binary) >= max(map(os.path.getmtime, sources)):
        return binary

    log(d, f"building {name}")
    build_script = os.path.join(os.path.dirname(sources[0]), "build.sh")
    try:
        result = subprocess.run(["sh", build_script, binary], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HelperFailed(f"could not build {name}: {e}") from e
    if result.returncode != 0:
        why = (result.stderr.strip().splitlines() or [f"build.sh exited with {result.returncode}"])[-1]
        raise HelperFailed(f"could not build {name}: {why}")
    return binary


def launch_voiceio(binary: str, socket_path: str):
    return subprocess.Popen([binary, "--socket", socket_path], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def rms(frame: bytes) -> float:
    import numpy as np
    a = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
    return float(np.sqrt((a * a).mean())) if a.size else 0.0


def speech_detection(d: str, cfg: dict):
    """The per-frame speech flag and a maker of Segmenters, as `turn_detection` in config asks.
    A model that can't be fetched or loaded is logged and left out, never fatal."""
    silero = load_model(d, "silero_vad", speech_models.SileroVad)
    vad = Vad(silero)
    if cfg["turn_detection"] != "smart":
        return vad, vl.Segmenter

    smart_turn = load_model(d, "smart_turn", speech_models.SmartTurn)
    if smart_turn is None:
        log(d, "turn detection falls back to a fixed pause")
        return vad, vl.Segmenter

    end_silence = round(float(cfg["max_pause_s"]) * 1000 / FRAME_MS)
    is_turn_complete = functools.partial(judge_turn, d, smart_turn)
    return vad, functools.partial(vl.Segmenter, end_silence=end_silence, is_turn_complete=is_turn_complete)


def load_model(d: str, name: str, model_class):
    try:
        return model_class(speech_models.fetch_model(os.path.join(d, "models"), name))
    except Exception as e:
        log(d, f"could not load {name}: {type(e).__name__}: {e}")
        return None


def judge_turn(d: str, smart_turn, pcm: bytes) -> bool:
    t0 = time.monotonic()
    try:
        probability = smart_turn.completion_probability(pcm)
    except Exception as e:
        log(d, f"turn check failed, waiting for the pause cap: {type(e).__name__}: {e}")
        return False
    complete = probability > 0.5
    log(d, f"turn {'complete' if complete else 'unfinished'}: p={probability:.2f} in "
           f"{(time.monotonic() - t0) * 1000:.0f} ms over {len(pcm) / 2 / RATE:.1f}s of audio")
    return complete


class Vad:
    """Silero VAD plus an adaptive loudness gate, which tells the person from residual echo.
    Without Silero the loudness gate decides alone."""

    def __init__(self, silero=None):
        self.silero = silero
        self.gate = vl.NoiseGate()

    def __call__(self, frame: bytes) -> bool:
        says = self.silero(frame) if self.silero is not None else True
        return self.gate(rms(frame), says)


class Transcriber:
    def __init__(self, model: str, d: str):
        from faster_whisper import WhisperModel
        self.name = model
        self.model = WhisperModel(model, device="cpu", compute_type="int8",
                                  download_root=os.path.join(d, "models"))
        self.english = model.endswith(".en")

    def __call__(self, pcm: bytes):
        """Returns (text, avg_logprob, no_speech_prob, compression_ratio)."""
        import numpy as np
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        # No initial prompt: a prompt like "Hey Claude," makes Whisper continue it
        # ("how are you? how are you?") on short or unclear audio. Silero VAD strips
        # non-speech first; temperature 0 only, so an unsure model doesn't improvise.
        segs, _ = self.model.transcribe(
            audio, language="en" if self.english else None, beam_size=5, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True,
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 300})
        segs = list(segs)
        if not segs:
            return "", None, None, None
        text = " ".join(s.text.strip() for s in segs).strip()
        lp = sum(s.avg_logprob for s in segs) / len(segs)
        ns = max(s.no_speech_prob for s in segs)
        cr = max(s.compression_ratio for s in segs)
        return text, lp, ns, cr


TRANSCRIBER_PACKAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcriber")
TRANSCRIBER_SOURCES = [os.path.join(TRANSCRIBER_PACKAGE, *parts) for parts in (
    ("Package.swift",), ("Package.resolved",), ("Sources", "quickhands-transcribe", "main.swift"))]
VOCABULARY = "Claude,quickhands"   # boosted, so the wake word and the product's name come through


def make_transcriber(d: str, cfg: dict):
    """Parakeet on a Mac unless `engine` asks for Whisper, which also stands in whenever Parakeet can't answer."""
    load_whisper = functools.partial(Transcriber, cfg["model"], d)
    if cfg["engine"] != "parakeet" or sys.platform != "darwin":
        return load_whisper()
    return ParakeetTranscriber(d, functools.partial(start_transcribe_helper, d), load_whisper)


def start_transcribe_helper(d: str):
    binary = build_helper(d, "quickhands-transcribe", TRANSCRIBER_SOURCES, timeout=1800)
    return subprocess.Popen([binary, "--serve", "--vocab", VOCABULARY], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class ParakeetTranscriber:
    """Parakeet TDT in the quickhands-transcribe helper, on the Neural Engine. Whisper stands in while the
    helper builds and loads, and after it fails. Whisper's scores come back as None: Parakeet has none."""

    ready_timeout = 600.0   # the first start downloads the models
    reply_timeout = 30.0    # Parakeet takes about 0.01 s per second of audio

    def __init__(self, d: str, start_helper, load_whisper):
        self.d = d
        self.start_helper = start_helper
        self.load_whisper = load_whisper
        self.helper = None
        self.whisper = None
        self._request_ids = itertools.count()
        self._closed = False
        self.start_in_background()

    def __call__(self, pcm: bytes):
        """Returns (text, avg_logprob, no_speech_prob, compression_ratio)."""
        helper = self.helper
        if helper is not None:
            try:
                return helper.transcribe(pcm, next(self._request_ids), self.reply_timeout)
            except HelperFailed as e:
                log(self.d, f"parakeet failed, restarting it: {e}")
                self.helper = None
                helper.close()
                self.start_in_background()
        return self.whisper_transcriber()(pcm)

    def whisper_transcriber(self):
        if self.whisper is None:
            log(self.d, "loading whisper while parakeet is unavailable")
            self.whisper = self.load_whisper()
        return self.whisper

    def start_in_background(self):
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        try:
            helper = TranscribeHelper(self.start_helper(), self.d, self.ready_timeout)
        except Exception as e:
            log(self.d, f"staying on whisper: {type(e).__name__}: {e}")
            return
        if self._closed:
            helper.close()
            return
        # Whisper holds over a gigabyte, the memory that got the listener stopped on 2026-12-18.
        self.helper, self.whisper = helper, None
        log(self.d, "transcribing with parakeet")

    def close(self):
        self._closed = True
        if self.helper is not None:
            self.helper.close()


class TranscribeHelper:
    """A running `quickhands-transcribe --serve`, answering one request at a time with one JSON line."""

    def __init__(self, process, d: str, ready_timeout: float):
        self.process = process
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read_replies, daemon=True).start()
        threading.Thread(target=self._read_log, args=(d,), daemon=True).start()

        try:
            first = self._next_reply(ready_timeout)
        except HelperFailed as e:
            first = str(e)
        if first != "READY":
            self.close()
            raise HelperFailed(f"quickhands-transcribe did not start: {first}")

    def transcribe(self, pcm: bytes, request_id: int, timeout: float):
        count = len(pcm) // 2
        try:
            self.process.stdin.write(f"TRANSCRIBE {request_id} {count}\n".encode() + pcm[:count * 2])
            self.process.stdin.flush()
        except (OSError, ValueError) as e:
            raise HelperFailed(f"could not send audio: {e}") from e

        try:
            reply = json.loads(self._next_reply(timeout))
        except ValueError as e:
            raise HelperFailed(f"unreadable reply: {e}") from e
        if reply.get("id") != request_id:
            raise HelperFailed(f"answer for request {reply.get('id')}, expected {request_id}")
        return reply["text"], None, None, None

    def _next_reply(self, timeout: float) -> str:
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise HelperFailed(f"no answer within {timeout:.0f}s") from None
        if line is None:
            raise HelperFailed(f"it exited with code {self.process.poll()}")
        return line

    def _read_replies(self):
        for raw in self.process.stdout:
            self.replies.put(raw.decode(errors="replace").strip())
        self.replies.put(None)

    def _read_log(self, d: str):
        for raw in self.process.stderr:
            log(d, f"parakeet: {raw.decode(errors='replace').strip()}")

    def close(self):
        try:
            self.process.stdin.close()  # the helper exits when its stdin closes
            self.process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


class RightOptionPoller(threading.Thread):
    """Polls the right Option key (no event tap, so no extra permission) for double taps."""

    def __init__(self, on_double):
        super().__init__(daemon=True)
        self.on_double = on_double
        self.dt = vl.DoubleTap()

    def run(self):
        try:
            import Quartz
        except ImportError:
            return
        RIGHT_ALT = 0x40  # NX_DEVICERALTKEYMASK
        OTHERS = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
                  | Quartz.kCGEventFlagMaskShift)
        while True:
            try:
                f = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
                pressed = bool(f & RIGHT_ALT) and not (f & OTHERS)
                if self.dt.feed(time.monotonic(), pressed):
                    self.on_double()
            except Exception:
                time.sleep(1)
            time.sleep(0.02)


def play(cue: str | None, enabled: bool):
    path = SOUNDS.get(cue or "")
    if enabled and path and sys.platform == "darwin" and os.path.exists(path):
        subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# --------------------------------------------------------------------- listener

class Listener:
    def __init__(self, d: str, mic=None, vad=None, transcriber_factory=None, clock=time.time, fallback_mic=Mic,
                 new_segmenter=vl.Segmenter):
        self.d = d
        self.mic = mic
        self.fallback_mic = fallback_mic
        self.vad = vad or Vad()
        self.make_transcriber = transcriber_factory or functools.partial(make_transcriber, d)
        self.transcriber = None
        self._transcriber_for = None      # the (engine, model) it was made for
        self.clock = clock
        self.gate = vl.Gate()
        self.new_segmenter = new_segmenter
        self.seg = new_segmenter()
        self.cfg = vl.load_config(d)
        self.double_tap = threading.Event()
        self.last_heard, self.last_heard_at, self.error = "", 0.0, None
        self.zero_since = None
        self.told = set()
        self._status_at = 0.0
        self._spoke_mark = (None, None)   # (at, until) of the last spoken reply seen
        self._short_segments = False      # cut audio into short pieces while the Mac talks
        self.thought_item = ""            # inbox item holding the last delivered piece

    # -- config & state ----------------------------------------------------
    def set_session(self, active: bool):
        cfg = vl.read_json(os.path.join(self.d, "config.json"), {}) or {}
        cfg["session"] = {"active": active, "changed_at": self.clock()}
        vl.write_json(os.path.join(self.d, "config.json"), cfg)

    def refresh(self):
        now = self.clock()
        self.cfg = vl.load_config(self.d)
        cue = self.gate.configure(self.cfg, now)
        play(cue, self.cfg["sounds"])
        claude = vl.read_json(os.path.join(self.d, "claude.json"), {}) or {}
        self.gate.set_claude(bool(claude.get("busy")), now)
        if self.gate.tick(now) == "session-timeout":
            self.set_session(False)
            play("stopped", self.cfg["sounds"])
        self.follow_spoken_reply()
        vl.drop_stale(self.d, now)
        vl.prune_claimed(self.d, now)
        if self.double_tap.is_set():
            self.double_tap.clear()
            if self.cfg["mode"] == "session":
                self.set_session(not self.gate.session_active)
            elif self.cfg["mode"] == "wake":
                self.gate.open_conversation(now)
                play("listening", self.cfg["sounds"])

    def follow_spoken_reply(self):
        """A new reply drops anything half-heard, and its end opens the follow-up window."""
        spoke = vl.speaking_info(self.d)
        mark = (spoke.get("at"), spoke.get("until"))
        if mark == self._spoke_mark:
            return
        # Without voice processing, what is half-heard as a reply starts is likely the last one's echo.
        if mark[0] != self._spoke_mark[0] and not self.voice_processing:
            self.seg, self._short_segments = self.new_segmenter(), False  # match_segments_to_speech picks the size
        self._spoke_mark = mark
        self.gate.note_spoken(float(spoke.get("until") or 0))

    def stop_speaking(self):
        """Cut off the Mac's spoken reply."""
        speak_worker.stop_playback(vl.voiceio_socket(self.d))
        info = vl.speaking_info(self.d)
        try:
            os.kill(int(info["pid"]), signal.SIGTERM)
        except (KeyError, ValueError, ProcessLookupError, PermissionError):
            pass
        vl.write_json(os.path.join(self.d, "speaking.json"), {**info, "until": 0})

    @property
    def voice_processing(self) -> bool:
        return bool(getattr(self.mic, "voice_processing", False))

    def reply_is_cancelled(self, spoke: dict) -> bool:
        """The reply plays through voiceio with voice processing on, so the mic doesn't hear it."""
        return self.voice_processing and spoke.get("via") == "voiceio"

    def reply_playing(self) -> bool:
        """voiceio also plays the reply, so closing it mid-sentence would cut the Mac off."""
        spoke = vl.speaking_info(self.d)
        if self.clock() < float(spoke.get("until") or 0):
            return True
        try:
            os.kill(int(spoke.get("pid") or 0), 0)  # the speak worker lives until its last word has played
            return bool(spoke.get("pid"))
        except (OSError, ValueError):
            return False

    def why_mic_unwanted(self) -> str:
        hb = vl.read_json(os.path.join(self.d, "owner.json"), {}) or {}
        return f"mode={self.cfg['mode']}, owner heartbeat {self.clock() - float(hb.get('at', 0)):.1f}s old"

    def want_mic(self) -> bool:
        if not vl.owner_alive(self.d, self.clock()):
            return False  # no Claude Code session holds voice right now
        m = self.cfg["mode"]
        return m == "wake" or (m == "session" and self.gate.session_active)

    def write_status(self, force=False):
        now = self.clock()
        if not force and now - self._status_at < 1.0:
            return
        self._status_at = now
        vl.write_json(os.path.join(self.d, "status.json"), {
            "pid": os.getpid(), "updated_at": now, "mode": self.cfg["mode"],
            "mic_open": bool(self.mic and self.mic.is_open),
            "session_active": self.gate.session_active,
            "conversation_open": self.gate.conversation_open(now),
            "owner_alive": vl.owner_alive(self.d, now),
            "input_device": getattr(self.mic, "device_name", ""),
            "model": self.cfg["model"], "last_heard": self.last_heard,
            "last_heard_at": self.last_heard_at, "error": self.error,
        })

    # -- audio -------------------------------------------------------------
    def handle_frame(self, frame: bytes):
        # When this frame was recorded: frames queue up while an utterance is being transcribed.
        now = self.clock() - self.mic.queued_seconds()
        self._check_silence(frame, now)
        self.match_segments_to_speech(now)
        utt = self.seg.feed(frame, self.vad(frame))
        if utt:
            self.handle_utterance(utt, ended_at=now, voiced=self.seg.voiced)

    def match_segments_to_speech(self, now: float):
        """While the Mac talks, its voice never pauses long enough to end an utterance, so an
        interrupt would be buried in it. Short pieces let "hold on" surface within a second or two."""
        spoke = vl.speaking_info(self.d)
        short = now < float(spoke.get("until") or 0) + 0.5 and not self.reply_is_cancelled(spoke)
        # Audio already buffered when a reply starts is our own voice, but a person's words must not be cut.
        if short == self._short_segments or (self.seg.active and not short):
            return
        self._short_segments = short
        self.seg = vl.Segmenter(end_silence=8, max_frames=50) if short else self.new_segmenter()

    def _check_silence(self, frame: bytes, now: float):
        if any(frame):
            self.zero_since = None
            return
        self.zero_since = self.zero_since or now
        if now - self.zero_since > 8 and "mic" not in self.told:
            self.told.add("mic")
            self.error = "microphone gives only silence (permission?)"
            tell_claude("The microphone is giving pure silence. macOS has probably not given the app "
                        "running Claude Code microphone access. Ask the person to allow it in System "
                        "Settings › Privacy & Security › Microphone, then restart that app.")

    def save_debug(self, pcm: bytes, text: str, why: str):
        """Keep the last 25 utterances so the person can hear what it heard."""
        import wave
        dd = os.path.join(self.d, "debug")
        os.makedirs(dd, exist_ok=True)
        base = os.path.join(dd, time.strftime("%H%M%S-") + f"{int(self.clock() * 1000) % 1000:03d}")
        with wave.open(base + ".wav", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
        with open(base + ".txt", "w") as f:
            f.write(f"{why}: {text}\n")
        files = sorted(os.listdir(dd))
        for old in files[:-50]:
            try:
                os.remove(os.path.join(dd, old))
            except OSError:
                pass

    def current_transcriber(self):
        """The transcriber `engine` and `model` ask for, replacing the last one when either changed."""
        wanted = (self.cfg["engine"], self.cfg["model"])
        if self.transcriber is None or self._transcriber_for != wanted:
            getattr(self.transcriber, "close", lambda: None)()
            self.transcriber, self._transcriber_for = self.make_transcriber(self.cfg), wanted
        return self.transcriber

    def handle_utterance(self, pcm: bytes, ended_at: float, voiced: list[bool] | None = None):
        transcriber = self.current_transcriber()
        t0 = time.monotonic()
        text, lp, ns, cr = (list(transcriber(pcm)) + [None] * 4)[:4]
        now = self.clock()
        spoke = vl.speaking_info(self.d)
        secs = len(pcm) / 2 / RATE
        # Judged by when the audio was heard, not when Whisper finished: that takes about a second.
        speaking = float(spoke.get("at") or 0) <= ended_at < float(spoke.get("until") or 0) + 0.5
        barge_in = speaking and self.reply_is_cancelled(spoke)
        text = self.remove_reply_echo(text, spoke, speaking, barge_in, began_at=ended_at - secs)
        if text is None:
            log(self.d, "heard an echo of our own reply, ignored")
            return vl.Decision(why="echo")

        level = vl.speech_level_dbfs(pcm, voiced)
        dec = self.gate.decide(text, now, lp, ns, cr, speaking=speaking, barge_in=barge_in,
                               reply=spoke.get("text", ""), level_dbfs=level, began_at=ended_at - secs,
                               ended_at=ended_at)
        verdict = f"{dec.why} ({dec.reason})" if dec.reason else dec.why
        verdict += ", continues the last piece" if dec.continues else ""
        # Speech that wasn't for Claude stays out of the log unless debug is on.
        shown = repr(text) if dec.deliver or self.cfg.get("debug") else f"<{len(text.split())} words>"
        log(self.d, f"heard {shown} [{secs:.1f}s audio, level={level:.1f} dBFS, {time.monotonic() - t0:.2f}s to "
                    f"transcribe, logprob={lp}, no_speech={ns}, compression={cr}] -> {verdict}")
        if self.cfg.get("debug") or barge_in:
            try:
                self.save_debug(pcm, text, f"{verdict}, level={level:.1f} dBFS, logprob={lp}, no_speech={ns}")
            except Exception:
                pass
        if dec.why not in ("noise", "ignored", "probably echo"):
            self.last_heard, self.last_heard_at = text, now
        if dec.why == "stop" and self.cfg["mode"] == "session":
            self.set_session(False)
        if speaking and (dec.interrupt or barge_in and dec.deliver):
            self.stop_speaking()
        if dec.deliver and dec.text:
            if vl.owner_alive(self.d, now):
                self.deliver(dec, now)
            else:
                log(self.d, "no session holds voice; dropped")
                dec.sound = None
        play(dec.sound, self.cfg["sounds"])
        self.write_status(force=True)
        return dec

    def deliver(self, dec: vl.Decision, now: float):
        """Queue the speech for Claude, joining a resumed thought onto the piece before it."""
        if dec.continues and self.thought_item and not dec.interrupt:
            self.thought_item = vl.add_to_thought(self.d, self.thought_item, dec.text, dec.why, now)
        else:
            self.thought_item = vl.enqueue(self.d, dec.text, dec.why, now, interrupt=dec.interrupt,
                                           continues=dec.continues)

    def remove_reply_echo(self, text: str, spoke: dict, speaking: bool, barge_in: bool, began_at: float) -> str | None:
        """`text` without the Mac's own reply in it, or None if it was all echo."""
        reply = spoke.get("text", "")
        # Over a cancelled reply, only leftover echo that voice processing missed isn't the person.
        echo_of_reply = vl.is_loud_echo if self.reply_is_cancelled(spoke) else vl.is_echo
        if barge_in:
            return None if echo_of_reply(text, reply) else text
        if speaking:
            return vl.interrupt_in_speech(text, reply) or vl.strip_echo_prefix(text, reply) or None
        # Only audio that began before the reply finished can be its echo, so a short answer that repeats the question's words still gets through.
        if reply and began_at < float(spoke.get("until") or spoke.get("at") or 0) + 1 and (
                echo_of_reply(text, reply) or vl.is_trailing_echo(text, reply)):
            return None
        return text

    # -- main loop -----------------------------------------------------------
    def step(self):
        self.refresh()
        try:
            self.open_or_close_mic()
            self.read_mic()
        except HelperFailed as e:
            self.use_plain_mic(str(e))
        self.write_status()

    def open_or_close_mic(self):
        device = self.cfg.get("input_device", "")
        if isinstance(self.mic, Voiceio) and device:
            self.use_plain_mic("voiceio records only the default input, and /listen mic chose another")
        if hasattr(self.mic, "want_device") and self.mic.want_device != device:
            self.mic.close()
            self.mic.want_device = device

        want = self.want_mic()
        if want and not self.mic.is_open:
            self.mic.open()
            log(self.d, f"mic open: {getattr(self.mic, 'device_name', '') or 'default input'}")
        elif not want and self.mic.is_open and not self.reply_playing():
            self.mic.close()
            self.seg = self.new_segmenter()
            log(self.d, f"mic closed ({self.why_mic_unwanted()})")

    def read_mic(self):
        if not self.mic.is_open:
            time.sleep(0.25)
            return
        for frame in self.mic.frames():
            if len(frame) == FRAME_BYTES:
                self.handle_frame(frame)

    def use_plain_mic(self, why: str):
        log(self.d, f"using the plain microphone: {why}")
        self.mic.close()
        self.mic = self.fallback_mic(self.cfg.get("input_device", ""))


def acquire_lock(d: str):
    """Only one listener per Mac, even with several Claude Code sessions open."""
    f = open(os.path.join(d, "listener.lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def main():
    d = vl.voice_dir()
    if "--warmup" in sys.argv:
        warm_up(d, vl.load_config(d))
        return
    lock = None
    while lock is None:  # another session owns the mic; wait our turn
        lock = acquire_lock(d)
        if lock is None:
            time.sleep(5)
    cfg = vl.load_config(d)
    vad, new_segmenter = speech_detection(d, cfg)
    listener = Listener(d, mic=choose_mic(d, cfg), vad=vad, new_segmenter=new_segmenter)
    if cfg["engine"] == "parakeet":
        listener.current_transcriber()  # builds and loads Parakeet in the background before anyone speaks
    if listener.cfg["double_tap"]:
        RightOptionPoller(listener.double_tap.set).start()
    log(d, f"listener started, mode={listener.cfg['mode']}, turn detection {cfg['turn_detection']}, "
           f"engine {cfg['engine']}")
    while True:
        try:
            listener.step()
        except Exception as e:
            listener.error = f"{type(e).__name__}: {e}"
            log(d, traceback.format_exc())
            if "crash" not in listener.told:
                listener.told.add("crash")
                tell_claude(f"The voice listener hit an error and is retrying: {listener.error}. "
                            "Details are in ~/.quickhands/voice/listener.log.")
            try:
                listener.mic.close()
            except Exception:
                pass
            time.sleep(3)


def warm_up(d: str, cfg: dict):
    """Fetch every model the listener may load, so the first utterance doesn't wait for a download."""
    Transcriber(cfg["model"], d)
    speech_detection(d, cfg)
    if cfg["engine"] == "parakeet" and sys.platform == "darwin":
        try:
            TranscribeHelper(start_transcribe_helper(d), d, ParakeetTranscriber.ready_timeout).close()
        except (HelperFailed, OSError) as e:
            print(f"parakeet is unavailable, whisper will transcribe: {e}")
    print("speech models ready")


if __name__ == "__main__":
    main()
