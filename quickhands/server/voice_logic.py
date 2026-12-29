"""Pure logic for quickhands voice: config, wake words, when to deliver speech,
utterance segmentation and the inbox. No audio or OS calls, so it tests anywhere.

Files (all under ~/.quickhands/voice, or $QUICKHANDS_HOME/voice):
  config.json     what /listen sets: mode, wake words, model, session on/off
  status.json     what the listener is doing right now (read by the mod's status line)
  claude.json     whether Claude is mid-turn (written by the mod)
  speaking.json   when the Mac's spoken reply sounds, from `at` to `until` (written by the speak tool)
  voiceio.sock    the listener's voiceio helper, which plays replies so the mic can cancel them
  inbox/*.json    heard and accepted utterances waiting for delivery
  claimed/*.json  utterances already handed to Claude
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable

# ------------------------------------------------------------------------ paths

def voice_dir() -> str:
    base = os.environ.get("QUICKHANDS_HOME") or os.path.expanduser("~/.quickhands")
    d = os.path.join(base, "voice")
    for sub in ("", "inbox", "claimed"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def voiceio_socket(d: str) -> str:
    return os.path.join(d, "voiceio.sock")


def read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: str, data) -> None:
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ----------------------------------------------------------------------- config

MODES = ("wake", "session", "off")
TURN_DETECTION = ("smart", "pause")
ENGINES = ("parakeet", "whisper")
DEFAULT_CONFIG = {
    "mode": "off",               # off until /quickhands; wake: say "Claude, …"; session: open mic during a session
    "wake_words": ["claude"],
    "follow_up_s": 20,           # after you address Claude, keep listening without the wake word
    "session_timeout_s": 180,    # session mode: end the session after this much quiet
    "engine": "parakeet",        # parakeet: Parakeet TDT on the Neural Engine; whisper: faster-whisper, also Parakeet's fallback
    "model": "small.en",         # faster-whisper model: tiny.en, base.en, small.en, medium.en, large-v3-turbo
    "sounds": True,
    "speak": True,               # read Claude's replies aloud; /listen speak off: Claude replies in text only
    "double_tap": True,          # double-tap right Option: start/stop a session, or open the follow-up window
    "session": {"active": False, "changed_at": 0},
    "input_device": "",          # microphone name (part of it is enough); empty = macOS default input
    "debug": False,              # keep the last 25 utterances as WAV files in voice/debug (local only)
    "auto_approve": False,       # set by /quickhands: quickhands' own tools run without prompts
    "owner_token": "",           # which Claude Code session owns voice (set by /quickhands in that session)
    "owner_session": "",         # that session's id, learned when it calls setup(claim=token)
    "turn_detection": "smart",   # smart: Smart Turn judges each pause; pause: a fixed 2 s pause ends an utterance
    "max_pause_s": 3,            # smart: this much silence ends an utterance even if Smart Turn says it's unfinished
    "continue_s": 4,             # speech starting this soon after a delivered piece is the rest of the same thought
}

OWNER_STALE_S = 8      # the owner session's mod heartbeats every ~2 s
INBOX_STALE_S = 90     # speech nobody picked up in this long is dropped


def load_config(d: str) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    user = read_json(os.path.join(d, "config.json"), {}) or {}
    for k, v in user.items():
        if k in cfg:
            cfg[k] = v
    if cfg["mode"] not in MODES:
        cfg["mode"] = "off"
    if cfg["turn_detection"] not in TURN_DETECTION:
        cfg["turn_detection"] = "smart"
    if cfg["engine"] not in ENGINES:
        cfg["engine"] = "parakeet"
    if isinstance(cfg["wake_words"], str):
        cfg["wake_words"] = [w.strip() for w in cfg["wake_words"].split(",") if w.strip()]
    return cfg


# ------------------------------------------------------------------- wake words

# What speech recognition tends to write when people say "Claude".
SOUNDALIKES = {
    "claude": ["claude", "claud", "clawed", "clawd", "cloud", "clod", "klod", "claude's", "clode"],
}
LEADERS = r"(?:hey|hi|ok|okay|yo|hello|um|uh|so|oh)"


def _alts(words) -> str:
    out = []
    for w in words:
        w = w.lower().strip()
        out += SOUNDALIKES.get(w, [w])
    return "|".join(sorted({re.escape(a) for a in out}, key=len, reverse=True))


class WakeMatcher:
    """Finds the wake word at the start or end of an utterance and strips it."""

    def __init__(self, words):
        alts = _alts(words)
        self.start = re.compile(rf"^\W*(?:{LEADERS}\W+){{0,2}}(?:{alts})\b[\s,.:;!?\-]*", re.I)
        self.end = re.compile(rf"[\s,]+(?:{alts})\W*$", re.I)

    def match(self, text: str) -> tuple[bool, str]:
        m = self.start.search(text)
        if m:
            return True, text[m.end():].strip()
        m = self.end.search(text)
        if m and m.start() > 0:
            return True, text[:m.start()].strip(" ,")
        return False, text.strip()


STOP_RE = re.compile(
    r"^\W*(?:(?:hey\W+)?\w+\W+)?(?:stop listening|go to sleep|that'?s all|we'?re done|end session)\W*$", re.I)

# Whisper says these on silence, coughs and room noise.
HALLUCINATIONS = {
    "", "you", "thank you", "thanks", "thanks for watching", "thank you for watching",
    "thank you very much", "thank you so much", "bye", "bye bye", "okay", "ok", "uh", "um", "hmm",
    "mm", "so", "oh", "i'm sorry", "sorry", "how are you", "how are you doing", "hello",
    "hi", "subtitles by the amara.org community", "please subscribe", "i'll see you next time",
}


INTERRUPT_WORDS = r"(?:stop|pause|wait|hold on|hang on|cancel|never ?mind)"


def parse_interrupt(text: str, wake_words=("claude",)) -> str | None:
    """The words after an interrupt word that opens `text` ("" if none), or None if it doesn't."""
    m = re.match(rf"^\W*(?:{LEADERS}\W+)?(?:(?:{_alts(wake_words)})\W+)?{INTERRUPT_WORDS}\b"
                 rf"[\s,.:;!?\-]*(.*)$", text.strip(), re.I | re.S)
    return m.group(1).strip() if m else None


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def is_repetitive(text: str) -> bool:
    """Whisper's tell when it's making things up: one short phrase over and over."""
    w = _norm(text).split()
    if len(w) < 4:
        return False
    for n in range(1, min(6, len(w) // 2) + 1):
        unit = w[:n]
        reps = len(w) // n
        if reps >= 2 and (unit * reps) == w[: n * reps] and len(w) - n * reps < n:
            return True
    return False


def is_noise(text: str, avg_logprob: float | None = None, no_speech_prob: float | None = None,
             compression_ratio: float | None = None) -> bool:
    t = _norm(text)
    if t in HALLUCINATIONS or not t:
        return True
    if is_repetitive(text):
        return True
    if no_speech_prob is not None and no_speech_prob > 0.5:
        return True
    if avg_logprob is not None and avg_logprob < -0.9:
        return True
    if compression_ratio is not None and compression_ratio > 2.4:
        return True
    return False


def sounds_like_a_person(avg_logprob: float | None, no_speech_prob: float | None) -> bool:
    """Confident enough to be the person and not leftover echo misheard as other words.

    Measured over voice processing: the person scores no_speech under 0.02, echo 0.15 or more.
    """
    if no_speech_prob is not None and no_speech_prob >= 0.1:
        return False
    return avg_logprob is None or avg_logprob > -0.45


# A misheard echo that ran past the reply's end scored 0.76, a real cut-in at most 0.64.
TRAILING_ECHO_SIMILARITY = 0.7
ECHO_SIMILARITY = 0.6     # 13:12:38's misheard echo scored 0.63, cut-ins like "wait a second" 0.54 at most
ECHO_LEVEL_DBFS = -38.0   # residual echo over live replies reached -38 dBFS (2026-12-15 log)
CUT_IN_MARGIN_DB = 8.0    # the person speaking at the Mac measured -21 dBFS, so -30 leaves room both ways


def why_probably_echo(text: str, reply: str, level_dbfs: float | None, avg_logprob: float | None,
                      no_speech_prob: float | None) -> str | None:
    """Why speech heard over an echo-cancelled reply is likely its leftover echo, or None if it's the person."""
    needed = ECHO_LEVEL_DBFS + CUT_IN_MARGIN_DB
    if level_dbfs is not None:
        # Loudness separates the two cleanly (person about -22 dBFS, echo about -38), the transcript doesn't.
        return f"too quiet, {level_dbfs:.1f} dBFS under {needed:.1f}" if level_dbfs < needed else None

    if not sounds_like_a_person(avg_logprob, no_speech_prob):
        return f"unsure, logprob={avg_logprob}, no_speech={no_speech_prob}"

    similarity = similarity_to_reply(text, reply)
    if similarity >= ECHO_SIMILARITY:
        return f"sounds like the reply, similarity {similarity:.2f}"
    return None


def similarity_to_reply(heard: str, reply: str) -> float:
    """How closely `heard` spells out some stretch of `reply`, from 0 to 1, tolerant of misheard words.

    Under three words it's 0: at that length "stop" already reads like "step".
    """
    heard_words, reply_words = _norm(heard).split(), _norm(reply).split()
    if len(heard_words) < 3 or not reply_words:
        return 0.0

    heard_text, best = " ".join(heard_words), 0.0
    for size in range(len(heard_words) - 2, len(heard_words) + 3):
        for start in range(max(1, len(reply_words) - size + 1)):
            stretch = " ".join(reply_words[start:start + size])
            best = max(best, difflib.SequenceMatcher(None, heard_text, stretch).ratio())
    return best


def speech_level_dbfs(pcm: bytes, voiced: list[bool] | None = None, frame_bytes: int = 960) -> float:
    """Loudness of int16 audio in dBFS, counting only the 30 ms frames flagged as `voiced` (all if None)."""
    import numpy as np

    samples = np.frombuffer(pcm[:len(pcm) - len(pcm) % frame_bytes], dtype=np.int16) / 32768.0
    frames = samples.reshape(-1, frame_bytes // 2)
    if voiced is not None:
        mask = np.array((list(voiced) + [False] * len(frames))[:len(frames)], dtype=bool)
        frames = frames[mask] if mask.any() else frames
    power = float((frames ** 2).mean()) if frames.size else 0.0
    return 10 * math.log10(power + 1e-14)


# --------------------------------------------------------------------- the gate

@dataclass
class Decision:
    deliver: bool = False
    text: str = ""
    why: str = ""                # wake | follow-up | session | ignored | noise | probably echo | stop | wake-only
    sound: str | None = None     # which cue to play: "listening", "sent", "stopped"
    reason: str = ""             # why it's probably echo, with the scores that said so
    interrupt: bool = False      # cut Claude off: stop its turn or its spoken reply
    continues: bool = False      # the rest of the thought delivered just before


@dataclass
class Gate:
    """Decides what to do with each transcribed utterance."""
    mode: str = "wake"
    follow_up_s: float = 20
    session_timeout_s: float = 180
    continue_s: float = 4
    thought_ended_at: float | None = None   # end of the last delivered piece, while a pause may still continue it
    matcher: WakeMatcher = field(default_factory=lambda: WakeMatcher(["claude"]))
    conversation_until: float = 0.0   # wake mode: follow-up window
    session_active: bool = False
    session_last_speech: float = 0.0
    claude_busy: bool = False
    _words: tuple = ("claude",)

    def configure(self, cfg: dict, now: float) -> str | None:
        """Apply config; returns a cue to play if the session state changed."""
        self.mode = cfg["mode"]
        self.follow_up_s = float(cfg["follow_up_s"])
        self.session_timeout_s = float(cfg["session_timeout_s"])
        self.continue_s = float(cfg["continue_s"])
        words = tuple(cfg["wake_words"]) or ("claude",)
        if words != self._words:
            self._words, self.matcher = words, WakeMatcher(words)
        want = bool((cfg.get("session") or {}).get("active")) and self.mode == "session"
        if want != self.session_active:
            self.session_active = want
            self.session_last_speech = now
            return "listening" if want else "stopped"
        return None

    def set_claude(self, busy: bool, now: float):
        """Keep a conversation open while Claude works on what you asked."""
        if self.conversation_until > 0 and (busy or self.claude_busy):
            self.conversation_until = max(self.conversation_until, now + self.follow_up_s)
        self.claude_busy = busy

    def note_spoken(self, until: float):
        """After a spoken reply, the person can answer without the wake word."""
        if self.mode == "wake":
            self.conversation_until = max(self.conversation_until, until + self.follow_up_s)

    def open_conversation(self, now: float):
        self.conversation_until = now + self.follow_up_s

    def conversation_open(self, now: float) -> bool:
        return now < self.conversation_until

    def tick(self, now: float) -> str | None:
        """Time-based changes. Returns 'session-timeout' when a quiet session ends."""
        if self.session_active and now - self.session_last_speech > self.session_timeout_s:
            self.session_active = False
            return "session-timeout"
        return None

    def decide(self, text: str, now: float, avg_logprob=None, no_speech_prob=None,
               compression_ratio=None, speaking: bool = False, barge_in: bool = False,
               reply: str = "", level_dbfs: float | None = None, began_at: float | None = None,
               ended_at: float | None = None) -> Decision:
        """barge_in: the mic can't hear the Mac's reply, so speech during it is the person cutting in.

        reply and level_dbfs: the reply playing and the speech's loudness, to tell leftover echo from the person.
        began_at and ended_at: when the person started and stopped speaking. A long answer begun inside the
        reply window still counts, and speech begun soon after a delivered piece continues it.
        """
        decision = self._decide(text, now, avg_logprob, no_speech_prob, compression_ratio, speaking, barge_in,
                                reply, level_dbfs, now if began_at is None else min(began_at, now))
        self._follow_thought(decision, now if ended_at is None else ended_at)
        return decision

    def _follow_thought(self, decision: Decision, ended_at: float):
        if decision.deliver:
            self.thought_ended_at = ended_at
        elif decision.why in ("stop", "interrupt"):
            self.thought_ended_at = None

    def _decide(self, text: str, now: float, avg_logprob, no_speech_prob, compression_ratio, speaking: bool,
                barge_in: bool, reply: str, level_dbfs: float | None, began_at: float) -> Decision:
        window_open = self.conversation_open(began_at)
        if self.mode == "off":
            return Decision(why="ignored")
        if is_noise(text, avg_logprob, no_speech_prob, compression_ratio):
            return Decision(why="noise")
        if barge_in and (reason := why_probably_echo(text, reply, level_dbfs, avg_logprob, no_speech_prob)):
            return Decision(why="probably echo", reason=reason)
        addressed, rest = self.matcher.match(text)

        if STOP_RE.match(text.strip()) and (addressed or self.session_active or window_open):
            self.conversation_until = 0
            self.session_active = False
            return Decision(why="stop", sound="stopped")

        after = None if STOP_RE.match(text.strip()) else parse_interrupt(text, self._words)
        if after is not None and (self.claude_busy or speaking):
            self.open_conversation(now)
            if not self.claude_busy and not after:  # a bare "hold on" only silences the reply
                return Decision(why="interrupt", interrupt=True)
            return Decision(True, text.strip(), "interrupt", "sent", interrupt=True)
        if speaking and not barge_in:  # the mic hears the Mac too, so only an interrupt gets through
            return Decision(why="ignored")

        continues = continues_thought(began_at, self.thought_ended_at, self.continue_s)
        decision = self._decide_by_mode(text, now, addressed, rest, window_open or continues)
        decision.continues = decision.deliver and continues
        if barge_in and decision.deliver:
            decision.interrupt = self.claude_busy
        return decision

    def _decide_by_mode(self, text: str, now: float, addressed: bool, rest: str, window_open: bool) -> Decision:
        if self.mode == "session":
            if not self.session_active:
                return Decision(why="ignored")
            self.session_last_speech = now
            return Decision(True, rest if addressed else text.strip(), "session", "sent")

        # wake mode
        if addressed:
            self.open_conversation(now)
            if not rest or is_noise(rest):
                return Decision(why="wake-only", sound="listening")
            return Decision(True, rest, "wake", "sent")
        if window_open:
            self.open_conversation(now)
            return Decision(True, text.strip(), "follow-up", "sent")
        return Decision(why="ignored")


def continues_thought(began_at: float, thought_ended_at: float | None, continue_s: float) -> bool:
    """Speech begun within `continue_s` of the last delivered piece's end is the rest of that thought."""
    return thought_ended_at is not None and began_at - thought_ended_at <= continue_s


# ------------------------------------------------------------------- segmenter

@dataclass
class Segmenter:
    """Cuts a stream of 30 ms frames into utterances using per-frame speech flags.

    Anything long enough to start an utterance is kept: a spoken "yes" is only about 270 ms of speech.
    With `is_turn_complete`, each pause of `turn_pause` frames asks it whether the person has finished.
    """
    start_frames: int = 6        # this many speech frames in the last `window` start an utterance
    window: int = 10
    end_silence: int = 67        # ~2 s of silence ends it, so a thinking pause doesn't cut a long thought short
    max_frames: int = 2000       # ~60 s hard cap
    is_turn_complete: Callable[[bytes], bool] | None = None   # given the utterance so far
    turn_pause: int = 7          # ~200 ms
    voiced: list = field(default_factory=list)   # per-frame speech flags of the utterance last returned
    _ring: list = field(default_factory=list)
    _buf: list = field(default_factory=list)
    _flags: list = field(default_factory=list)
    _in: bool = False
    _silence: int = 0

    def feed(self, frame: bytes, is_speech: bool) -> bytes | None:
        if not self._in:
            self._ring.append((frame, is_speech))
            if len(self._ring) > self.window:
                self._ring.pop(0)
            if sum(s for _, s in self._ring) >= self.start_frames:
                self._in = True
                self._buf = [f for f, _ in self._ring]
                self._flags = [s for _, s in self._ring]
                self._silence = 0
                self._ring = []
            return None
        self._buf.append(frame)
        self._flags.append(is_speech)
        self._silence = 0 if is_speech else self._silence + 1

        if self._silence >= self.end_silence or len(self._buf) >= self.max_frames or self._turn_is_over():
            out, self.voiced = b"".join(self._buf), self._flags
            self._in, self._buf, self._flags, self._silence = False, [], [], 0
            return out
        return None

    def _turn_is_over(self) -> bool:
        return (self.is_turn_complete is not None and self._silence == self.turn_pause
                and self.is_turn_complete(b"".join(self._buf)))

    @property
    def active(self) -> bool:
        return self._in


# ------------------------------------------------------------- noise floor

@dataclass
class NoiseGate:
    """Adaptive loudness gate: a frame counts as speech only if the VAD says so AND it's
    clearly louder than the room's background level, which it keeps learning."""
    ratio: float = 2.5
    min_rms: float = 250.0
    floor: float = 200.0
    alpha: float = 0.02

    def __call__(self, rms: float, vad_says_speech: bool) -> bool:
        loud = rms > max(self.min_rms, self.floor * self.ratio)
        if not (vad_says_speech and loud):
            self.floor = (1 - self.alpha) * self.floor + self.alpha * rms  # learn the background
        return vad_says_speech and loud


# ---------------------------------------------------------------- double tap

@dataclass
class DoubleTap:
    """Detects two quick presses of a key from polled up/down state."""
    window: float = 0.45
    max_hold: float = 0.35
    _down_at: float | None = None
    _last_tap: float = -1e9

    def feed(self, now: float, pressed: bool) -> bool:
        if pressed and self._down_at is None:
            self._down_at = now
        elif not pressed and self._down_at is not None:
            held, self._down_at = now - self._down_at, None
            if held > self.max_hold:
                self._last_tap = -1e9
                return False
            if now - self._last_tap <= self.window:
                self._last_tap = -1e9
                return True
            self._last_tap = now
        return False


# --------------------------------------------------------------------- inbox

def enqueue(d: str, text: str, why: str, now: float | None = None, interrupt: bool = False,
            continues: bool = False) -> str:
    now = now or time.time()
    name = f"{now:.3f}-{os.getpid()}.json"
    item = {"text": text, "via": why, "at": now}
    if interrupt:
        item["interrupt"] = True
    if continues:
        item["continues"] = True
    write_json(os.path.join(d, "inbox", name), item)
    return name


def add_to_thought(d: str, name: str, text: str, why: str, now: float | None = None) -> str:
    """Append `text` to the waiting inbox item `name`, or if it was claimed already, queue `text` marked
    as continuing it. Returns the name of the item that now ends the thought."""
    path = os.path.join(d, "inbox", name)
    held = path + ".appending"
    try:
        os.rename(path, held)   # a claim renames the same file, so only one of the two can win
    except OSError:
        return enqueue(d, text, why, now, continues=True)

    item = read_json(held, {}) or {}
    item["text"] = f"{item.get('text', '')} {text}".strip()
    write_json(path, item)
    os.remove(held)
    return name


def claim_all(d: str, skip_interrupts: bool = False) -> list[dict]:
    """Atomically take every waiting utterance (rename wins once, even across processes).

    skip_interrupts leaves interrupt items for the mod, which stops Claude's turn for them.
    """
    inbox, claimed = os.path.join(d, "inbox"), os.path.join(d, "claimed")
    out = []
    try:
        names = sorted(n for n in os.listdir(inbox) if n.endswith(".json"))
    except OSError:
        return out
    for n in names:
        src, dst = os.path.join(inbox, n), os.path.join(claimed, n)
        if skip_interrupts and (read_json(src) or {}).get("interrupt"):
            continue
        try:
            os.rename(src, dst)
        except OSError:
            continue  # someone else took it
        item = read_json(dst)
        if item and item.get("text"):
            out.append(item)
    return out


YES_RE = re.compile(r"\b(yes|yeah|yep|yup|sure|do it|go ahead|go for it|confirm(?:ed)?|send it|"
                    r"approved?|affirmative|correct|please do|that'?s fine)\b", re.I)
NO_RE = re.compile(r"\b(no|nope|not|don'?t|do not|stop|cancel|wait|hold on|never ?mind)\b", re.I)
CLAIMED_KEEP_S = 600   # delivered speech is kept only long enough to check a spoken yes


def spoken_yes_since(d: str, since: float) -> bool:
    """Did the person say a clear yes (and no 'no') to Claude after `since`?"""
    claimed = os.path.join(d, "claimed")
    try:
        names = sorted(n for n in os.listdir(claimed) if not n.startswith("dropped-"))
    except OSError:
        return False
    for n in reversed(names):
        item = read_json(os.path.join(claimed, n)) or {}
        if item.get("at", 0) <= since:
            continue
        t = item.get("text", "")
        if YES_RE.search(t) and not NO_RE.search(t):
            return True
    return False


def interrupt_waiting(d: str, since: float) -> bool:
    """Has the person interrupted Claude since `since`, whether or not it was picked up yet?"""
    for sub in ("inbox", "claimed"):
        folder = os.path.join(d, sub)
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for n in names:
            item = read_json(os.path.join(folder, n)) or {}
            if item.get("interrupt") and float(item.get("at", 0)) >= since:
                return True
    return False


def listener_alive(d: str, now: float | None = None) -> bool:
    st = read_json(os.path.join(d, "status.json"), {}) or {}
    return (now or time.time()) - float(st.get("updated_at", 0)) < 10 and st.get("mode") != "off"


# ------------------------------------------------------------- session owner

def owner_alive(d: str, now: float | None = None) -> bool:
    """Is a Claude Code session that ran /quickhands still open and holding voice?"""
    cfg = load_config(d)
    hb = read_json(os.path.join(d, "owner.json"), {}) or {}
    return bool(cfg["owner_token"]) and hb.get("token") == cfg["owner_token"] \
        and (now or time.time()) - float(hb.get("at", 0)) < OWNER_STALE_S


def is_owner_session(d: str, session_id: str | None) -> bool:
    cfg = load_config(d)
    return bool(session_id) and cfg["owner_session"] == session_id


def drop_stale(d: str, now: float | None = None) -> int:
    """Move inbox items nobody delivered in time to claimed/ (as dropped)."""
    now = now or time.time()
    inbox, n = os.path.join(d, "inbox"), 0
    try:
        names = os.listdir(inbox)
    except OSError:
        return 0
    for name in names:
        item = read_json(os.path.join(inbox, name), {}) or {}
        if now - float(item.get("at", now)) > INBOX_STALE_S:
            try:
                os.rename(os.path.join(inbox, name), os.path.join(d, "claimed", "dropped-" + name))
                n += 1
            except OSError:
                pass
    return n


def prune_claimed(d: str, now: float | None = None) -> None:
    """Delete delivered and dropped speech older than CLAIMED_KEEP_S."""
    now = now or time.time()
    claimed = os.path.join(d, "claimed")
    try:
        names = os.listdir(claimed)
    except OSError:
        return
    for name in names:
        path = os.path.join(claimed, name)
        try:
            if now - os.path.getmtime(path) > CLAIMED_KEEP_S:
                os.remove(path)
        except OSError:
            pass


# ------------------------------------------------------------------- speaking

def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def strip_echo_prefix(heard: str, spoken: str) -> str:
    """`heard` without the leading words that are the Mac's own reply ("" if it was all echo).

    The Mac's voice and the person's interrupt often arrive as one stretch of audio.
    """
    said = set(_words(spoken))
    for m in re.finditer(r"[A-Za-z0-9']+", heard):
        if m.group().lower() not in said:
            return heard[m.start():].strip()
    return ""


def interrupt_in_speech(heard: str, spoken: str) -> str | None:
    """`heard` from its first interrupt word that the Mac's reply doesn't say itself, or None.

    Short pieces cut while the Mac talks mix its (often misheard) words with the person's.
    """
    said = " " + " ".join(_words(spoken)) + " "
    for m in re.finditer(rf"\b{INTERRUPT_WORDS}\b", heard, re.I):
        if f" {' '.join(_words(m.group()))} " not in said:
            return heard[m.start():].strip()
    return None


def is_loud_echo(heard: str, spoken: str) -> bool:
    """Leftover echo that voice processing let through: at least three words, nearly all from the reply."""
    h, said = _words(heard), set(_words(spoken))
    return len(h) >= 3 and sum(w in said for w in h) >= 0.8 * len(h)


def is_trailing_echo(heard: str, spoken: str) -> bool:
    """A long stretch of the reply, misheard: a short answer can echo the question's words and still be meant."""
    return len(_words(heard)) >= 6 and similarity_to_reply(heard, spoken) >= TRAILING_ECHO_SIMILARITY


def is_echo(heard: str, spoken: str) -> bool:
    """Did the mic just pick up the Mac's own spoken reply?"""
    h, s = _words(heard), _words(spoken)
    if not h or not s:
        return False
    sset = set(s)
    overlap = sum(1 for w in h if w in sset) / len(h)
    return overlap >= 0.6 and len(h) >= 2 or (len(h) == 1 and h[0] in sset and len(s) <= 3)


def speaking_info(d: str) -> dict:
    return read_json(os.path.join(d, "speaking.json"), {}) or {}


def speaking_until(d: str) -> float:
    return float(speaking_info(d).get("until", 0))


def estimate_speech_seconds(text: str, rate_wpm: int = 200) -> float:
    words = max(1, len(text.split()))
    return words / (rate_wpm / 60) + 0.6
