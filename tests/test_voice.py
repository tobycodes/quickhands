import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import voice_logic as vl  # noqa: E402
from fake_voiceio import FakeVoiceio, short_vdir  # noqa: E402,F401

FRAME = b"\x01\x00" * 480  # 30 ms of non-silent int16 audio
LOUD_FRAME = (3000).to_bytes(2, "little", signed=True) * 480    # -20.8 dBFS, a person talking
PAUSE = vl.Segmenter().end_silence + 5          # frames of silence that end an utterance
QUIET_FRAME = (200).to_bytes(2, "little", signed=True) * 480    # -44.3 dBFS, residual echo


@pytest.fixture()
def vdir(tmp_path, monkeypatch):
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))
    return vl.voice_dir()


# ------------------------------------------------------------------ wake words

@pytest.mark.parametrize("said,addressed,rest", [
    ("Claude, open Safari.", True, "open Safari."),
    ("Hey Claude open my email", True, "open my email"),
    ("OK, Claude: what's on my calendar?", True, "what's on my calendar?"),
    ("Cloud, play some music", True, "play some music"),       # common mishearing
    ("Clawed, new note", True, "new note"),
    ("open the downloads folder, Claude", True, "open the downloads folder"),
    ("Claude.", True, ""),
    ("I was talking to Claude yesterday about it", False, "I was talking to Claude yesterday about it"),
    ("the cloud bill is due", False, "the cloud bill is due"),
    ("Claudette is here", False, "Claudette is here"),
])
def test_wake_matcher(said, addressed, rest):
    assert vl.WakeMatcher(["claude"]).match(said) == (addressed, rest)


def test_custom_wake_word():
    m = vl.WakeMatcher(["jarvis"])
    assert m.match("Jarvis, lights") == (True, "lights")
    assert m.match("Claude, lights")[0] is False


def test_noise_filter():
    assert vl.is_noise("Thank you.")
    assert vl.is_noise("  ")
    assert vl.is_noise("open safari", no_speech_prob=0.9)
    assert vl.is_noise("open safari", avg_logprob=-1.4)
    assert not vl.is_noise("open safari", avg_logprob=-0.3, no_speech_prob=0.1)


# ------------------------------------------------------------------------ gate

def cfg(**kw):
    c = json.loads(json.dumps(vl.DEFAULT_CONFIG))
    c.update(kw)
    return c


def test_wake_mode_flow():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    assert g.decide("what time is it", 1).why == "ignored"           # not addressed
    d = g.decide("Claude, open Notes", 2)
    assert d.deliver and d.text == "open Notes" and d.why == "wake"
    d = g.decide("make a new note called groceries", 10)              # follow-up, no wake word
    assert d.deliver and d.why == "follow-up"
    assert g.decide("random tv chatter", 10 + 21).why == "ignored"    # window closed
    d = g.decide("Claude", 40)                                        # wake word alone
    assert not d.deliver and d.why == "wake-only" and d.sound == "listening"
    assert g.decide("open safari", 45).deliver                        # within the window


def test_conversation_stays_open_while_claude_works():
    g = vl.Gate()
    g.configure(cfg(mode="wake", follow_up_s=20), 0)
    g.decide("Claude, rename these files", 0)
    g.set_claude(True, 5)
    g.set_claude(True, 60)        # a long task
    assert g.conversation_open(70)
    g.set_claude(False, 90)       # done: 20 more seconds
    assert g.conversation_open(105) and not g.conversation_open(111)
    assert g.decide("no, the other one", 100).deliver


def test_busy_claude_does_not_open_unaddressed_window():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    g.set_claude(True, 1)
    assert g.decide("is the oven on?", 2).why == "ignored"


def test_stop_listening():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    g.decide("Claude, open mail", 1)
    d = g.decide("stop listening", 3)
    assert d.why == "stop" and not d.deliver and not g.conversation_open(4)
    assert g.decide("stop listening", 50).why == "ignored"   # unaddressed, window closed


def test_session_mode():
    g = vl.Gate()
    assert g.configure(cfg(mode="session"), 0) is None
    assert g.decide("open safari", 1).why == "ignored"        # no session yet
    assert g.configure(cfg(mode="session", session={"active": True}), 2) == "listening"
    d = g.decide("open safari", 3)
    assert d.deliver and d.text == "open safari"
    assert g.decide("Claude, and the downloads", 4).text == "and the downloads"
    assert g.tick(4 + 179) is None
    assert g.tick(4 + 181) == "session-timeout" and not g.session_active


def test_off_mode():
    g = vl.Gate()
    g.configure(cfg(mode="off"), 0)
    assert g.decide("Claude, open safari", 1).why == "ignored"


# ------------------------------------------------------------------ segmenter

def test_segmenter_cuts_utterances():
    s = vl.Segmenter()
    out = []
    pattern = [False] * 20 + [True] * 40 + [False] * PAUSE + [True] * 3 + [False] * PAUSE
    for sp in pattern:
        r = s.feed(FRAME, sp)
        if r:
            out.append(r)
    assert len(out) == 1                       # the 3-frame blip is dropped
    assert len(out[0]) // len(FRAME) >= 40     # includes pre-roll and trailing silence


def test_segmenter_keeps_a_thought_across_a_one_and_a_half_second_pause():
    s = vl.Segmenter()
    thought = [True] * 40 + [False] * 50 + [True] * 40 + [False] * PAUSE
    assert len([r for r in (s.feed(FRAME, sp) for sp in thought) if r]) == 1


def test_segmenter_hard_cap():
    s = vl.Segmenter(max_frames=50)
    outs = [r for r in (s.feed(FRAME, True) for _ in range(200)) if r]
    assert len(outs) >= 3


def test_segmenter_keeps_a_one_word_answer():
    s = vl.Segmenter()
    yes = [False] * 20 + [True] * 9 + [False] * PAUSE  # a spoken "yes": about 270 ms the VAD calls speech
    assert [r for r in (s.feed(FRAME, sp) for sp in yes) if r]


def test_double_tap():
    dt = vl.DoubleTap()
    seq = [(0.00, True), (0.08, False), (0.20, True), (0.28, False)]
    assert [dt.feed(t, p) for t, p in seq] == [False, False, False, True]
    dt = vl.DoubleTap()
    seq = [(0.0, True), (0.08, False), (1.0, True), (1.08, False)]   # too slow
    assert not any(dt.feed(t, p) for t, p in seq)
    dt = vl.DoubleTap()
    seq = [(0.0, True), (0.9, False), (1.0, True), (1.08, False)]    # first press held
    assert not any(dt.feed(t, p) for t, p in seq)


# ---------------------------------------------------------------------- inbox

def test_inbox_claim_once(vdir):
    vl.enqueue(vdir, "open safari", "wake", 100.0)
    vl.enqueue(vdir, "then mail", "follow-up", 101.0)
    a = vl.claim_all(vdir)
    assert [i["text"] for i in a] == ["open safari", "then mail"]
    assert vl.claim_all(vdir) == []


def test_spoken_yes(vdir):
    vl.enqueue(vdir, "yes, send it", "follow-up", 200.0)
    vl.claim_all(vdir)
    assert vl.spoken_yes_since(vdir, 150)
    assert not vl.spoken_yes_since(vdir, 250)           # older than the request
    vl.enqueue(vdir, "no, don't send it", "follow-up", 300.0)
    vl.claim_all(vdir)
    assert not vl.spoken_yes_since(vdir, 250)
    vl.enqueue(vdir, "I'm not sure", "follow-up", 400.0)
    vl.claim_all(vdir)
    assert not vl.spoken_yes_since(vdir, 350)


def test_dropped_speech_is_not_a_yes(vdir):
    vl.enqueue(vdir, "yes", "follow-up", time.time() - vl.INBOX_STALE_S - 5)
    vl.drop_stale(vdir)
    assert not vl.spoken_yes_since(vdir, 0)


def test_old_claimed_speech_is_pruned(vdir):
    vl.enqueue(vdir, "yes", "follow-up")
    vl.claim_all(vdir)
    vl.prune_claimed(vdir)
    assert os.listdir(os.path.join(vdir, "claimed"))
    vl.prune_claimed(vdir, time.time() + vl.CLAIMED_KEEP_S + 5)
    assert os.listdir(os.path.join(vdir, "claimed")) == []


def test_config_defaults_and_bad_values(vdir):
    vl.write_json(os.path.join(vdir, "config.json"), {"mode": "banana", "wake_words": "claude, jarvis", "x": 1})
    c = vl.load_config(vdir)
    assert c["mode"] == "off" and c["wake_words"] == ["claude", "jarvis"] and "x" not in c


# ------------------------------------------------------------- listener e2e

def make_owner(vdir, at, mode="wake", session="sess-A"):
    cfg = vl.read_json(os.path.join(vdir, "config.json"), {}) or {}
    cfg.update({"mode": mode, "owner_token": "tok-A", "owner_session": session, "auto_approve": True})
    vl.write_json(os.path.join(vdir, "config.json"), cfg)
    vl.write_json(os.path.join(vdir, "owner.json"), {"token": "tok-A", "at": at})

class FakeMic:
    def __init__(self):
        self.is_open = False
        self.pending = []
        self.opened = 0
        self.backlog = 0.0

    def open(self):
        self.is_open = True
        self.opened += 1

    def close(self):
        self.is_open = False

    def frames(self, timeout=0.05):
        out, self.pending = self.pending, []
        return out

    def queued_seconds(self):
        return self.backlog


class ScriptedTranscriber:
    def __init__(self, lines, scores=(-0.2, 0.05)):
        self.name = "small.en"
        self.lines = list(lines)
        self.scores = scores

    def __call__(self, pcm):
        return self.lines.pop(0), *self.scores


def speech(n=40, frame=FRAME):
    return [frame] * n + [b"\x00\x00" * 480] * PAUSE


def test_mic_stays_closed_until_quickhands(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.step(); L.step()
    assert mic.opened == 0 and vl.read_json(os.path.join(vdir, "status.json"))["mode"] == "off"


def test_listener_end_to_end(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, 1000.0)
    mic = FakeMic()
    tr = ScriptedTranscriber(["what's for dinner", "Claude, open Safari", "and go to the news"])
    vad = lambda f: any(f)  # noqa: E731
    clock = [1000.0]
    L = listen.Listener(vdir, mic=mic, vad=vad, transcriber_factory=lambda m: tr, clock=lambda: clock[0])
    for _ in range(3):
        mic.pending = speech()
        L.step()
        clock[0] += 10   # far enough apart that each piece is its own request
        vl.write_json(os.path.join(vdir, "owner.json"), {"token": "tok-A", "at": clock[0]})
    texts = [i["text"] for i in vl.claim_all(vdir)]
    assert texts == ["open Safari", "and go to the news"]
    st = vl.read_json(os.path.join(vdir, "status.json"))
    assert st["mode"] == "wake" and st["mic_open"] and st["last_heard"] == "and go to the news"


def test_listener_session_mode_closes_mic(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600, mode="session")
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(["open mail", "stop listening"]))
    L.step()
    assert not mic.is_open                       # no session: mic stays closed
    L.double_tap.set()                           # double-tap right Option
    L.step(); L.step()
    assert mic.is_open and L.gate.session_active
    mic.pending = speech(); L.step()
    mic.pending = speech(); L.step()             # "stop listening"
    L.step()
    assert not L.gate.session_active and not mic.is_open
    assert [i["text"] for i in vl.claim_all(vdir)] == ["open mail"]


def test_listener_speech_during_reply_only_interrupts(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    say = subprocess.Popen(["sleep", "30"])
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Sure, I'll open it", "at": time.time(), "pid": say.pid})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["Claude, this is the Mac talking", "hold on, open Mail"]))
    mic.pending = speech(); L.step()
    mic.pending = speech(); L.step()
    items = vl.claim_all(vdir)
    assert [(i["text"], i.get("interrupt")) for i in items] == [("hold on, open Mail", True)]
    assert vl.speaking_until(vdir) == 0
    assert say.wait(timeout=2) is not None   # the reply was cut off


def test_listener_ignores_echo_with_an_interrupt_word(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Wait for the build, then I'll check", "at": time.time()})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["wait for the build then I'll check"]))
    mic.pending = speech(); L.step()
    assert vl.claim_all(vdir) == []


def test_listener_opens_window_after_reply(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() - 1, "text": "Done.", "at": time.time() - 3})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(["open Safari"]))
    mic.pending = speech(); L.step()
    assert [i["text"] for i in vl.claim_all(vdir)] == ["open Safari"]


def test_listener_flags_silent_mic(vdir, monkeypatch, capsys):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    clock = [0.0]
    L = listen.Listener(vdir, mic=FakeMic(), vad=lambda f: False,
                        transcriber_factory=lambda m: None, clock=lambda: clock[0])
    for i in range(400):  # 12 s of digital silence
        clock[0] = i * 0.03
        L.handle_frame(b"\x00\x00" * 480)
    assert "microphone" in capsys.readouterr().out.lower()


# --------------------------------------------------------------------- hooks

def run_hook(script, payload, env):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "hooks", script)], input=json.dumps(payload),
                       capture_output=True, text=True, env={**os.environ, **env})
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout) if p.stdout.strip() else None


def test_voice_inject_hook(vdir, tmp_path):
    env = {"QUICKHANDS_HOME": str(tmp_path)}
    make_owner(vdir, time.time())
    ev = {"hook_event_name": "PostToolUse", "session_id": "sess-A"}
    assert run_hook("voice_inject.py", ev, env) is None
    vl.enqueue(vdir, "no, the blue one", "follow-up")
    out = run_hook("voice_inject.py", ev, env)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "the blue one" in ctx and out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert run_hook("voice_inject.py", ev, env) is None


ACT = "mcp__plugin_quickhands_screen__act"
LOOK = "mcp__plugin_quickhands_screen__look"


def guard(tmp_path, tool, tool_input, state=None):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "state.json").write_text(json.dumps(state or {}))
    out = run_hook("guard.py", {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input,
                                "session_id": "sess-A"},
                   {"QUICKHANDS_HOME": str(tmp_path), "CLAUDE_PLUGIN_DATA": str(data)})
    return out["hookSpecificOutput"] if out else None


def test_guard_auto_approve_and_spoken_yes(vdir, tmp_path):
    send = {"elements": {"e1": {"label": "Send", "role": "AXButton"}}, "frontmost": "Mail"}
    # before /quickhands: no auto-approve, risky asks in the terminal
    assert guard(tmp_path, LOOK, {}) is None
    assert guard(tmp_path, ACT, {"actions": [{"click": "e1"}]}, send)["permissionDecision"] == "ask"
    # after /quickhands in this session
    vl.write_json(os.path.join(vdir, "config.json"),
                  {"mode": "wake", "auto_approve": True, "owner_token": "tok-A", "owner_session": "sess-A"})
    assert guard(tmp_path, LOOK, {})["permissionDecision"] == "allow"
    assert guard(tmp_path, ACT, {"actions": [{"key": "cmd+l"}]}, send)["permissionDecision"] == "allow"
    # voice not running: still ask in the terminal
    assert guard(tmp_path, ACT, {"actions": [{"click": "e1"}]}, send)["permissionDecision"] == "ask"
    # voice running: deny until a spoken yes
    vl.write_json(os.path.join(vdir, "status.json"), {"updated_at": time.time(), "mode": "wake"})
    d = guard(tmp_path, ACT, {"actions": [{"click": "e1"}]}, send)
    assert d["permissionDecision"] == "deny" and "speak" in d["permissionDecisionReason"]
    # claiming confirmed without a spoken yes doesn't work
    d = guard(tmp_path, ACT, {"actions": [{"click": "e1"}], "confirmed": True}, send)
    assert d["permissionDecision"] == "deny"
    # the person says yes
    time.sleep(0.01)
    vl.enqueue(vdir, "yes, send it", "follow-up")
    vl.claim_all(vdir)
    d = guard(tmp_path, ACT, {"actions": [{"click": "e1"}], "confirmed": True}, send)
    assert d["permissionDecision"] == "allow"


def test_spoken_yes_covers_only_the_batch_asked_about(vdir, tmp_path):
    send = {"elements": {"e1": {"label": "Send", "role": "AXButton"}}, "frontmost": "Mail"}
    vl.write_json(os.path.join(vdir, "config.json"),
                  {"mode": "wake", "auto_approve": True, "owner_token": "tok-A", "owner_session": "sess-A"})
    vl.write_json(os.path.join(vdir, "status.json"), {"updated_at": time.time(), "mode": "wake"})
    guard(tmp_path, ACT, {"actions": [{"click": "e1"}]}, send)
    time.sleep(0.01)
    vl.enqueue(vdir, "yes", "follow-up")
    vl.claim_all(vdir)
    other = {"actions": [{"type": "extra"}, {"click": "e1"}], "confirmed": True}
    assert guard(tmp_path, ACT, other, send)["permissionDecision"] == "deny"


def test_guard_asks_when_it_crashes(vdir, tmp_path):
    send = {"elements": {"e1": {"label": "Send", "role": "AXButton"}}, "frontmost": "Mail"}
    vl.write_json(os.path.join(vdir, "config.json"),
                  {"mode": "wake", "auto_approve": True, "owner_token": "tok-A", "owner_session": "sess-A"})
    vl.write_json(os.path.join(vdir, "status.json"), {"updated_at": time.time(), "mode": "wake"})
    guard(tmp_path, ACT, {"actions": [{"click": "e1"}]}, send)
    pending = vl.read_json(os.path.join(vdir, "pending.json"))
    vl.write_json(os.path.join(vdir, "pending.json"), {**pending, "at": "not a number"})
    d = guard(tmp_path, ACT, {"actions": [{"click": "e1"}], "confirmed": True}, send)
    assert d["permissionDecision"] == "ask"


# --------------------------------------------------------------- server tools

def test_speak_and_setup_tools(vdir, monkeypatch, tmp_path):
    monkeypatch.setenv("QUICKHANDS_BACKEND", "fake")
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(tmp_path / "data"))
    import importlib
    server = importlib.import_module("server")
    importlib.reload(server)
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "linux")   # on a Mac, speak() really talks and the live listener hears it
        out = server.speak("Opening Safari now")
    assert "Opening Safari" in out
    assert vl.speaking_until(vdir) > time.time()
    assert "Claude Code is running inside" in server.setup(request=False)

    vl.write_json(os.path.join(vdir, "config.json"), {"speak": False})
    os.remove(os.path.join(vdir, "speaking.json"))
    assert "Spoken replies are off" in server.speak("Opening Safari now")
    assert not os.path.exists(os.path.join(vdir, "speaking.json"))


# ----------------------------------------------------------- multi-session

def test_mic_closed_without_a_live_owner(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    clock = [5000.0]
    make_owner(vdir, 5000.0)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None,
                        clock=lambda: clock[0])
    L.step()
    assert mic.is_open
    clock[0] += vl.OWNER_STALE_S + 1          # the owner session was closed: no heartbeat
    L.step()
    assert not mic.is_open


def test_echo_of_own_reply_is_ignored(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": 0, "text": "Opening Safari, Claude here, say Claude to talk", "at": time.time()})
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(["say Claude to talk"]))
    mic.pending = speech(); L.step()
    assert vl.claim_all(vdir) == []


@pytest.mark.parametrize("heard,spoken,echo", [
    ("say Claude to talk", "Quickhands is ready, say Claude to talk", True),
    ("Quickhands is ready.", "Quickhands is ready.", True),
    ("Claude, open Safari", "Quickhands is ready.", False),
    ("ready", "Quickhands is ready.", True),
    ("yes", "Send the email to Dana?", False),
])
def test_is_echo(heard, spoken, echo):
    assert vl.is_echo(heard, spoken) is echo


def test_stale_speech_is_dropped(vdir):
    vl.enqueue(vdir, "old", "wake", time.time() - vl.INBOX_STALE_S - 5)
    vl.enqueue(vdir, "new", "wake", time.time())
    assert vl.drop_stale(vdir) == 1
    assert [i["text"] for i in vl.claim_all(vdir)] == ["new"]


def guard_s(tmp_path, tool, tool_input, sid, state=None):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "state.json").write_text(json.dumps(state or {}))
    out = run_hook("guard.py", {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input,
                                "session_id": sid},
                   {"QUICKHANDS_HOME": str(tmp_path), "CLAUDE_PLUGIN_DATA": str(data)})
    return out["hookSpecificOutput"] if out else None


SETUP = "mcp__plugin_quickhands_screen__setup"
SPEAK = "mcp__plugin_quickhands_screen__speak"


def test_only_the_owner_session_is_hands_free(vdir, tmp_path):
    vl.write_json(os.path.join(vdir, "config.json"),
                  {"mode": "wake", "auto_approve": True, "owner_token": "tok-A", "owner_session": ""})
    # session A claims voice through setup(claim=token)
    assert guard_s(tmp_path, SETUP, {"claim": "tok-A"}, "sess-A")["permissionDecision"] == "allow"
    assert vl.load_config(vdir)["owner_session"] == "sess-A"
    # a wrong token claims nothing
    guard_s(tmp_path, SETUP, {"claim": "nope"}, "sess-B")
    assert vl.load_config(vdir)["owner_session"] == "sess-A"
    # A: auto-approved and may speak
    assert guard_s(tmp_path, LOOK, {}, "sess-A")["permissionDecision"] == "allow"
    assert guard_s(tmp_path, SPEAK, {"text": "hi"}, "sess-A")["permissionDecision"] == "allow"
    # B: normal prompts, and not allowed to talk out loud
    assert guard_s(tmp_path, LOOK, {}, "sess-B") is None
    d = guard_s(tmp_path, SPEAK, {"text": "hi"}, "sess-B")
    assert d["permissionDecision"] == "deny" and "another" in d["permissionDecisionReason"]


def test_inject_only_in_owner_session(vdir, tmp_path):
    make_owner(vdir, time.time())
    env = {"QUICKHANDS_HOME": str(tmp_path)}
    vl.enqueue(vdir, "no, the blue one", "follow-up")
    assert run_hook("voice_inject.py", {"session_id": "sess-B"}, env) is None
    out = run_hook("voice_inject.py", {"session_id": "sess-A"}, env)
    assert "the blue one" in out["hookSpecificOutput"]["additionalContext"]


def test_inject_leaves_interrupts_for_the_mod(vdir, tmp_path):
    make_owner(vdir, time.time())
    vl.enqueue(vdir, "open Mail", "interrupt", interrupt=True)
    assert run_hook("voice_inject.py", {"session_id": "sess-A"}, {"QUICKHANDS_HOME": str(tmp_path)}) is None
    assert len(os.listdir(os.path.join(vdir, "inbox"))) == 1


# ----------------------------------------------------------- hallucinations

@pytest.mark.parametrize("text,noise", [
    ("How are you? How are you?", True),
    ("how are you how are you how are you", True),
    ("How are you?", True),
    ("Thank you. Thank you. Thank you.", True),
    ("Claude, how are you?", False),
    ("open safari and go to the news", False),
    ("yeah", False),                              # a spoken confirmation must survive
    ("go go go to the store", False),
])
def test_hallucination_filter(text, noise):
    assert vl.is_noise(text) is noise


def test_compression_ratio_flags_loops():
    assert vl.is_noise("open the settings", compression_ratio=3.1)


def test_noise_gate_learns_the_room():
    g = vl.NoiseGate()
    for _ in range(300):              # a noisy room: fan at rms 900, VAD fooled
        g(900, False)
    assert not g(1200, True)          # fan-level "speech" is rejected
    assert g(4000, True)              # a real voice well above the room passes
    assert not g(4000, False)         # loud but not voice-like


# ------------------------------------------------------------------ interrupts

@pytest.mark.parametrize("said, rest", [
    ("stop", ""), ("Stop, open Mail instead.", "open Mail instead."), ("hold on", ""),
    ("Claude, wait. Use the other file", "Use the other file"), ("um never mind", ""),
    ("don't stop the server", None), ("wait for the build to finish", "for the build to finish"),
    ("stopwatch app", None),
])
def test_parse_interrupt(said, rest):
    assert vl.parse_interrupt(said) == rest


def test_interrupt_only_while_busy_or_speaking():
    g = vl.Gate(mode="wake")
    assert not g.decide("stop, open Mail", 0).interrupt                  # idle: not an interrupt
    g.set_claude(True, 0)
    d = g.decide("stop, open Mail", 1)
    assert d.interrupt and d.deliver and d.text == "stop, open Mail"
    assert not g.decide("don't stop the server", 2).interrupt             # mid-sentence
    g2 = vl.Gate(mode="wake")
    assert g2.decide("hold on", 0, speaking=True).interrupt
    assert g2.decide("Claude, open Safari", 0, speaking=True).why == "ignored"


def test_spoken_reply_opens_the_follow_up_window():
    g = vl.Gate(mode="wake", follow_up_s=20)
    g.note_spoken(100)
    assert g.conversation_open(115) and not g.conversation_open(121)


def test_interrupt_items(vdir):
    vl.enqueue(vdir, "open Mail", "interrupt", 100.0, interrupt=True)
    vl.enqueue(vdir, "also this", "follow-up", 101.0)
    assert vl.interrupt_waiting(vdir, 50) and not vl.interrupt_waiting(vdir, 150)
    assert [i["text"] for i in vl.claim_all(vdir, skip_interrupts=True)] == ["also this"]
    assert [i["text"] for i in vl.claim_all(vdir)] == ["open Mail"]


def test_stop_listening_never_interrupts():
    g = vl.Gate(mode="wake")
    g.set_claude(True, 0)
    assert not g.decide("stop listening", 0).interrupt


def test_interrupt_keeps_the_whole_utterance():
    g = vl.Gate(mode="wake")
    g.set_claude(True, 0)
    assert g.decide("Stop the server", 0).text == "Stop the server"


def test_bare_interrupt_while_idle_only_cuts_speech():
    g = vl.Gate(mode="wake")
    d = g.decide("hold on", 0, speaking=True)
    assert d.interrupt and not d.deliver
    assert g.decide("hold on, open Notes", 1, speaking=True).deliver


@pytest.mark.parametrize("heard, spoken, left", [
    ("Okay I am opening Mail now hold on", "Okay, I am opening Mail now.", "hold on"),
    ("wait for the build then I'll check", "Wait for the build, then I'll check", ""),
    ("hold on, open Notes", "Okay, I am opening Mail now.", "hold on, open Notes"),
])
def test_strip_echo_prefix(heard, spoken, left):
    assert vl.strip_echo_prefix(heard, spoken) == left


def test_listener_hears_interrupt_running_into_the_reply(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Okay, I am opening Mail now.", "at": time.time()})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    heard = ["Okay, I am opening", "Mail now. Hold on, open Notes", "open Notes", "Notes", "x", "x"]
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(heard))
    mic.pending = speech(150); L.step()     # one unbroken stretch: the Mac's voice, then the person's
    items = vl.claim_all(vdir)
    assert items and items[0].get("interrupt")


def test_listener_ignores_echo_of_the_end_of_a_long_reply(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    reply = "Diffusion Policy draws the motion out of noise, and the install is running in the background."
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() - 2, "text": reply, "at": time.time() - 40})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["out of noise and the install is running in the background"]))
    mic.pending = speech(); L.step()
    assert vl.claim_all(vdir) == []


def test_listener_hears_an_answer_that_repeats_words_of_the_question(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    question = "Should I add it to your Google calendar, or to the Reminders app on this Mac?"
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() - 10, "text": question, "at": time.time() - 17})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["the Google calendar please"]))
    mic.pending = speech(); L.step()
    assert [m["text"] for m in vl.claim_all(vdir)] == ["the Google calendar please"]


def test_listener_cuts_short_pieces_even_mid_segment(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.step()
    for _ in range(20):
        L.handle_frame(FRAME)                # the Mac's voice has already opened a segment
    assert L.seg.active
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Okay, I am opening Mail now.", "at": time.time()})
    L.handle_frame(FRAME)
    assert L.seg.max_frames == 50


def test_listener_keeps_short_pieces_after_noticing_the_new_reply(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.step()
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Okay, I am opening Mail now.", "at": time.time()})
    L.handle_frame(FRAME)                    # the frame loop sees the reply before refresh does
    mic.pending = [FRAME] * 5; L.step()
    assert L.seg.max_frames == 50


def test_listener_hears_interrupt_amid_misheard_reply(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "Okay, I am opening Mail now.", "at": time.time()})
    vl.write_json(os.path.join(vdir, "claude.json"), {"busy": True})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["Okay I am openning Mal now stop"]))
    mic.pending = speech(); L.step()
    assert [(i["text"], i.get("interrupt")) for i in vl.claim_all(vdir)] == [("stop", True)]
    assert vl.speaking_until(vdir) == 0


def test_listener_ignores_reply_that_says_stop(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": "I'll stop the server now.", "at": time.time()})
    vl.write_json(os.path.join(vdir, "claude.json"), {"busy": True})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(
        ["Ill stop the sever now"]))
    mic.pending = speech(); L.step()
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()


def test_pause_interrupts_while_busy():
    g = vl.Gate(mode="wake")
    g.set_claude(True, 0)
    assert g.decide("pause", 1).interrupt


@pytest.mark.parametrize("heard, reply, left", [
    ("Okay I am openning Mal now stop", "Okay, I am opening Mail now.", "stop"),
    ("now hold on, open Notes", "Okay, I am opening Mail now.", "hold on, open Notes"),
    ("Ill stop the sever now", "I'll stop the server now.", None),
    ("stopwatch is open", "The stopwatch is open.", None),
])
def test_interrupt_in_speech(heard, reply, left):
    assert vl.interrupt_in_speech(heard, reply) == left


SILENCE = b"\x00\x00" * 480
QUESTION = "Want me to commit and push them?"


def listener_after_reply(vdir, monkeypatch, heard, sound_ended, start, mic=None, via=None):
    """A listener whose clock starts at `start`, after a reply whose sound ended at `sound_ended`."""
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": sound_ended, "text": QUESTION, "at": sound_ended - 6, **({"via": via} if via else {})})
    make_owner(vdir, sound_ended + 3600)
    clock = [start]

    def transcribe(pcm):  # Whisper takes about a second
        clock[0] += 0.9
        return heard, -0.2, 0.05
    transcribe.name = "small.en"

    mic = mic or FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: transcribe,
                        clock=lambda: clock[0])
    L.step()
    return L, mic, clock


def feed(L, clock, frames):
    for frame in frames:
        clock[0] += 0.03
        L.handle_frame(frame)


def test_listener_hears_a_quick_yes_right_after_the_reply(vdir, monkeypatch):
    sound_ended = time.time()
    L, mic, clock = listener_after_reply(vdir, monkeypatch, "Yes.", sound_ended, start=sound_ended)
    feed(L, clock, [SILENCE] * 10 + [FRAME] * 9 + [SILENCE] * PAUSE)
    assert [(i["text"], i["via"]) for i in vl.claim_all(vdir)] == [("Yes.", "follow-up")]


def test_listener_ignores_the_misheard_end_of_the_reply_even_when_it_runs_late(vdir, monkeypatch):
    sound_ended = time.time()
    L, mic, clock = listener_after_reply(vdir, monkeypatch, "Bush Tim.", sound_ended, start=sound_ended - 1)
    feed(L, clock, [FRAME] * 30 + [SILENCE] * 7)
    clock[0] += 0.6
    mic.backlog = 0.6                       # the previous transcription held up the frame loop
    feed(L, clock, [SILENCE] * PAUSE)
    assert vl.claim_all(vdir) == []


# ------------------------------------------------------------ echo cancellation

def voiceio_mic(vdir, **fake_options):
    """A Voiceio mic whose helper processes are FakeVoiceio, listed in start order."""
    import listen
    fakes = []

    def start(socket_path):
        fakes.append(FakeVoiceio(socket_path, **fake_options))
        return fakes[-1]
    return listen.Voiceio(vdir, start_process=start), fakes


def frames_from(mic, count, timeout=3):
    frames, deadline = [], time.time() + timeout
    while len(frames) < count and time.time() < deadline:
        frames += list(mic.frames())
    return frames


def listener_log(vdir):
    return open(os.path.join(vdir, "listener.log")).read()


def test_voiceio_mic_cuts_its_stream_into_30_ms_frames(short_vdir):
    mic, fakes = voiceio_mic(short_vdir)
    mic.open()
    fakes[0].feed(b"\x01\x00" * 1360)          # the helper writes ~85 ms at a time
    fakes[0].feed(b"\x01\x00" * 1360)
    frames = frames_from(mic, 5)
    assert len(frames) == 5 and all(len(f) == 960 for f in frames)

    mic.close()
    assert fakes[0].returncode == 0 and not mic.is_open     # closing its stdin ends the helper


@pytest.mark.parametrize("ready, on", [("READY vp=1", True), ("READY vp=0 reason=bluetooth", False)])
def test_voiceio_mic_logs_whether_voice_processing_is_on(short_vdir, ready, on):
    mic, _ = voiceio_mic(short_vdir, ready=ready)
    mic.open()
    assert mic.voice_processing is on
    assert ready in listener_log(short_vdir)
    mic.close()


def test_voiceio_mic_restarts_a_helper_that_died(short_vdir):
    mic, fakes = voiceio_mic(short_vdir)
    mic.restart_backoff = 0
    mic.open()
    fakes[0].die(1)

    deadline = time.time() + 3
    while len(fakes) < 2 and time.time() < deadline:
        list(mic.frames())
    assert len(fakes) == 2 and mic.is_open
    assert "voiceio exited with code 1" in listener_log(short_vdir)
    mic.close()


def test_voiceio_mic_gives_up_on_a_helper_that_never_gets_ready(short_vdir):
    import listen
    mic, fakes = voiceio_mic(short_vdir, ready="")
    mic.ready_timeout = 0.1
    with pytest.raises(listen.HelperFailed):
        mic.open()
    assert fakes[0].returncode is not None and not mic.is_open


def test_listener_falls_back_to_the_plain_mic_when_voiceio_fails(short_vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(short_vdir, time.time() + 3600)
    mic, _ = voiceio_mic(short_vdir, ready="")
    mic.ready_timeout = 0.1
    plain = FakeMic()
    L = listen.Listener(short_vdir, mic=mic, fallback_mic=lambda device: plain, vad=lambda f: any(f),
                        transcriber_factory=lambda m: None)
    L.step(); L.step()
    assert L.mic is plain and plain.is_open
    assert "using the plain microphone" in listener_log(short_vdir)


def test_choosing_another_input_leaves_voiceio_for_the_plain_mic(short_vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(short_vdir, time.time() + 3600)
    vl.write_json(os.path.join(short_vdir, "config.json"),
                  {**vl.read_json(os.path.join(short_vdir, "config.json")), "input_device": "USB"})
    mic, fakes = voiceio_mic(short_vdir)
    chosen = []
    L = listen.Listener(short_vdir, mic=mic, fallback_mic=lambda device: chosen.append(device) or FakeMic(),
                        vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.step()
    assert chosen == ["USB"] and L.mic.is_open and fakes == []


def test_voiceio_is_built_once_and_rebuilt_when_its_source_changes(tmp_path, monkeypatch):
    import listen
    source = tmp_path / "voiceio.swift"
    source.write_text("// swift")
    monkeypatch.setattr(listen, "VOICEIO_SOURCE", str(source))
    builds = []

    def build(cmd, **kw):
        builds.append(cmd)
        os.makedirs(os.path.dirname(cmd[-1]), exist_ok=True)
        open(cmd[-1], "w").close()
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(listen.subprocess, "run", build)

    binary = listen.build_voiceio(str(tmp_path))
    listen.build_voiceio(str(tmp_path))
    assert binary == str(tmp_path / "bin" / "voiceio") and len(builds) == 1

    later = time.time() + 10
    os.utime(source, (later, later))
    listen.build_voiceio(str(tmp_path))
    assert len(builds) == 2


def test_listener_uses_the_plain_mic_when_voiceio_cannot_be_built(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(listen.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, "", "build.sh: swiftc not found, install the Xcode command line tools\n"))
    mic = listen.choose_mic(vdir, vl.load_config(vdir))
    assert isinstance(mic, listen.Mic)
    assert "swiftc not found" in listener_log(vdir)


class EchoCancellingMic(FakeMic):
    voice_processing = True


def listener_during_reply(vdir, monkeypatch, heard, reply, via="voiceio", mic=None, busy=False, scores=(-0.2, 0.05),
                          frame=LOUD_FRAME):
    """A listener that hears `heard` while the Mac speaks `reply`, played through voiceio unless `via` is None."""
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    say = subprocess.Popen(["sleep", "30"])
    vl.write_json(os.path.join(vdir, "speaking.json"), {
        "until": time.time() + 60, "text": reply, "at": time.time(), "pid": say.pid, **({"via": via} if via else {})})
    vl.write_json(os.path.join(vdir, "claude.json"), {"busy": busy})
    make_owner(vdir, time.time() + 3600)
    mic = mic or EchoCancellingMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(heard, scores))
    mic.pending = speech(frame=frame); L.step()
    return L, say


BOOKING = "I'll book it for Wednesday at noon."


def test_speech_over_an_echo_cancelled_reply_cuts_in_as_a_follow_up(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, ["actually make it Thursday"], BOOKING)
    items = vl.claim_all(vdir)
    assert [(i["text"], i["via"], i.get("interrupt")) for i in items] == [("actually make it Thursday", "follow-up", None)]
    assert vl.speaking_until(vdir) == 0
    assert say.wait(timeout=2) is not None


def test_cutting_in_while_claude_works_interrupts_it(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, ["actually make it Thursday"], BOOKING, busy=True)
    assert [(i["text"], i.get("interrupt")) for i in vl.claim_all(vdir)] == [("actually make it Thursday", True)]
    assert say.wait(timeout=2) is not None


def test_leftover_echo_of_an_echo_cancelled_reply_is_ignored(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, ["book it for Wednesday"], BOOKING)
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()
    say.kill()


@pytest.mark.parametrize("vp, via", [(True, None), (False, "voiceio")])
def test_without_echo_cancellation_speech_over_a_reply_is_still_dropped(vdir, monkeypatch, vp, via):
    mic = EchoCancellingMic() if vp else FakeMic()
    L, say = listener_during_reply(vdir, monkeypatch, ["actually make it Thursday"], BOOKING, via=via, mic=mic)
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()
    say.kill()


@pytest.mark.parametrize("heard, echo", [
    ("book it for Wednesday", True),
    ("for Wednesday at noon please", True),       # four of five words are the reply's
    ("at noon", False),                           # too short to tell
    ("no make it Thursday at noon", False),
])
def test_is_loud_echo(heard, echo):
    assert vl.is_loud_echo(heard, BOOKING) is echo


def test_gate_lets_a_cut_in_through_while_speaking():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide("actually make it Thursday", 50, speaking=True, barge_in=True)
    assert d.deliver and d.why == "follow-up" and not d.interrupt
    g.set_claude(True, 50)
    assert g.decide("and add Dana", 51, speaking=True, barge_in=True).interrupt
    assert g.decide("Thank you.", 52, speaking=True, barge_in=True).why == "noise"


# Echo misheard as other words, scored as it was live: (avg_logprob, no_speech_prob).
MISHEARD_ECHO = (-0.563, 0.287)


def test_unsure_speech_over_an_echo_cancelled_reply_is_dropped_as_echo(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, ["That was fun."], BOOKING, scores=MISHEARD_ECHO, frame=QUIET_FRAME)
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()
    assert "no_speech=0.287" in listener_log(vdir) and "-> probably echo" in listener_log(vdir)
    say.kill()


@pytest.mark.parametrize("logprob, no_speech, cuts_in", [
    (-0.29, 0.0035, True),      # the person: "Yes, great."
    (-0.077, 0.0052, True),
    (-0.563, 0.287, False),     # echo misheard as "That was fun."
    (-0.24, 0.159, False),      # the most confident echo measured
    (-0.6, 0.01, False),
])
def test_a_cut_in_must_sound_like_a_confident_person(logprob, no_speech, cuts_in):
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide("that was fun", 50, logprob, no_speech, speaking=True, barge_in=True)
    assert d.deliver is cuts_in and d.why == ("follow-up" if cuts_in else "probably echo")
    hold_on = vl.Gate(mode="wake").decide("hold on", 50, logprob, no_speech, speaking=True, barge_in=True)
    assert hold_on.interrupt is cuts_in


def test_unsure_speech_is_judged_as_before_when_the_mac_is_quiet():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    assert g.decide("that was fun", 101, *MISHEARD_ECHO).why == "follow-up"
    assert vl.Gate(mode="wake").decide("hold on", 0, *MISHEARD_ECHO, speaking=True).interrupt


def test_an_echo_cancelled_reply_keeps_whole_utterances(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600)
    mic = EchoCancellingMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.step()
    for _ in range(20):
        L.handle_frame(FRAME)                # the person is mid-sentence when a reply starts
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"until": time.time() + 60, "text": BOOKING, "at": time.time(), "via": "voiceio"})
    mic.pending = [FRAME]; L.step()
    assert L.seg.active and L.seg.max_frames == vl.Segmenter().max_frames


def test_an_answer_that_repeats_the_question_right_after_an_echo_cancelled_reply(vdir, monkeypatch):
    sound_ended = time.time()
    L, mic, clock = listener_after_reply(vdir, monkeypatch, "yes, push them", sound_ended, start=sound_ended,
                                         mic=EchoCancellingMic(), via="voiceio")
    feed(L, clock, [FRAME] * 9 + [SILENCE] * PAUSE)
    assert [i["text"] for i in vl.claim_all(vdir)] == ["yes, push them"]


def test_speech_before_the_reply_starts_sounding_is_heard(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    vl.write_json(os.path.join(vdir, "speaking.json"),     # the voice model is still loading
                  {"until": time.time() + 20, "text": BOOKING, "at": time.time() + 5})
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(["open Safari"]))
    mic.pending = speech(); L.step()
    assert [i["text"] for i in vl.claim_all(vdir)] == ["open Safari"]


def test_stopping_a_reply_tells_voiceio_to_go_quiet(short_vdir, monkeypatch):
    import listen
    helper = FakeVoiceio(vl.voiceio_socket(short_vdir), hold=True)
    L = listen.Listener(short_vdir, mic=FakeMic(), vad=lambda f: any(f), transcriber_factory=lambda m: None)
    L.stop_speaking()
    deadline = time.time() + 3
    while "STOP" not in helper.commands and time.time() < deadline:
        time.sleep(0.01)
    assert "STOP" in helper.commands
    helper.die(0)


# The reply playing at 13:12:38 when residual echo came through as confident speech.
DIFFUSION = ("Diffusion policies start from random noise, and step by step they clean it up into a smooth path for the "
             "robot arm, a bit like a sculptor removing stone until the shape appears, and because they can represent "
             "several good ways to do a task, they don't average them into one bad one.")
SCULPTOR_ECHO = "a bit like a sculpture, but with these domes and how they disappear."
SCULPTOR_SCORES = (-0.423, 0.073)
HIKERS = ("The weather in the mountains changed quickly this afternoon, so the hikers packed their tents and "
          "followed the river trail back down to the valley.")


@pytest.mark.parametrize("heard, reply, echo", [
    (SCULPTOR_ECHO, DIFFUSION, True),
    ("all the river drear walking down to the back.", HIKERS, True),   # voiceio check.py, fresh echo canceller
    ("they clean it up into a smooth bath", DIFFUSION, True),
    ("stop", DIFFUSION, False),
    ("wait a second", DIFFUSION, False),
    ("what's the weather today", DIFFUSION, False),
    ("that was not me I did not say that", DIFFUSION, False),
    ("actually make it Thursday", BOOKING, False),
])
def test_misheard_echo_still_reads_like_the_reply(heard, reply, echo):
    assert (vl.similarity_to_reply(heard, reply) >= vl.ECHO_SIMILARITY) is echo


def test_similarity_ignores_case_and_punctuation():
    assert vl.similarity_to_reply("A BIT, like a sculptor... removing stone!", DIFFUSION) == 1.0
    assert vl.similarity_to_reply("anything at all", "") == 0.0


def test_a_misheard_echo_of_the_reply_is_dropped_while_it_plays():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide(SCULPTOR_ECHO, 50, *SCULPTOR_SCORES, speaking=True, barge_in=True, reply=DIFFUSION)
    assert d.why == "probably echo" and not d.deliver and "similarity 0.6" in d.reason
    assert g.decide("what's the weather today", 51, -0.2, 0.01, speaking=True, barge_in=True, reply=DIFFUSION).deliver


def test_the_same_words_after_the_reply_are_heard():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    assert g.decide(SCULPTOR_ECHO, 101, *SCULPTOR_SCORES, reply=DIFFUSION).deliver


def test_speech_level_counts_only_voiced_frames():
    pcm = LOUD_FRAME * 3 + SILENCE * 7
    assert vl.speech_level_dbfs(pcm, [True] * 3 + [False] * 7) == pytest.approx(-20.77, abs=0.01)
    assert vl.speech_level_dbfs(QUIET_FRAME) == pytest.approx(-44.29, abs=0.01)
    assert vl.speech_level_dbfs(SILENCE, [True]) < -100


@pytest.mark.parametrize("level, cuts_in", [(-20.9, True), (-29.9, True), (-30.1, False), (-38.1, False), (None, True)])
def test_a_cut_in_must_be_louder_than_the_leftover_echo(level, cuts_in):
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide("actually make it Thursday", 50, -0.2, 0.01, speaking=True, barge_in=True, level_dbfs=level)
    assert d.deliver is cuts_in
    if not cuts_in:
        assert d.why == "probably echo" and "too quiet" in d.reason


def test_quiet_speech_is_judged_as_before_when_the_mac_is_quiet():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    assert g.decide("actually make it Thursday", 101, -0.2, 0.01, level_dbfs=-60).deliver


def test_listener_drops_a_misheard_echo_of_the_playing_reply(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, [SCULPTOR_ECHO], DIFFUSION, scores=SCULPTOR_SCORES, frame=QUIET_FRAME)
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()
    assert "-> probably echo (too quiet" in listener_log(vdir)
    say.kill()


def test_listener_drops_a_cut_in_no_louder_than_the_leftover_echo(vdir, monkeypatch):
    L, say = listener_during_reply(vdir, monkeypatch, ["actually make it Thursday"], BOOKING, frame=QUIET_FRAME)
    assert vl.claim_all(vdir) == [] and vl.speaking_until(vdir) > time.time()
    assert "level=-44.3 dBFS" in listener_log(vdir) and "-> probably echo (too quiet" in listener_log(vdir)
    say.kill()


def test_listener_logs_the_speech_level_of_everything_it_hears(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    make_owner(vdir, time.time() + 3600)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: ScriptedTranscriber(["hmm what"]))
    mic.pending = speech(frame=QUIET_FRAME); L.step()
    assert "level=-44.3 dBFS" in listener_log(vdir)


def test_listener_keeps_the_audio_of_speech_heard_over_a_reply(vdir, monkeypatch):
    debug = os.path.join(vdir, "debug")
    os.makedirs(debug)
    for i in range(60):
        open(os.path.join(debug, f"000000-{i:03d}.wav"), "w").close()
    L, say = listener_during_reply(vdir, monkeypatch, [SCULPTOR_ECHO], DIFFUSION, scores=SCULPTOR_SCORES, frame=QUIET_FRAME)
    files = sorted(os.listdir(debug))
    assert len(files) == 50 and files[-2].endswith(".txt") and files[-1].endswith(".wav")
    assert "probably echo" in open(os.path.join(debug, files[-2])).read()
    say.kill()


GRIPPER_REPLY = ("Now, while I'm still talking, just say: what's the weather today. Go ahead any time now, "
                 "I'll keep talking about robots until you do. A robot gripper has to squeeze hard enough to hold "
                 "an object, but gently enough not to crush it, and it uses force sensors in its fingers to find that balance.")


@pytest.mark.parametrize("text, logprob, no_speech, level", [
    ("I can't, I can't cut you off, right?", -0.43, 0.011, -21.6),
    ("You see, I can't cut you off.", -0.23, 0.006, -22.1),
    ("I can't cut you off bro.", -0.455, 0.005, -23.6),
])
def test_a_loud_cut_in_gets_through_whatever_the_transcriber_made_of_it(text, logprob, no_speech, level):
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide(text, 50, logprob, no_speech, speaking=True, barge_in=True, reply=GRIPPER_REPLY, level_dbfs=level)
    assert d.deliver


def test_a_long_answer_that_starts_inside_the_reply_window_is_delivered():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    d = g.decide("so what I mean is the classroom should come first", 100 + g.follow_up_s + 15, -0.1, 0.01,
                 began_at=102)
    assert d.deliver and d.why == "follow-up"


def test_an_answer_that_starts_after_the_reply_window_still_needs_the_wake_word():
    g = vl.Gate(mode="wake")
    g.note_spoken(100)
    assert not g.decide("what time is it", 100 + g.follow_up_s + 15, -0.1, 0.01,
                        began_at=100 + g.follow_up_s + 1).deliver


def test_mic_stays_open_while_a_reply_plays_through_it(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    clock = [5000.0]
    make_owner(vdir, 5000.0)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None,
                        clock=lambda: clock[0])
    L.step()
    clock[0] += vl.OWNER_STALE_S + 1          # a heartbeat gap in the middle of a spoken reply
    vl.write_json(os.path.join(vdir, "speaking.json"), {"at": clock[0] - 5, "until": clock[0] + 10, "text": "hi"})
    L.step()
    assert mic.is_open
    clock[0] += 11
    L.step()
    assert not mic.is_open


def test_mic_stays_open_while_the_speak_worker_is_still_playing(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    clock = [5000.0]
    make_owner(vdir, 5000.0)
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f), transcriber_factory=lambda m: None,
                        clock=lambda: clock[0])
    L.step()
    clock[0] += vl.OWNER_STALE_S + 1
    vl.write_json(os.path.join(vdir, "speaking.json"), {"at": clock[0] - 5, "until": 0, "pid": os.getpid(), "text": "hi"})
    L.step()
    assert mic.is_open


def test_a_misheard_echo_running_past_the_end_of_a_cancelled_reply_is_dropped(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    reply = ("Makes sense. I'd drop three sections from the global rules: agent teams, shared worktree setups, "
             "and Stitch stacking. The list is on screen. Should I go ahead?")
    heard = ("In a sense, I got resection from the global rules. We did teams, they had worked together, "
             "and did staffing. The list is on screen. Can I go ahead?")   # logged on 2026-12-16
    clock = [1000.0]
    vl.write_json(os.path.join(vdir, "speaking.json"),
                  {"at": 1000.0, "until": 1010.0, "text": reply, "via": "voiceio"})
    make_owner(vdir, 5000.0)
    L = listen.Listener(vdir, mic=EchoCancellingMic(), vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber([heard]), clock=lambda: clock[0])
    L.step()
    feed(L, clock, [FRAME] * 330 + [SILENCE] * PAUSE)    # the echo trails the reply, then the 4 s pause
    assert vl.claim_all(vdir) == []


# ------------------------------------------------------- a thought resumed after a pause

def test_continue_window_defaults_to_four_seconds(vdir):
    assert vl.load_config(vdir)["continue_s"] == 4


def test_speech_resumed_soon_after_a_delivered_piece_continues_it_without_the_wake_word():
    g = vl.Gate()
    g.configure(cfg(mode="wake", follow_up_s=0), 0)
    first = g.decide("Claude, my Mac is getting really tight.", 10, ended_at=10)
    assert first.deliver and not first.continues

    rest = g.decide("so stop running three Docker stacks", 15, began_at=12.5, ended_at=15)
    assert rest.deliver and rest.continues and rest.text == "so stop running three Docker stacks"


def test_the_continue_window_counts_from_when_the_speech_began():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    g.decide("Claude, open the settings file and", 10, ended_at=10)
    assert g.decide("change the pause", 30, began_at=13.9, ended_at=29).continues
    assert not g.decide("and then commit it", 40, began_at=34, ended_at=40).continues


def test_only_a_delivered_piece_can_be_continued():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    assert g.decide("random tv chatter", 10, ended_at=10).why == "ignored"
    assert g.decide("more tv chatter", 12, began_at=11, ended_at=12).why == "ignored"


def test_noise_between_the_pieces_does_not_break_the_thought():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    g.decide("Claude, rebase the branch onto main", 10, ended_at=10)
    assert g.decide("Thank you.", 11, began_at=10.5, ended_at=11).why == "noise"
    assert g.decide("and open the pull request", 14, began_at=12, ended_at=14).continues


def test_a_stop_is_never_part_of_a_thought():
    g = vl.Gate()
    g.configure(cfg(mode="session", session={"active": True}), 0)
    g.decide("open mail", 10, ended_at=10)
    stop = g.decide("stop listening", 12, began_at=11, ended_at=12)
    assert stop.why == "stop" and not stop.continues

    g.configure(cfg(mode="wake", follow_up_s=0), 13)
    assert not g.decide("and the drafts folder", 14, began_at=13, ended_at=14).deliver


def test_an_interrupt_is_never_merged_into_the_thought_before_it():
    g = vl.Gate()
    g.configure(cfg(mode="wake"), 0)
    g.decide("Claude, open Safari", 10, ended_at=10)
    g.set_claude(True, 10)
    d = g.decide("wait, use Chrome", 12, began_at=11, ended_at=12)
    assert d.interrupt and d.deliver and not d.continues


def test_a_continuation_is_appended_to_the_piece_still_waiting(vdir):
    first = vl.enqueue(vdir, "my Mac is getting really tight.", "wake", 100.0)
    assert vl.add_to_thought(vdir, first, "so stop running three Docker stacks", "follow-up", 103.0) == first

    items = vl.claim_all(vdir)
    assert [(i["text"], i.get("continues")) for i in items] == [
        ("my Mac is getting really tight. so stop running three Docker stacks", None)]
    assert os.listdir(os.path.join(vdir, "inbox")) == []


def test_a_continuation_of_a_piece_claude_already_has_is_marked(vdir):
    first = vl.enqueue(vdir, "my Mac is getting really tight.", "wake", 100.0)
    vl.claim_all(vdir)

    second = vl.add_to_thought(vdir, first, "so stop running three Docker stacks", "follow-up", 103.0)

    assert second != first
    assert [(i["text"], i["continues"]) for i in vl.claim_all(vdir)] == [
        ("so stop running three Docker stacks", True)]


def test_inject_phrases_a_continuation_as_the_rest_of_the_thought(vdir, tmp_path):
    make_owner(vdir, time.time())
    env = {"QUICKHANDS_HOME": str(tmp_path)}
    vl.enqueue(vdir, "so stop running three Docker stacks", "follow-up", continues=True)

    ctx = run_hook("voice_inject.py", {"session_id": "sess-A"}, env)["hookSpecificOutput"]["additionalContext"]

    assert ctx.startswith("🎙 The person continued the same thought, out loud:")
    assert "three Docker stacks" in ctx and "one request" in ctx


def test_inject_warns_that_a_thought_may_go_on(vdir, tmp_path):
    make_owner(vdir, time.time())
    vl.enqueue(vdir, "my Mac is getting really tight.", "wake")
    out = run_hook("voice_inject.py", {"session_id": "sess-A"}, {"QUICKHANDS_HOME": str(tmp_path)})
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert ctx.startswith("🎙 The person just said, out loud:") and "more may follow" in ctx


def listen_to_pieces(vdir, monkeypatch, pieces, gap_s, claim_between=False):
    """Each piece heard `gap_s` after the last, as a FakeMic utterance of about 3.4 s."""
    import listen
    monkeypatch.setattr(listen, "play", lambda cue, enabled: None)
    clock = [1000.0]
    make_owner(vdir, clock[0])
    mic = FakeMic()
    L = listen.Listener(vdir, mic=mic, vad=lambda f: any(f),
                        transcriber_factory=lambda m: ScriptedTranscriber(pieces), clock=lambda: clock[0])
    claimed = []
    for _ in pieces:
        mic.pending = speech()
        L.step()
        if claim_between:
            claimed += vl.claim_all(vdir)
        clock[0] += gap_s + len(speech()) * 0.03
        vl.write_json(os.path.join(vdir, "owner.json"), {"token": "tok-A", "at": clock[0]})
    return claimed + vl.claim_all(vdir)


def test_listener_delivers_a_resumed_thought_as_one_message(vdir, monkeypatch):
    items = listen_to_pieces(vdir, monkeypatch, ["Claude, my Mac is getting really tight.",
                                                 "so stop running three Docker stacks"], gap_s=2.1)
    assert [i["text"] for i in items] == ["my Mac is getting really tight. so stop running three Docker stacks"]


def test_listener_marks_the_rest_of_a_thought_claude_already_has(vdir, monkeypatch):
    items = listen_to_pieces(vdir, monkeypatch, ["Claude, my Mac is getting really tight.",
                                                 "so stop running three Docker stacks"], gap_s=2.1, claim_between=True)
    assert [(i["text"], i.get("continues")) for i in items] == [
        ("my Mac is getting really tight.", None), ("so stop running three Docker stacks", True)]


def test_listener_keeps_a_later_request_separate(vdir, monkeypatch):
    items = listen_to_pieces(vdir, monkeypatch, ["Claude, open Safari", "and go to the news"], gap_s=8)
    assert [(i["text"], i.get("continues")) for i in items] == [("open Safari", None), ("and go to the news", None)]
