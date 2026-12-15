import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import voice_logic as vl  # noqa: E402

FRAME = b"\x01\x00" * 480  # 30 ms of non-silent int16 audio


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
    pattern = [False] * 20 + [True] * 40 + [False] * 30 + [True] * 3 + [False] * 30
    for sp in pattern:
        r = s.feed(FRAME, sp)
        if r:
            out.append(r)
    assert len(out) == 1                       # the 3-frame blip is dropped
    assert len(out[0]) // len(FRAME) >= 40     # includes pre-roll and trailing silence


def test_segmenter_hard_cap():
    s = vl.Segmenter(max_frames=50)
    outs = [r for r in (s.feed(FRAME, True) for _ in range(200)) if r]
    assert len(outs) >= 3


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

    def open(self):
        self.is_open = True
        self.opened += 1

    def close(self):
        self.is_open = False

    def frames(self, timeout=0.05):
        out, self.pending = self.pending, []
        return out


class ScriptedTranscriber:
    def __init__(self, lines):
        self.name = "small.en"
        self.lines = list(lines)

    def __call__(self, pcm):
        return self.lines.pop(0), -0.2, 0.05


def speech(n=40):
    return [FRAME] * n + [b"\x00\x00" * 480] * 30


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
        clock[0] += 2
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
                  {"until": time.time() - 5, "text": question, "at": time.time() - 12})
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
