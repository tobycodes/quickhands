import asyncio
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import rules  # noqa: E402
import vision  # noqa: E402


# ------------------------------------------------------------------ rules: actions

def test_parse_combo():
    assert rules.parse_combo("cmd+shift+T") == (frozenset({"cmd", "shift"}), "t")
    assert rules.parse_combo("esc") == (frozenset(), "escape")
    assert rules.parse_combo("⌘+backspace") == (frozenset({"cmd"}), "delete")
    for bad in ["", "cmd", "cmd+a+b", "cmd+banana"]:
        with pytest.raises(rules.ActionError):
            rules.parse_combo(bad)


def test_normalize_actions():
    steps = rules.normalize_actions([
        {"click": "e3"}, {"click": [10, 20], "button": "right"}, {"type": "hi\n"},
        {"key": "cmd+l"}, {"scroll": [0, 400], "at": "e1"}, {"drag": [[0, 0], [5, 5]]},
        {"wait": 200}, {"open": "Safari"},
    ])
    assert [s["op"] for s in steps] == ["click", "click", "type", "key", "scroll", "drag", "wait", "open"]
    assert steps[1]["at"] == (10.0, 20.0) and steps[1]["button"] == "right"
    for bad in [[], [{}], [{"click": "x"}], [{"click": "e1", "type": "a"}], [{"wait": 99999}],
                [{"click": "e1", "count": 5}], "notalist"]:
        with pytest.raises(rules.ActionError):
            rules.normalize_actions(bad)


# -------------------------------------------------------------------- rules: guard

def risky(actions, elements=None, app="Safari"):
    return rules.risky_reasons(rules.normalize_actions(actions), elements or {}, app)


def test_guard_flags_risky_and_ignores_routine():
    els = {"e1": {"label": "Send", "role": "AXButton"}, "e2": {"label": "Bold", "role": "AXButton"},
           "e3": {"label": "Move to Trash", "role": "AXMenuItem"}}
    assert risky([{"click": "e1"}], els)
    assert risky([{"click": "e3"}], els)
    assert risky([{"click": "e2"}], els) == []
    assert risky([{"key": "cmd+delete"}])
    assert risky([{"key": "cmd+return"}])
    assert risky([{"type": "see you at 5"}, {"key": "return"}], app="Messages")
    assert risky([{"type": "see you at 5\n"}], app="Slack")
    assert risky([{"type": "hello"}, {"key": "return"}], app="Safari") == []
    assert risky([{"type": "rm -rf build\n"}], app="Terminal")
    assert risky([{"type": "ls -la\n"}], app="Terminal") == []
    assert risky([{"click": [50, 50]}], els) == []   # no bounds known for these elements


def test_guard_judges_coordinate_clicks_by_bounds():
    els = {"e1": {"label": "Send", "role": "AXButton", "x": 100, "y": 100, "w": 60, "h": 20},
           "e2": {"label": "Compose", "role": "AXGroup", "x": 0, "y": 0, "w": 400, "h": 400}}
    assert risky([{"click": [130, 110]}], els)                     # inside Send
    assert risky([{"click": [10, 10]}], els) == []                # only inside Compose


def test_guard_follows_open_within_a_batch():
    assert risky([{"open": "Messages"}, {"type": "hi\n"}], app="Safari")
    assert risky([{"open": "Safari"}, {"type": "hi\n"}], app="Messages") == []


def test_guard_shell_patterns():
    assert risky([{"type": "dd if=/dev/zero of=/dev/disk2\n"}], app="Terminal")
    assert risky([{"type": "git push -f origin main\n"}], app="Terminal")
    assert risky([{"type": "sudo rm x\n"}], app="cmux")
    assert risky([{"type": "echo sudoku\n"}], app="Terminal") == []


# ------------------------------------------------------------------ rules: watcher

def snap(app="Safari", wins=None, mouse=(10, 10), sheet=None):
    return rules.Snapshot(app, 1, wins or {1: ("Safari", "A")}, mouse, sheet)


def test_watcher_silent_when_unarmed():
    w = rules.WatchLogic()
    st = {"armed_until": 0}
    assert w.update(snap(), st, 100) == []
    assert w.update(snap(app="Mail"), st, 101) == []


def test_watcher_reports_external_events_only():
    w = rules.WatchLogic()
    st = {"armed_until": 1000, "last_action_ts": 50, "busy_until": 0, "last_mouse": [10, 10]}
    assert w.update(snap(), st, 100) == []
    # new dialog window + sheet while Claude idle -> reported
    out = w.update(snap(wins={1: ("Safari", "A"), 9: ("Safari", "Save")}, sheet="Save changes?"), st, 101)
    assert any("New window from Safari" in m for m in out)
    assert any("dialog appeared" in m for m in out)
    # app switch caused by Claude (busy) -> not reported
    st2 = dict(st, busy_until=200)
    assert w.update(snap(app="Mail"), st2, 102) == []
    # mouse moved by the person -> reported once
    out = w.update(snap(app="Mail", mouse=(400, 300)), st, 103)
    assert any("moved the mouse" in m for m in out)
    assert not any("moved the mouse" in m for m in w.update(snap(app="Mail", mouse=(500, 300)), st, 104))


def test_watcher_debounces_repeats():
    w = rules.WatchLogic()
    st = {"armed_until": 1000, "last_action_ts": 0, "last_mouse": [10, 10]}
    w.update(snap(), st, 100)
    assert w.update(snap(app="Mail"), st, 101)
    w.update(snap(app="Safari"), st, 102)
    assert w.update(snap(app="Mail"), st, 103) == []  # within repeat window


# ----------------------------------------------------------------------- elements

def test_format_elements():
    els = [{"role": "AXButton", "label": "Send", "x": 0, "y": 0, "w": 10, "h": 10},
           {"role": "AXTextField", "label": "To", "value": "dana@x.com", "x": 0, "y": 20, "w": 100, "h": 20,
            "focused": True}]
    text, ids = rules.format_elements(els)
    assert "e1 Button “Send” @5,5" in text
    assert "e2 TextField “To” = “dana@x.com” @50,30 (focused)" in text
    assert ids["e2"]["cx"] == 50
    text, ids = rules.format_elements(els, find="send")
    assert list(ids) == ["e1"]
    text, _ = rules.format_elements(els * 3, limit=2)
    assert "4 more" in text


# -------------------------------------------------------------------------- vision

def test_changed_bbox_and_fraction():
    a = np.zeros((100, 160), dtype=np.int16)
    b = a.copy()
    assert vision.changed_bbox(a, b, (1600, 1000)) is None
    b[40:50, 80:100] = 200
    x0, y0, x1, y1 = vision.changed_bbox(a, b, (1600, 1000), pad=0)
    assert (x0, y0, x1, y1) == (800, 400, 1000, 500)
    assert 0 < vision.changed_fraction(a, b) < 0.02


def test_wait_settled_with_fake_clock():
    t = [0.0]
    frames = iter([np.zeros((4, 4)), np.ones((4, 4)) * 50] + [np.ones((4, 4)) * 50] * 50)
    settled, waited, _ = vision.wait_settled(lambda: next(frames), timeout=2, quiet_frames=3, interval=0.05,
                                             clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    assert settled and waited == pytest.approx(0.2)
    # never settles
    t[0] = 0.0
    k = [0]
    def flicker():
        k[0] += 1
        return np.ones((4, 4)) * (k[0] % 2) * 100
    settled, waited, _ = vision.wait_settled(flicker, timeout=0.5, clock=lambda: t[0],
                                             sleep=lambda s: t.__setitem__(0, t[0] + s))
    assert not settled and waited >= 0.5


# ------------------------------------------------------------------- guard script

def run_guard(tmp_path, actions, state):
    (tmp_path / "state.json").write_text(json.dumps(state))
    p = subprocess.run([sys.executable, os.path.join(ROOT, "hooks", "guard.py")],
                       input=json.dumps({"hook_event_name": "PreToolUse",
                                         "tool_name": "mcp__plugin_quickhands_screen__act",
                                         "tool_input": {"actions": actions}}),
                       capture_output=True, text=True, env={**os.environ, "CLAUDE_PLUGIN_DATA": str(tmp_path), "QUICKHANDS_HOME": str(tmp_path)})
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout) if p.stdout.strip() else None


def test_guard_script(tmp_path):
    st = {"elements": {"e1": {"label": "Send", "role": "AXButton"}}, "frontmost": "Mail"}
    out = run_guard(tmp_path, [{"click": "e1"}], st)
    assert out["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert "Send" in out["hookSpecificOutput"]["permissionDecisionReason"]
    assert run_guard(tmp_path, [{"key": "cmd+l"}], st) is None
    assert run_guard(tmp_path, "garbage", st) is None


# --------------------------------------------------------- server over real MCP stdio

def test_server_end_to_end(tmp_path):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=[os.path.join(ROOT, "server", "server.py")],
        env={**os.environ, "QUICKHANDS_BACKEND": "fake", "CLAUDE_PLUGIN_DATA": str(tmp_path), "QUICKHANDS_HOME": str(tmp_path)})

    def texts(res):
        return "\n".join(c.text for c in res.content if c.type == "text")

    def images(res):
        return [c for c in res.content if c.type == "image"]

    async def go():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert names == {"look", "act", "wait_for", "speak", "setup"}

                res = await s.call_tool("look", {"mode": "both"})
                t = texts(res)
                assert "e1 Button “Open dialog”" in t and "Screenshot coordinates are screen points" in t
                img = images(res)[0]
                assert img.mimeType == "image/jpeg"

                res = await s.call_tool("look", {"find": "send"})
                assert "e1 Button “Send”" in texts(res) and not images(res)

                # state written for the guard
                st = json.loads((tmp_path / "state.json").read_text())
                assert st["elements"]["e1"]["label"] == "Send" and st["frontmost"] == "TestApp"

                await s.call_tool("look", {"mode": "elements"})
                res = await s.call_tool("act", {"actions": [{"click": "e1"}]})
                t = texts(res)
                assert "Ran 1/1 actions" in t and "settled" in t
                assert "changed region" in t and "Save changes?" in t, t
                assert images(res), "expected a crop of the dialog"

                res = await s.call_tool("act", {"actions": [{"key": "escape"}], "observe": "none"})
                assert "Screen changed" in texts(res)

                res = await s.call_tool("act", {"actions": [{"key": "cmd+l"}], "observe": "auto"})
                assert "No visible change" in texts(res)

                res = await s.call_tool("act", {"actions": [{"click": "e99"}]})
                assert "unknown element e99" in texts(res)

                res = await s.call_tool("act", {"actions": [{"bogus": 1}]})
                assert texts(res).startswith("Error:")

                res = await s.call_tool("wait_for", {"text": "Open dialog", "timeout_s": 2})
                assert "Done waiting" in texts(res)

                res = await s.call_tool("wait_for", {"text": "never there", "timeout_s": 0.6})
                assert "Timed out" in texts(res)

        stats = [json.loads(l) for l in (tmp_path / "stats.jsonl").read_text().splitlines()]
        assert any(s["tool"] == "act" for s in stats)

    asyncio.run(go())


def test_takeover_stops_batch(tmp_path, monkeypatch):
    """If the person moves the mouse mid-batch, act stops and says so."""
    monkeypatch.setenv("QUICKHANDS_BACKEND", "fake")
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(tmp_path))
    import importlib
    server = importlib.import_module("server")
    importlib.reload(server)
    b = server.B
    orig_type = b.type_text

    def type_and_user_moves(text):
        orig_type(text)
        b._mouse = (900, 700)  # the person grabs the mouse
    b.type_text = type_and_user_moves
    out = server.act([{"type": "a"}, {"key": "tab"}, {"type": "b"}], observe="none")
    assert "Ran 1/3 actions" in out[0] and "person moved the mouse" in out[0]
    assert b.text == "a"


def test_interrupt_stops_batch(tmp_path, monkeypatch):
    """If the person says "stop" mid-batch, act stops before its next step."""
    monkeypatch.setenv("QUICKHANDS_BACKEND", "fake")
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(tmp_path))
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))   # never the real inbox
    import importlib
    import voice_logic as vl
    server = importlib.import_module("server")
    importlib.reload(server)
    b = server.B
    orig_type = b.type_text

    def type_and_person_says_stop(text):
        orig_type(text)
        vl.enqueue(vl.voice_dir(), "stop", "interrupt", time.time(), interrupt=True)
    b.type_text = type_and_person_says_stop
    out = server.act([{"type": "a"}, {"key": "tab"}, {"type": "b"}], observe="none")
    assert "Ran 1/3 actions" in out[0] and "interrupted by voice" in out[0]
    assert b.text == "a"


def test_each_claude_session_keeps_its_own_screen_state(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "session-a")
    mine = rules.state_path(str(tmp_path))
    theirs = rules.state_path(str(tmp_path), session="session-b")
    assert mine != theirs and mine == rules.state_path(str(tmp_path), session="session-a")
