# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mcp>=1.12,<2",
#   "numpy",
#   "pillow",
#   "mss; sys_platform == 'darwin'",
#   "pyobjc-framework-Quartz; sys_platform == 'darwin'",
#   "pyobjc-framework-ApplicationServices; sys_platform == 'darwin'",
#   "pyobjc-framework-Cocoa; sys_platform == 'darwin'",
#   "pyobjc-framework-AVFoundation; sys_platform == 'darwin'",
# ]
# ///
"""quickhands screen server: look, act in batches, and wait — with one model call per batch.

The speedup over screenshot-per-action computer use comes from four things:
  1. act() runs a whole batch of clicks/keys/typing in one tool call;
  2. act() waits for the screen to settle and returns only what changed (a crop,
     or the element list), so Claude rarely needs a separate "look" call;
  3. elements come from the Accessibility tree as short text lines with ids, which
     are far cheaper to read than pixels and need no coordinate guessing;
  4. buttons are pressed through Accessibility (AXPress) when possible, which
     doesn't depend on the mouse or on the window being unobscured.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP, Image as MCPImage  # noqa: E402
from PIL import Image  # noqa: E402

import permissions  # noqa: E402
import rules  # noqa: E402
import speak_worker  # noqa: E402
import voice_logic as vl  # noqa: E402
from vision import changed_bbox, changed_fraction, to_jpeg, wait_settled  # noqa: E402

if os.environ.get("QUICKHANDS_BACKEND") == "fake":
    from fake import FakeBackend as Backend  # test double
else:
    from mac import MacBackend as Backend

B = Backend()
DATA = rules.data_dir()
STATE = rules.state_path(DATA)
STATS = os.path.join(DATA, "stats.jsonl")
IDS: dict[str, dict] = {}  # element id -> element (with live AX ref) from the latest listing
PRESSABLE = {"AXButton", "AXMenuItem", "AXCheckBox", "AXRadioButton", "AXLink", "AXPopUpButton",
             "AXMenuButton", "AXDisclosureTriangle", "AXTab"}
MAX_EDGE = 1568  # Claude's vision works best at or below this long edge

mcp = FastMCP(
    "screen",
    instructions=(
        "Fast desktop control for macOS. Prefer element ids from look()/act() over pixel "
        "coordinates. Batch every step you can predict into one act() call; act() already "
        "returns what changed, so don't call look() after it unless the result was unclear."
    ),
)


# ---------------------------------------------------------------------- helpers

def _update_state(**kw):
    st = rules.load_state(STATE)
    st.update(kw)
    rules.save_state(STATE, st)


def _log(**kw):
    try:
        with open(STATS, "a") as f:
            f.write(json.dumps({"t": time.time(), **kw}) + "\n")
    except OSError:
        pass


def _list_elements(find=None, limit=150, region=None) -> str:
    """Scan the AX tree of the front window, assign fresh ids, return text."""
    global IDS
    if not B.ax_trusted():
        return ("(Element list unavailable: grant Accessibility permission to the app running "
                "Claude Code, in System Settings › Privacy & Security › Accessibility.)")
    els = B.elements()
    if region:
        x0, y0, x1, y1 = region
        els = [e for e in els if x0 <= e["x"] + e["w"] / 2 <= x1 and y0 <= e["y"] + e["h"] / 2 <= y1]
    text, IDS = rules.format_elements(els, find=find, limit=limit)
    name, _ = B.frontmost()
    keep = ("label", "role", "x", "y", "w", "h")
    _update_state(elements={k: {f: v[f] for f in keep if f in v} for k, v in IDS.items()}, frontmost=name)
    return text


def _screenshot(img: Image.Image | None = None):
    img = img or B.grab()
    pts = (round(B.points[0]), round(B.points[1]))
    img = img.resize(pts, Image.BILINEAR)  # 1 image px == 1 screen point
    data, s = to_jpeg(img, max_edge=MAX_EDGE)
    note = ("Screenshot coordinates are screen points." if s == 1 else
            f"Screenshot is scaled by {s:.3f}: divide image coordinates by {s:.3f} to get screen points.")
    return MCPImage(data=data, format="jpeg"), note


def _crop(img: Image.Image, bbox_px):
    ps = B.pixel_scale
    x0, y0, x1, y1 = bbox_px
    crop = img.crop(bbox_px)
    crop = crop.resize((max(1, round(crop.width / ps)), max(1, round(crop.height / ps))), Image.BILINEAR)
    data, s = to_jpeg(crop, max_edge=1000)
    pts = (round(x0 / ps), round(y0 / ps), round(x1 / ps), round(y1 / ps))
    note = (f"Image shows the changed region, screen points {pts[0]},{pts[1]} to {pts[2]},{pts[3]}"
            + (" (1 image px = 1 point; add the region's top-left to image coordinates)." if s == 1
               else f" (scaled by {s:.3f})."))
    return MCPImage(data=data, format="jpeg"), note, pts


def _resolve(at):
    """Element id or (x, y) -> (x, y, element-or-None)."""
    if isinstance(at, str):
        el = IDS.get(at)
        if el is None:
            raise rules.ActionError(f"unknown element {at}; ids change after every listing — call look()")
        return el["cx"], el["cy"], el
    return at[0], at[1], None


def _observe(mode, pre_small, post_small, find=None):
    """Build the result content after an action or wait."""
    img = B.grab()
    full = (img.width, img.height)
    frac = changed_fraction(pre_small, post_small) if pre_small is not None else 1.0
    bbox = changed_bbox(pre_small, post_small, full) if pre_small is not None else (0, 0, *full)
    out: list = []
    if mode == "none":
        out.append("No visible change." if bbox is None else f"Screen changed ({frac:.0%} of pixels).")
        return out
    if mode == "auto":
        if bbox is None:
            return ["No visible change on screen."]
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (full[0] * full[1])
        mode = "crop" if area < 0.3 else "both"
    if mode == "crop" and bbox is not None:
        im, note, pts = _crop(img, bbox)
        out += [note, im, "Elements in that region:\n" + _list_elements(find=find, limit=60, region=pts)]
        return out
    if mode in ("elements", "both"):
        out.append(f"Front app: {B.frontmost()[0]}\n" + _list_elements(find=find))
    if mode in ("screen", "both", "crop"):
        im, note = _screenshot(img)
        out += [note, im]
    return out


_checked = False
_speech_queue: queue.Queue = queue.Queue()
_kokoro_download_started = False


def _ready_note() -> str:
    """On the first screen call, make macOS ask for what's missing. Returns a note or ''."""
    global _checked
    if _checked or os.environ.get("QUICKHANDS_BACKEND") == "fake":
        return ""
    _checked = True
    st = permissions.status()
    if st.get("screen") and st.get("accessibility"):
        return ""
    permissions.request(["screen", "accessibility"])
    return ("macOS hasn't given quickhands everything it needs yet; it just showed its prompt.\n"
            + permissions.describe(permissions.status(), permissions.host_app()) + "\n\n")


def _err(e: Exception):
    if isinstance(e, rules.ActionError):
        return [f"Error: {e}"]
    return [f"Error: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"]


# ------------------------------------------------------------------------ tools

@mcp.tool()
def look(mode: str = "both", find: str | None = None, max_elements: int = 150) -> list:
    """See the screen.

    mode: "elements" (cheap text list of controls with ids — use this first), "screen"
    (screenshot), or "both" (default). find: only list elements whose label/value/role
    contains this text, e.g. find="send". Ids like e12 are valid until the next listing.
    """
    t0 = time.monotonic()
    try:
        note = _ready_note()
        out: list = [note] if note else []
        if find and mode == "both":
            mode = "elements"
        if mode in ("elements", "both"):
            out.append(f"Front app: {B.frontmost()[0]}\n" + _list_elements(find=find, limit=max_elements))
        if mode in ("screen", "both"):
            im, note = _screenshot()
            out += [note, im]
        _log(tool="look", mode=mode, ms=round((time.monotonic() - t0) * 1000))
        return out
    except Exception as e:
        return _err(e)


@mcp.tool()
def act(actions: list[dict], observe: str = "auto", settle_ms: int = 1500, confirmed: bool = False) -> list:
    """Do a batch of steps, wait for the screen to settle, and show what changed.

    Each action is an object with exactly one of:
      {"click": "e12"} or {"click": [x, y]}   (+ optional "button": "right", "count": 2)
      {"type": "text"}                         ("\\n" presses Return)
      {"key": "cmd+l"}                         (return, tab, escape, delete, arrows, f1-f12 …)
      {"scroll": [dx, dy], "at": "e3"}         (pixels; positive dy scrolls down)
      {"drag": [[x1, y1], [x2, y2]]}
      {"move": [x, y]}  {"wait": 300}          (ms)
      {"open": "Safari"}                       (launch or switch to an app)
    Coordinates are screen points. Element ids come from the latest look()/act() listing.

    observe: "auto" (default: a crop of a small change, or elements + screenshot for a big
    one), "elements", "screen", "both", or "none". The batch stops early if the person
    moves the mouse, so they can always take over.
    confirmed: set only after the person has said yes out loud to a step the guard flagged.
    """
    t0 = time.monotonic()
    try:
        steps = rules.normalize_actions(actions)
    except Exception as e:
        return _err(e)
    note = _ready_note()
    if note:
        return [note + "Nothing was done. Try again once the person has switched these on."]
    pre_small = B.grab_small()
    now = rules.now()
    _update_state(armed_until=now + rules.ARM_SECONDS, busy_until=now + 60, last_action_ts=now)
    expected = B.mouse()
    done, stopped, log = 0, None, []
    voice = vl.voice_dir()
    try:
        for a in steps:
            cur = B.mouse()
            if math.dist(cur, expected) > 8:
                stopped = "the person moved the mouse, so the batch stopped (they may be taking over)"
                break
            if vl.interrupt_waiting(voice, now):
                stopped = "the person interrupted by voice; their words follow"
                break
            op = a["op"]
            if op == "click":
                x, y, el = _resolve(a["at"])
                if (el is not None and a["button"] == "left" and a["count"] == 1
                        and el.get("role") in PRESSABLE and el.get("ref") is not None and B.press(el["ref"])):
                    log.append(f"pressed {a['at']}")
                else:
                    B.click(x, y, a["button"], a["count"])
                    expected = (x, y)
                    log.append(f"clicked {a['at'] if isinstance(a['at'], str) else (round(x), round(y))}")
            elif op == "move":
                x, y, _ = _resolve(a["at"]); B.move(x, y); expected = (x, y)
            elif op == "type":
                B.type_text(a["text"])
            elif op == "key":
                B.key(a["mods"], a["key"])
            elif op == "scroll":
                if a["at"] is not None:
                    x, y, _ = _resolve(a["at"]); B.move(x, y); expected = (x, y)
                B.scroll(a["dx"], a["dy"])
            elif op == "drag":
                p1 = _resolve(a["from"])[:2]; p2 = _resolve(a["to"])[:2]
                B.drag(p1, p2); expected = p2
            elif op == "wait":
                time.sleep(a["ms"] / 1000)
            elif op == "open":
                B.open_app(a["app"])
            done += 1
            _update_state(last_mouse=list(expected), last_action_ts=rules.now())
    except Exception as e:
        _update_state(busy_until=0, last_mouse=list(expected), last_action_ts=rules.now())
        return [f"Ran {done} of {len(steps)} actions, then failed."] + _err(e)
    t_exec = time.monotonic() - t0

    settled, t_settle, post_small = wait_settled(
        B.grab_small, timeout=max(0.0, settle_ms / 1000),
        abort=lambda: math.dist(B.mouse(), expected) > 8)
    _update_state(busy_until=0, last_mouse=list(expected), last_action_ts=rules.now())

    head = f"Ran {done}/{len(steps)} actions in {t_exec:.2f}s; screen " + (
        f"settled after {t_settle:.2f}s." if settled else f"still changing after {t_settle:.2f}s (animation or loading).")
    if stopped:
        head += f" Stopped: {stopped}."
    try:
        out = [head] + _observe(observe, pre_small, post_small)
    except Exception as e:
        out = [head] + _err(e)
    _log(tool="act", n=len(steps), done=done, exec_ms=round(t_exec * 1000),
         settle_ms=round(t_settle * 1000), total_ms=round((time.monotonic() - t0) * 1000), stopped=bool(stopped))
    return out


@mcp.tool()
def wait_for(text: str | None = None, timeout_s: float = 15, observe: str = "auto") -> list:
    """Wait without spending model turns: until `text` appears in an element of the front
    window, or (with no text) until the screen changes and settles. Use for page loads,
    downloads, renders and other slow steps instead of looking repeatedly.
    """
    t0 = time.monotonic()
    try:
        pre = B.grab_small()
        _update_state(busy_until=rules.now() + timeout_s + 2)
        q = (text or "").lower()
        while time.monotonic() - t0 < timeout_s:
            if q:
                if B.ax_trusted() and any(q in f"{e.get('label','')} {e.get('value','')}".lower()
                                          for e in B.elements()):
                    break
                time.sleep(0.25)
            else:
                time.sleep(0.15)
                if changed_fraction(pre, B.grab_small()) > 0.001:
                    wait_settled(B.grab_small, timeout=3)
                    break
        else:
            _update_state(busy_until=0)
            return [f"Timed out after {timeout_s:.0f}s waiting for "
                    + (f"“{text}”." if text else "a change.")] + _observe("auto", pre, B.grab_small())
        _update_state(busy_until=0)
        took = time.monotonic() - t0
        _log(tool="wait_for", ms=round(took * 1000), text=bool(text))
        return [f"Done waiting after {took:.1f}s."] + _observe(observe, pre, B.grab_small(), find=None)
    except Exception as e:
        _update_state(busy_until=0)
        return _err(e)


@mcp.tool()
def speak(text: str, rate_wpm: int = 210) -> str:
    """Say a short reply out loud with the Mac's voice. Use it when the person is talking
    to you by voice (messages starting with 🎙): confirm what you're doing, ask a quick
    question, or say you're done, in a sentence or two. Never say the wake word ("Claude")
    in a reply. The microphone is muted while the Mac speaks.
    """
    text = _trim_to_last_sentence(" ".join(str(text).split()))
    if not text:
        return "Nothing to say."
    d = vl.voice_dir()
    if not vl.load_config(d)["speak"]:
        return "Spoken replies are off (/listen speak off). Say this in your text reply instead."
    if sys.platform != "darwin":
        _mute_while_speaking(text, rate_wpm, d)
        return f"(not on macOS, would have said: {text})"

    _speech_queue.put((text, rate_wpm, d))
    return "Speaking."


MAX_SPOKEN_CHARS = 2000


def _trim_to_last_sentence(text: str) -> str:
    if len(text) <= MAX_SPOKEN_CHARS:
        return text

    head = text[:MAX_SPOKEN_CHARS + 1]
    sentence_ends = [m.start() for m in re.finditer(r"(?<=[.!?])\s", head)]
    if sentence_ends:
        return head[:sentence_ends[-1]]
    return head.rsplit(" ", 1)[0]


def _play_queued_replies() -> None:
    """Speak queued replies one at a time, so a reply in several chunks plays in order."""
    while True:
        text, rate_wpm, d = _speech_queue.get()
        try:
            if _play_reply(text, rate_wpm, d) == "interrupted":
                _drop_queued_replies()
        except Exception:
            traceback.print_exc(file=sys.stderr)
        finally:
            _speech_queue.task_done()


def _play_reply(text: str, rate_wpm: int, d: str) -> str:
    """Speak one reply and wait for it to end. Returns "interrupted" if the person stopped it."""
    started_at = _mute_while_speaking(text, rate_wpm, d)
    proc = _start_speech(text, rate_wpm, d)
    path = os.path.join(d, "speaking.json")
    vl.write_json(path, {**vl.speaking_info(d), "pid": proc.pid})  # lets a spoken "stop" cut it off

    at, sound_ends = _follow_worker_reports(proc, path, started_at)
    code = proc.wait()
    info = vl.speaking_info(d)
    # The listener's "stop" SIGTERMs the pid and zeroes until. uv reports a SIGTERM as 143.
    interrupted = code < 0 or code == 143 or info.get("until") == 0
    # `say` doesn't report when its sound ends, so its exit has to mark it.
    if info.get("at") == at and sound_ends is None:
        vl.write_json(path, {**info, "until": time.time() + 0.8})
    return "interrupted" if interrupted else "finished"


def _follow_worker_reports(proc, path: str, started_at: float) -> tuple[float, float | None]:
    """Move `at` and `until` to when the worker says its sound starts and ends, which is after its model loads
    and well before it exits. Reads until it closes its output. Returns `at` and the reported end, or None."""
    at, sound_ends = started_at, None
    for line in proc.stdout:
        key, _, value = line.partition(" ")
        try:
            reported = float(value)
        except ValueError:
            continue

        info = vl.read_json(path, {}) or {}
        if info.get("at") != at or not info.get("until"):  # a newer reply, or the listener stopped this one
            continue
        # Only playback through voiceio reports its start, and that sound is cancelled from the mic.
        if key == "at":
            at = reported
            vl.write_json(path, {**info, "at": at, "via": "voiceio"})
        elif key == "until":
            sound_ends = reported
            vl.write_json(path, {**info, "until": sound_ends})
    return at, sound_ends


def _mute_while_speaking(text: str, rate_wpm: int, d: str) -> float:
    """Mute the microphone generously, covering Kokoro's model load. Returns the reply's start time."""
    now = time.time()
    vl.write_json(os.path.join(d, "speaking.json"),
                  {"until": now + vl.estimate_speech_seconds(text, rate_wpm) + 4, "text": text, "at": now})
    return now


def _drop_queued_replies() -> None:
    while True:
        try:
            _speech_queue.get_nowait()
        except queue.Empty:
            return
        _speech_queue.task_done()


def _start_speech(text: str, rate_wpm: int, d: str):
    """Start the process that speaks `text`: the Kokoro worker, or the Mac's `say` when the
    config's voice is "mac" or Kokoro can't run yet."""
    voice = (vl.read_json(os.path.join(d, "config.json"), {}) or {}).get("voice") or "kokoro"

    if voice != "mac" and _kokoro_ready(d):
        name = speak_worker.DEFAULT_VOICE if voice == "kokoro" else voice
        # 210 wpm, speak()'s default, maps to Kokoro's natural pace.
        cmd = _worker_command() + ["--voice", name, "--speed", f"{rate_wpm / 210:.2f}", "--", text]
        try:
            return _spawn(cmd, d, read_output=True)
        except OSError:
            pass

    return _spawn(["say", "-r", str(int(rate_wpm)), text], d, read_output=True)


def _kokoro_ready(d: str) -> bool:
    """True once Kokoro's model is on disk. Until then, start its one-time download."""
    global _kokoro_download_started
    if all(os.path.exists(p) for p in speak_worker.model_paths(speak_worker.models_dir())):
        return True

    if not _kokoro_download_started:
        _kokoro_download_started = True
        try:
            _spawn(_worker_command() + ["--warmup"], d)
        except OSError:
            pass
    return False


def _worker_command() -> list[str]:
    return ["uv", "run", "--quiet", "--script", os.path.join(os.path.dirname(__file__), "speak_worker.py")]


def _spawn(cmd: list[str], d: str, read_output: bool = False):
    import subprocess
    with open(os.path.join(d, "speaker.log"), "a") as log:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE if read_output else subprocess.DEVNULL,
                                stderr=log, text=True)


threading.Thread(target=_play_queued_replies, daemon=True).start()


@mcp.tool()
def setup(request: bool = True, claim: str = "") -> str:
    """Check macOS permissions for screen control and voice, and (by default) make macOS
    show its prompts for anything missing and open the right Settings page. Tells you
    which app the person has to switch on. Run it from /quickhands or when something
    seems blocked (blank screenshots, clicks doing nothing, voice not hearing).
    claim: the token /quickhands gives you; it makes this session the one that hears the person.
    """
    app = permissions.host_app()
    if request:
        r = permissions.request()
        st = r["after"]
        asked = ", ".join(permissions.LABELS[k].split(" (")[0] for k in r["asked"])
        head = f"Asked macOS for: {asked}.\n" if asked else "Everything was already granted.\n"
    else:
        st, head = permissions.status(), ""
    return head + f"Claude Code is running inside: {app}\n" + permissions.describe(st, app)


if __name__ == "__main__":
    mcp.run()
