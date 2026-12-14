"""macOS backend: screen capture, input events and the Accessibility (AX) tree.

Needs the app that launches Claude Code (Terminal, iTerm, VS Code, …) to have
Screen Recording and Accessibility permission in System Settings › Privacy & Security.
Main display only.
"""
from __future__ import annotations

import subprocess
import tempfile
import time

import AppKit
import Quartz
from ApplicationServices import (
    AXIsProcessTrusted,
    AXUIElementCopyActionNames,
    AXUIElementCopyAttributeValue,
    AXUIElementCreateApplication,
    AXUIElementCreateSystemWide,
    AXUIElementGetPid,
    AXUIElementPerformAction,
    AXUIElementSetAttributeValue,
    AXValueGetValue,
    kAXValueCGPointType,
    kAXValueCGSizeType,
)
from PIL import Image

from rules import ACTIONABLE_ROLES, TEXT_ROLES, clean_label
from vision import small_gray

try:
    import mss  # fast capture
except ImportError:  # pragma: no cover
    mss = None

KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31,
    "u": 32, "[": 33, "i": 34, "p": 35, "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39,
    "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48,
    "space": 49, "`": 50, "delete": 51, "escape": 53, "f5": 96, "f6": 97, "f7": 98, "f3": 99,
    "f8": 100, "f9": 101, "f11": 103, "f10": 109, "f12": 111, "home": 115, "pageup": 116,
    "forwarddelete": 117, "f4": 118, "end": 119, "f2": 120, "pagedown": 121, "f1": 122,
    "left": 123, "right": 124, "down": 125, "up": 126, "+": 24,
}
FLAGS = {
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "shift": Quartz.kCGEventFlagMaskShift,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "fn": Quartz.kCGEventFlagMaskSecondaryFn,
}
CHROMIUM = ("Google Chrome", "Chromium", "Arc", "Brave Browser", "Microsoft Edge", "Vivaldi")
SKIP_OWNERS = {"Window Server", "Dock", "Control Center", "SystemUIServer", "Spotlight"}


def _attr(el, name):
    try:
        err, v = AXUIElementCopyAttributeValue(el, name, None)
    except Exception:
        return None
    return v if err == 0 else None


def _xy(v, kind):
    if v is None:
        return None
    try:
        ok, p = AXValueGetValue(v, kind, None)
    except Exception:
        return None
    if not ok:
        return None
    return (p.x, p.y) if kind == kAXValueCGPointType else (p.width, p.height)


class MacBackend:
    def __init__(self):
        self._sct = mss.mss() if mss else None
        self._enhanced: set[int] = set()
        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        self.points = (b.size.width, b.size.height)
        self.pixel_scale = 2.0  # refined on first grab

    # ------------------------------------------------------------------ capture
    def grab(self) -> Image.Image:
        if self._sct is not None:
            shot = self._sct.grab(self._sct.monitors[1])
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        else:
            with tempfile.NamedTemporaryFile(suffix=".png") as f:
                subprocess.run(["screencapture", "-x", "-m", f.name], check=True)
                img = Image.open(f.name).convert("RGB")
        self.pixel_scale = img.width / self.points[0]
        return img

    def grab_small(self):
        img = self.grab()
        return small_gray(img.reduce(4) if img.width > 1600 else img)

    # -------------------------------------------------------------------- input
    def mouse(self) -> tuple[float, float]:
        p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (p.x, p.y)

    def _post(self, ev):
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def move(self, x, y):
        self._post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y), 0))

    def click(self, x, y, button="left", count=1):
        if button == "right":
            down, up, btn = Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight
        else:
            down, up, btn = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft
        self.move(x, y)
        for n in range(1, count + 1):
            for t in (down, up):
                ev = Quartz.CGEventCreateMouseEvent(None, t, (x, y), btn)
                Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, n)
                self._post(ev)
            time.sleep(0.01)

    def drag(self, p1, p2, steps=12):
        self.move(*p1)
        self._post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, p1, Quartz.kCGMouseButtonLeft))
        for i in range(1, steps + 1):
            x = p1[0] + (p2[0] - p1[0]) * i / steps
            y = p1[1] + (p2[1] - p1[1]) * i / steps
            self._post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (x, y), Quartz.kCGMouseButtonLeft))
            time.sleep(0.008)
        self._post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, p2, Quartz.kCGMouseButtonLeft))

    def scroll(self, dx, dy):
        # positive dy scrolls the content down (like moving a scrollbar down)
        unit = Quartz.kCGScrollEventUnitPixel
        try:
            ev = Quartz.CGEventCreateScrollWheelEvent(None, unit, 2, int(-dy), int(-dx))
        except Exception:
            # the variadic form isn't bridged on some PyObjC versions; macOS 13+ has a fixed one
            make2 = getattr(Quartz, "CGEventCreateScrollWheelEvent2", None)
            ev = (make2(None, unit, 2, int(-dy), int(-dx), 0) if make2
                  else Quartz.CGEventCreateScrollWheelEvent(None, unit, 1, int(-dy)))
        self._post(ev)

    def key(self, mods, key):
        code = KEYCODES[key]
        mask = 0
        for m in mods:
            mask |= FLAGS[m]
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
            Quartz.CGEventSetFlags(ev, mask)
            self._post(ev)

    def type_text(self, text: str):
        buf = ""
        def flush():
            nonlocal buf
            for i in range(0, len(buf), 16):
                chunk = buf[i:i + 16]
                for down in (True, False):
                    ev = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
                    Quartz.CGEventKeyboardSetUnicodeString(ev, len(chunk), chunk)
                    self._post(ev)
                time.sleep(0.004)
            buf = ""
        for ch in text:
            if ch == "\n":
                flush(); self.key([], "return")
            elif ch == "\t":
                flush(); self.key([], "tab")
            else:
                buf += ch
        flush()

    def open_app(self, name: str):
        subprocess.run(["open", "-a", name], check=True, capture_output=True, timeout=10)

    # ------------------------------------------------------------- app & windows
    def frontmost(self) -> tuple[str, int]:
        # Ask Accessibility first: it's always current. NSWorkspace only updates while a
        # run loop spins, so in a long-running process it can go stale; spin it briefly.
        if self.ax_trusted():
            app_el = _attr(AXUIElementCreateSystemWide(), "AXFocusedApplication")
            if app_el is not None:
                try:
                    err, pid = AXUIElementGetPid(app_el, None)
                    if err == 0:
                        ra = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                        if ra is not None:
                            return (str(ra.localizedName() or ""), int(pid))
                except Exception:
                    pass
        AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(0.002))
        app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        return (str(app.localizedName() or ""), int(app.processIdentifier()))

    def windows(self) -> dict:
        opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        out = {}
        for w in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
            owner = str(w.get("kCGWindowOwnerName", ""))
            if owner in SKIP_OWNERS:
                continue
            layer = int(w.get("kCGWindowLayer", 0))
            b = w.get("kCGWindowBounds", {})
            if b.get("Width", 0) < 60 or b.get("Height", 0) < 40:
                continue
            if layer != 0 and owner not in ("Notification Center", "NotificationCenter"):
                continue
            out[int(w["kCGWindowNumber"])] = (owner, str(w.get("kCGWindowName", "") or ""))
        return out

    # ----------------------------------------------------------------- AX tree
    def ax_trusted(self) -> bool:
        return bool(AXIsProcessTrusted())

    def _app_el(self, pid, name):
        app = AXUIElementCreateApplication(pid)
        if pid not in self._enhanced:
            self._enhanced.add(pid)
            # Electron and Chromium only build their AX tree when asked.
            try:
                AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
                if name in CHROMIUM:
                    AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface", True)
            except Exception:
                pass
        return app

    def _front_window(self):
        name, pid = self.frontmost()
        app = self._app_el(pid, name)
        win = _attr(app, "AXFocusedWindow") or (list(_attr(app, "AXWindows") or []) or [None])[0]
        return app, win

    def elements(self, max_nodes: int = 900, include_menubar: bool = False) -> list[dict]:
        app, win = self._front_window()
        if win is None:
            return []
        W, H = self.points
        roots = [win] + ([_attr(app, "AXMenuBar")] if include_menubar else [])
        out, queue, seen = [], [r for r in roots if r is not None], 0
        while queue and seen < max_nodes:
            el = queue.pop(0)
            seen += 1
            role = str(_attr(el, "AXRole") or "")
            pos = _xy(_attr(el, "AXPosition"), kAXValueCGPointType)
            size = _xy(_attr(el, "AXSize"), kAXValueCGSizeType)
            visible = (pos and size and size[0] > 1 and size[1] > 1
                       and pos[0] < W and pos[1] < H and pos[0] + size[0] > 0 and pos[1] + size[1] > 0)
            if visible and (role in ACTIONABLE_ROLES or role in TEXT_ROLES):
                value = _attr(el, "AXValue")
                label = clean_label(_attr(el, "AXTitle"), _attr(el, "AXDescription"),
                                    value if role == "AXStaticText" else None,
                                    _attr(el, "AXPlaceholderValue"), _attr(el, "AXHelp"))
                if role in ACTIONABLE_ROLES or label:
                    d = {"role": role, "label": label, "x": pos[0], "y": pos[1],
                         "w": size[0], "h": size[1], "ref": el}
                    if role != "AXStaticText" and isinstance(value, (str, int, float)):
                        d["value"] = value
                    if _attr(el, "AXEnabled") is False:
                        d["disabled"] = True
                    if _attr(el, "AXFocused"):
                        d["focused"] = True
                    out.append(d)
            # Don't descend into things that are entirely off-screen.
            if pos is None or visible:
                kids = _attr(el, "AXChildren")
                if kids:
                    queue.extend(kids)
        return out

    def press(self, ref) -> bool:
        try:
            err, names = AXUIElementCopyActionNames(ref, None)
            if err == 0 and names and "AXPress" in names:
                return AXUIElementPerformAction(ref, "AXPress") == 0
        except Exception:
            pass
        return False

    def sheet(self) -> str | None:
        try:
            _, win = self._front_window()
        except Exception:
            return None
        if win is None:
            return None
        sub = str(_attr(win, "AXSubrole") or "")
        targets = []
        if sub in ("AXDialog", "AXSystemDialog"):
            targets.append(win)
        for k in _attr(win, "AXChildren") or []:
            if str(_attr(k, "AXRole") or "") == "AXSheet":
                targets.append(k)
        for t in targets:
            # first bit of readable text inside the dialog
            q, n = [t], 0
            while q and n < 60:
                el = q.pop(0); n += 1
                if str(_attr(el, "AXRole") or "") == "AXStaticText":
                    s = clean_label(_attr(el, "AXValue"))
                    if s:
                        return s
                q.extend(_attr(el, "AXChildren") or [])
            return clean_label(_attr(t, "AXTitle")) or "dialog"
        return None
