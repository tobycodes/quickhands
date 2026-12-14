"""Check and request the macOS permissions quickhands needs.

macOS never lets an app grant itself these. What we can do is make macOS show its
own prompt, open the right Settings page, and tell the person exactly which app
to switch on: the one Claude Code runs in (Terminal, iTerm, Ghostty, VS Code…),
because macOS attributes our helper processes to it.
"""
from __future__ import annotations

import os
import subprocess
import sys

PANES = {
    "screen": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
}
LABELS = {
    "screen": "Screen & System Audio Recording",
    "accessibility": "Accessibility (macOS 27: may be listed under System & App Protection Override)",
    "microphone": "Microphone",
}


def host_app() -> str:
    """Name of the .app Claude Code is running inside, found by walking parent processes."""
    pid = os.getpid()
    for _ in range(25):
        try:
            out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)],
                                 capture_output=True, text=True, timeout=2).stdout.strip()
        except Exception:
            break
        if not out:
            break
        ppid, _, comm = out.partition(" ")
        comm = comm.strip()
        if ".app/" in comm:
            return os.path.basename(comm.split(".app/")[0])
        try:
            pid = int(ppid)
        except ValueError:
            break
        if pid <= 1:
            break
    return "the app you run Claude Code in"


def status() -> dict:
    if sys.platform != "darwin":
        return {"screen": None, "accessibility": None, "microphone": None}
    out = {}
    try:
        import Quartz
        out["screen"] = bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        out["screen"] = None
    try:
        from ApplicationServices import AXIsProcessTrusted
        out["accessibility"] = bool(AXIsProcessTrusted())
    except Exception:
        out["accessibility"] = None
    try:
        import AVFoundation
        st = AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio)
        out["microphone"] = {3: True, 2: False, 1: False}.get(int(st))  # 0 = not asked yet -> None
    except Exception:
        out["microphone"] = None
    return out


def request(which: list[str] | None = None) -> dict:
    """Show the macOS prompt for each missing permission and open its Settings page."""
    which = which or ["screen", "accessibility", "microphone"]
    before = status()
    asked = []
    if sys.platform != "darwin":
        return {"before": before, "after": before, "asked": asked}
    if "screen" in which and not before.get("screen"):
        try:
            import Quartz
            Quartz.CGRequestScreenCaptureAccess()
        except Exception:
            pass
        asked.append("screen")
    if "accessibility" in which and not before.get("accessibility"):
        try:
            from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
            AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        except Exception:
            pass
        asked.append("accessibility")
    if "microphone" in which and before.get("microphone") is not True:
        try:
            import AVFoundation
            AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AVFoundation.AVMediaTypeAudio, lambda granted: None)
        except Exception:
            pass
        asked.append("microphone")
    # Open the Settings page for the first thing still missing, so the switch is one click away.
    for k in asked:
        subprocess.run(["open", PANES[k]], capture_output=True)
        break
    return {"before": before, "after": status(), "asked": asked}


def describe(st: dict, app: str) -> str:
    lines = []
    for k in ("screen", "accessibility", "microphone"):
        v = st.get(k)
        mark = "on" if v else ("not decided yet" if v is None else "OFF")
        lines.append(f"- {LABELS[k]}: {mark}")
    missing = [LABELS[k] for k in ("screen", "accessibility", "microphone") if not st.get(k)]
    if missing:
        lines.append(f"\nTo fix: System Settings › Privacy & Security › each item above that isn't on › "
                     f"switch on **{app}** (or add it with +). Screen recording takes effect after "
                     f"{app} restarts.")
    return "\n".join(lines)
