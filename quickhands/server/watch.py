# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "pillow",
#   "mss; sys_platform == 'darwin'",
#   "pyobjc-framework-Quartz; sys_platform == 'darwin'",
#   "pyobjc-framework-ApplicationServices; sys_platform == 'darwin'",
#   "pyobjc-framework-Cocoa; sys_platform == 'darwin'",
# ]
# ///
"""quickhands watcher: runs for the whole session as a Claude Code monitor.

Every line it prints reaches Claude as a notification. It stays silent unless Claude
has acted on the screen in the last 90 seconds, and it only reports what Claude did
not cause: the person grabbing the mouse, a dialog or new window appearing, another
app coming to the front. That gives Claude event-driven awareness between its own
steps without spending model turns on polling.

Usage: watch.py <data-dir>
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rules  # noqa: E402

TICK = 0.25          # seconds between cheap checks
SHEET_EVERY = 2      # check for dialogs every N ticks (AX calls cost more)


def main(data_dir: str):
    os.environ.setdefault("CLAUDE_PLUGIN_DATA", data_dir)
    if os.environ.get("QUICKHANDS_BACKEND") == "fake":
        from fake import FakeBackend as Backend
    else:
        from mac import MacBackend as Backend
    b = Backend()
    path = rules.state_path(data_dir)
    logic = rules.WatchLogic()
    tick = 0
    sheet = None
    while True:
        state = rules.load_state(path)
        now = rules.now()
        if now >= state.get("armed_until", 0):
            logic.update(rules.Snapshot("", 0, {}, (0, 0)), state, now)  # resets
            logic.prev = None
            time.sleep(1.0)
            continue
        try:
            name, pid = b.frontmost()
            if tick % SHEET_EVERY == 0:
                sheet = b.sheet() if b.ax_trusted() else None
            snap = rules.Snapshot(name, pid, b.windows(), b.mouse(), sheet)
        except Exception as e:  # never die; just say why once in a while
            print(f"[quickhands watcher] check failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(2)
            continue
        for msg in logic.update(snap, state, now):
            print(f"[screen] {msg}", flush=True)
        tick += 1
        time.sleep(TICK)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else rules.data_dir())
