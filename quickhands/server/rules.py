"""Pure, stdlib-only logic shared by the server, the watcher and the guard hook.

Nothing here touches the screen, so it can be unit-tested on any OS and imported
by the PreToolUse guard without pulling in numpy or pyobjc.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- state

STATE_NAME = "state.json"
ARM_SECONDS = 90          # watcher stays armed this long after Claude's last action
SELF_CAUSED_GRACE = 0.8   # seconds after an action during which changes count as Claude's own


def data_dir() -> str:
    d = os.environ.get("CLAUDE_PLUGIN_DATA") or os.path.expanduser("~/.quickhands")
    os.makedirs(d, exist_ok=True)
    return d


def state_path(d: str | None = None, session: str | None = None) -> str:
    """One state file per Claude Code session, so a session's watcher only reports on its own actions."""
    session = session or os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    name = f"state-{session}.json" if session else STATE_NAME
    return os.path.join(d or data_dir(), name)


def load_state(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(path: str, state: dict) -> None:
    """Atomic write so the watcher and guard never read a half-written file."""
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".state-")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


# ------------------------------------------------------------------------ actions

MODIFIERS = {
    "cmd": "cmd", "command": "cmd", "⌘": "cmd",
    "shift": "shift", "⇧": "shift",
    "alt": "alt", "opt": "alt", "option": "alt", "⌥": "alt",
    "ctrl": "ctrl", "control": "ctrl", "⌃": "ctrl",
    "fn": "fn",
}

# Named keys the macOS backend knows how to press (letters/digits/punctuation also work).
NAMED_KEYS = {
    "return", "enter", "tab", "space", "delete", "backspace", "forwarddelete", "escape", "esc",
    "left", "right", "up", "down", "home", "end", "pageup", "pagedown",
    *(f"f{i}" for i in range(1, 13)),
}
PUNCT = set("`-=[]\\;',./")

OPS = {"click", "type", "key", "scroll", "drag", "wait", "open", "move"}


class ActionError(ValueError):
    pass


def parse_combo(combo: str) -> tuple[frozenset[str], str]:
    """'cmd+shift+t' -> ({'cmd','shift'}, 't'). Raises ActionError on nonsense."""
    if not isinstance(combo, str) or not combo.strip():
        raise ActionError("key combo must be a non-empty string like 'cmd+l'")
    parts = [p.strip().lower() for p in combo.replace(" ", "").split("+")]
    # allow a literal '+' key: 'cmd++'
    if combo.endswith("++"):
        parts = parts[:-2] + ["+"]
    mods, key = set(), None
    for p in parts:
        if p in MODIFIERS:
            mods.add(MODIFIERS[p])
        elif key is None:
            key = p
        else:
            raise ActionError(f"more than one non-modifier key in {combo!r}")
    if key is None:
        raise ActionError(f"no key in {combo!r}")
    if key == "esc":
        key = "escape"
    if key == "backspace":
        key = "delete"
    if not (key in NAMED_KEYS or (len(key) == 1 and (key.isalnum() or key in PUNCT or key == "+"))):
        raise ActionError(f"unknown key {key!r} in {combo!r}")
    return frozenset(mods), key


def _point(v, what: str):
    """An element id like 'e12' or an [x, y] pair in screen points."""
    if isinstance(v, str) and re.fullmatch(r"e\d+", v):
        return v
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, (int, float)) for n in v):
        return (float(v[0]), float(v[1]))
    raise ActionError(f"{what} must be an element id like 'e12' or [x, y], got {v!r}")


def normalize_actions(actions) -> list[dict]:
    """Validate the act() batch and return a list of {'op': ..., ...} dicts."""
    if not isinstance(actions, list) or not actions:
        raise ActionError("actions must be a non-empty list")
    if len(actions) > 40:
        raise ActionError("at most 40 actions per batch")
    out = []
    for i, a in enumerate(actions):
        if not isinstance(a, dict):
            raise ActionError(f"action {i} must be an object")
        ops = [k for k in a if k in OPS]
        if len(ops) != 1:
            raise ActionError(f"action {i} needs exactly one of {sorted(OPS)}, got {list(a)}")
        op = ops[0]
        v = a[op]
        try:
            if op == "click":
                n = {"op": "click", "at": _point(v, "click"),
                     "button": a.get("button", "left"), "count": int(a.get("count", 1))}
                if n["button"] not in ("left", "right"):
                    raise ActionError("button must be 'left' or 'right'")
                if not 1 <= n["count"] <= 3:
                    raise ActionError("count must be 1-3")
            elif op == "move":
                n = {"op": "move", "at": _point(v, "move")}
            elif op == "type":
                if not isinstance(v, str):
                    raise ActionError("type needs a string")
                n = {"op": "type", "text": v}
            elif op == "key":
                mods, key = parse_combo(v)
                n = {"op": "key", "mods": sorted(mods), "key": key, "combo": v}
            elif op == "scroll":
                if not (isinstance(v, (list, tuple)) and len(v) == 2):
                    raise ActionError("scroll needs [dx, dy] (positive dy scrolls down)")
                n = {"op": "scroll", "dx": float(v[0]), "dy": float(v[1]),
                     "at": _point(a["at"], "scroll.at") if "at" in a else None}
            elif op == "drag":
                if not (isinstance(v, (list, tuple)) and len(v) == 2):
                    raise ActionError("drag needs [from, to]")
                n = {"op": "drag", "from": _point(v[0], "drag.from"), "to": _point(v[1], "drag.to")}
            elif op == "wait":
                ms = float(v)
                if not 0 <= ms <= 10_000:
                    raise ActionError("wait must be 0-10000 ms")
                n = {"op": "wait", "ms": ms}
            elif op == "open":
                if not isinstance(v, str) or not v.strip():
                    raise ActionError("open needs an app name")
                n = {"op": "open", "app": v.strip()}
        except ActionError as e:
            raise ActionError(f"action {i}: {e}") from None
        out.append(n)
    return out


# -------------------------------------------------------------------------- guard

RISKY_LABEL = re.compile(
    r"\b(send|delete|remove|erase|trash|empty|pay|purchase|buy|order|checkout|submit|post|"
    r"publish|transfer|withdraw|confirm|sign out|log out|uninstall|format|discard|reply all)\b",
    re.I,
)
MESSAGING_APPS = {
    "messages", "mail", "slack", "discord", "whatsapp", "telegram", "signal",
    "microsoft teams", "microsoft outlook", "outlook", "spark", "superhuman",
}
TERMINAL_APPS = {"terminal", "iterm2", "iterm", "warp", "ghostty", "alacritty", "kitty", "wezterm",
                 "hyper", "tabby", "cmux"}
RISKY_COMBOS = {
    (frozenset({"cmd"}), "delete"): "⌘⌫ moves items to the Trash in many apps",
    (frozenset({"cmd", "shift"}), "delete"): "⌘⇧⌫ empties the Trash",
    (frozenset({"cmd", "alt"}), "delete"): "⌘⌥⌫ deletes immediately in Finder",
    (frozenset({"cmd"}), "return"): "⌘↩ sends in many mail and chat apps",
    (frozenset({"cmd", "shift"}), "d"): "⌘⇧D sends in Mail",
}
SHELL_DANGER = re.compile(r"\b(?:(?:rm\s+-[a-z]*[rf]|sudo|mkfs|shutdown|reboot)\b|dd\s+if=|"
                          r"git\s+push\b.*(?:--force|\s-f\b))")


def risky_reasons(actions: list[dict], elements: dict, frontmost: str | None) -> list[str]:
    """Why this batch should be confirmed by the person, or [] if it looks routine.

    `actions` is the normalized batch; `elements` maps ids to {'label','role','x','y','w','h'}
    from the last listing; `frontmost` is the frontmost app name when the batch was requested.
    """
    reasons = []
    app = (frontmost or "").lower()
    typed = ""
    for a in actions:
        if a["op"] == "open":
            frontmost, app, typed = a["app"], a["app"].lower(), ""
        elif a["op"] == "click":
            if isinstance(a["at"], str):
                el = elements.get(a["at"]) or {}
            else:
                el = element_at(elements, *a["at"])
            label = el.get("label", "")
            if RISKY_LABEL.search(label):
                reasons.append(f"clicks {el.get('role', 'element')} “{label}”")
        elif a["op"] == "type":
            typed += a["text"]
            if "\n" in a["text"] and app in MESSAGING_APPS:
                reasons.append(f"types a newline in {frontmost} (may send a message)")
        elif a["op"] == "key":
            k = (frozenset(a["mods"]), "return" if a["key"] == "enter" else a["key"])
            if k in RISKY_COMBOS:
                reasons.append(f"presses {a['combo']}: {RISKY_COMBOS[k]}")
            elif k[1] == "return" and app in MESSAGING_APPS:
                reasons.append(f"presses Return in {frontmost} (may send a message)")
            elif k[1] == "return" and app in TERMINAL_APPS and SHELL_DANGER.search(typed):
                reasons.append(f"runs a destructive-looking shell command in {frontmost}")
    if app in TERMINAL_APPS and "\n" in typed and SHELL_DANGER.search(typed):
        reasons.append(f"runs a destructive-looking shell command in {frontmost}")
    # de-duplicate, keep order
    return list(dict.fromkeys(reasons))


def element_at(elements: dict, x: float, y: float) -> dict:
    """The smallest labelled element from the last listing that contains the point, or {}.

    shortcut: only elements in the last listing are known, so a click outside it isn't judged.
    """
    hits = [el for el in elements.values()
            if el.get("label") and "w" in el
            and el["x"] <= x <= el["x"] + el["w"] and el["y"] <= y <= el["y"] + el["h"]]
    return min(hits, key=lambda el: el["w"] * el["h"], default={})


# ------------------------------------------------------------------------ watcher

@dataclass
class Snapshot:
    front_app: str
    front_pid: int
    windows: dict            # window number -> (owner, title)
    mouse: tuple             # (x, y) in points
    sheet: str | None = None # title/description of a sheet or dialog in the front window, if any


@dataclass
class WatchLogic:
    """Turns successive snapshots into a few human-meaningful events.

    Only speaks while armed (Claude acted recently) and ignores changes that happen
    right after Claude's own actions, so it reports what Claude did *not* cause.
    """
    prev: Snapshot | None = None
    last_said: dict = field(default_factory=dict)
    takeover_reported: bool = False
    repeat_after: float = 8.0

    def _say(self, key: str, msg: str, now: float, out: list):
        if now - self.last_said.get(key, -1e9) >= self.repeat_after:
            self.last_said[key] = now
            out.append(msg)

    def update(self, snap: Snapshot, state: dict, now: float) -> list[str]:
        out: list[str] = []
        armed = now < state.get("armed_until", 0)
        busy_until = state.get("busy_until", 0)          # Claude is mid-batch
        last_action = state.get("last_action_ts", 0)
        self_caused = now < busy_until or (now - last_action) < SELF_CAUSED_GRACE
        prev, self.prev = self.prev, snap
        if not armed:
            self.takeover_reported = False
            return out
        if prev is None:
            return out

        # 1. The person moves the mouse while Claude is working: they may be taking over.
        lm = state.get("last_mouse")
        if lm and not self_caused and not self.takeover_reported:
            if abs(snap.mouse[0] - lm[0]) + abs(snap.mouse[1] - lm[1]) > 12:
                self.takeover_reported = True
                out.append("The person moved the mouse while you were working. Pause and check "
                           "whether they are taking over before acting again.")

        if self_caused:
            return out

        # 2. Frontmost app changed without Claude doing it.
        if snap.front_app != prev.front_app:
            self._say("app:" + snap.front_app,
                      f"{snap.front_app} came to the front (not by your action).", now, out)

        # 3. New windows appeared (alerts, save panels, notifications, new browser windows).
        for num, (owner, title) in snap.windows.items():
            if num not in prev.windows:
                if owner in ("Notification Center", "NotificationCenter"):
                    self._say(f"notif:{num}", "A notification banner appeared.", now, out)
                else:
                    t = f" “{title}”" if title else ""
                    self._say(f"win:{num}", f"New window from {owner}{t}.", now, out)

        # 4. A sheet/dialog appeared in the front window.
        if snap.sheet and snap.sheet != prev.sheet:
            self._say("sheet:" + snap.sheet,
                      f"A dialog appeared in {snap.front_app}: “{snap.sheet}”.", now, out)
        return out


# ----------------------------------------------------------------------- elements

ACTIONABLE_ROLES = {
    "AXButton", "AXTextField", "AXTextArea", "AXSearchField", "AXCheckBox", "AXRadioButton",
    "AXPopUpButton", "AXMenuButton", "AXLink", "AXComboBox", "AXSlider", "AXMenuItem",
    "AXDisclosureTriangle", "AXIncrementor", "AXTab", "AXCell", "AXRow", "AXSegmentedControl",
    "AXColorWell", "AXDateField",
}
TEXT_ROLES = {"AXStaticText", "AXHeading", "AXImage"}


def clean_label(*parts) -> str:
    for p in parts:
        if isinstance(p, str):
            s = " ".join(p.split())
            if s:
                return s[:80] + ("…" if len(s) > 80 else "")
    return ""


def format_elements(els: list[dict], find: str | None = None, limit: int = 150) -> tuple[str, dict]:
    """Render elements as compact lines and assign ids.

    Each element: {role, label, value?, x, y, w, h, ref?}. Returns (text, id_map) where
    id_map[id] = element (with center cx, cy).
    """
    q = (find or "").lower().strip()
    lines, idmap = [], {}
    n = 0
    for el in els:
        hay = f"{el.get('label', '')} {el.get('value', '')} {el.get('role', '')}".lower()
        if q and q not in hay:
            continue
        n += 1
        if n > limit:
            break
        eid = f"e{n}"
        cx, cy = el["x"] + el["w"] / 2, el["y"] + el["h"] / 2
        idmap[eid] = {**el, "cx": cx, "cy": cy}
        role = el.get("role", "").removeprefix("AX")
        bits = [eid, role]
        if el.get("label"):
            bits.append(f"“{el['label']}”")
        v = el.get("value")
        if v not in (None, "") and v != el.get("label"):
            bits.append(f"= “{clean_label(str(v))}”")
        bits.append(f"@{int(cx)},{int(cy)}")
        if el.get("disabled"):
            bits.append("(disabled)")
        if el.get("focused"):
            bits.append("(focused)")
        lines.append(" ".join(bits))
    more = ""
    total = sum(1 for el in els if not q or q in f"{el.get('label','')} {el.get('value','')} {el.get('role','')}".lower())
    if total > limit:
        more = f"\n… {total - limit} more; pass find= to filter."
    return ("\n".join(lines) + more) if lines else "(no matching elements)", idmap


def now() -> float:
    return time.time()
