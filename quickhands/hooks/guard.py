#!/usr/bin/env python3
"""PreToolUse guard for quickhands' screen tools. Stdlib only, so it starts fast.

- Routine calls: after /quickhands (auto_approve on), quickhands' own tools run without a
  permission prompt, so hands-free voice control isn't stuck on a terminal dialog.
- Risky act batches (send, delete, pay, post, destructive shell…):
    * voice on: denied until the person says "yes" out loud; Claude is told to ask with
      the speak tool and retry with confirmed=true. A spoken yes after the request is
      required, so Claude can't approve itself.
    * voice off: Claude Code's normal "ask" prompt in the terminal.
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import rules  # noqa: E402
import voice_logic as vl  # noqa: E402

ACT = "mcp__plugin_quickhands_screen__act"
SETUP = "mcp__plugin_quickhands_screen__setup"
SPEAK = "mcp__plugin_quickhands_screen__speak"


def decide(kind: str, reason: str = "") -> int:
    out = {"hookEventName": "PreToolUse", "permissionDecision": kind}
    if reason:
        out["permissionDecisionReason"] = reason
    print(json.dumps({"hookSpecificOutput": out}))
    return 0


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input") or {}
    sid = payload.get("session_id") or ""
    vd = vl.voice_dir()
    cfg = vl.load_config(vd)

    # /quickhands hands this session a token; calling setup with it makes the session the owner.
    claim = tool_input.get("claim") if tool == SETUP else ""
    if claim and cfg["owner_token"] and claim == cfg["owner_token"] and sid:
        raw = vl.read_json(os.path.join(vd, "config.json"), {}) or {}
        raw["owner_session"] = sid
        vl.write_json(os.path.join(vd, "config.json"), raw)
        cfg["owner_session"] = sid

    owner = vl.is_owner_session(vd, sid)
    auto = bool(cfg.get("auto_approve")) and owner   # only the session that ran /quickhands

    if tool == SPEAK and cfg["mode"] != "off" and cfg["owner_session"] and not owner:
        return decide("deny", "Voice is on in another Claude Code session, so this one must not talk "
                              "out loud. Reply in text here.")
    if tool != ACT:
        return decide("allow") if auto else 0

    try:
        steps = rules.normalize_actions(tool_input.get("actions"))
    except rules.ActionError:
        return decide("allow") if auto else 0  # the server reports the error itself
    state = rules.load_state(rules.state_path())
    reasons = rules.risky_reasons(steps, state.get("elements", {}), state.get("frontmost"))
    if not reasons:
        return decide("allow") if auto else 0

    what = "; ".join(reasons)
    # A yes covers exactly the batch it was asked about, not any batch with the same reason.
    batch = hashlib.sha256(json.dumps(steps, sort_keys=True).encode()).hexdigest()
    pending_path = os.path.join(vd, "pending.json")
    if auto and vl.listener_alive(vd):  # auto implies this is the owner session
        pending = vl.read_json(pending_path, {}) or {}
        if tool_input.get("confirmed") and pending.get("batch") == batch \
                and vl.spoken_yes_since(vd, float(pending.get("at", 0))):
            os.replace(pending_path, pending_path + ".used")
            return decide("allow", f"The person said yes out loud to: {what}.")
        vl.write_json(pending_path, {"what": what, "batch": batch, "at": time.time()})
        return decide("deny", (
            f"This step needs the person's OK first: it {what}. Ask them out loud with the speak "
            "tool in one short sentence (say exactly what will be sent, deleted or paid), then end "
            "your turn and wait. Their spoken answer arrives as a 🎙 message. If they clearly say yes, "
            "run the same act again with \"confirmed\": true. If they say no or anything unclear, "
            "don't do it."))
    return decide("ask", f"This screen action {what}. Allow it?")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a crash would fall back to the allow list, so ask the person instead
        sys.exit(decide("ask", f"quickhands' safety check failed ({type(e).__name__}: {e}). Allow this step?"))
