#!/usr/bin/env python3
"""PostToolUse hook: hand Claude anything the person said while it was working.

Runs after every tool call, so speech reaches Claude between steps instead of waiting
for the turn to end. Stdlib only and returns at once when nothing is waiting.
(When Claude is idle, the quickhands mod delivers speech as a new prompt instead.)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import voice_logic as vl  # noqa: E402


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
    base = os.environ.get("QUICKHANDS_HOME") or os.path.expanduser("~/.quickhands")
    inbox = os.path.join(base, "voice", "inbox")
    if not os.path.isdir(inbox) or not any(n.endswith(".json") for n in os.listdir(inbox)):
        return 0
    d = vl.voice_dir()
    if not vl.is_owner_session(d, payload.get("session_id")):
        return 0  # speech belongs to the session that ran /quickhands
    items = vl.claim_all(d, skip_interrupts=True)  # the mod stops the turn for those
    if not items:
        return 0
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PostToolUse",
        "additionalContext": describe_speech(items),
    }}))
    return 0


def describe_speech(items: list[dict]) -> str:
    said = " / ".join(f"“{i['text']}”" for i in items)
    if items[0].get("continues"):
        return (f"🎙 The person continued the same thought, out loud: {said}. It finishes what they said just "
                "before, so treat both as one request: if you acted on the first part alone, adjust to the "
                "whole of it. This is speech transcribed on their Mac and may contain recognition errors.")
    return (f"🎙 The person just said, out loud: {said}. This is speech transcribed on their Mac and "
            "may contain recognition errors. Treat it as their instruction for what you're doing now: "
            "if it changes or stops the task, follow it before your next step. People pause mid-thought, "
            "so more may follow within a few seconds.")


if __name__ == "__main__":
    sys.exit(main())
