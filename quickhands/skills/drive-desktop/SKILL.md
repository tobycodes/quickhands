---
name: drive-desktop
description: How to control the Mac quickly with the quickhands tools (look, act, wait_for, speak, setup), and how to handle the person talking by voice (messages starting with 🎙). Use whenever a task needs clicking, typing or navigating in Mac apps, or a 🎙 message arrives.
---

# Driving the Mac fast, hands-free

## When the person talks to you
- A message that starts with 🎙, or context saying "The person just said, out loud", is speech
  transcribed on their Mac. Expect small recognition errors ("cloud" for "Claude", homophones);
  go with the obvious meaning. If it's ambiguous and acting wrongly would matter, ask out loud.
- People pause mid-thought, so a piece can arrive a few seconds after the one it finishes. A 🎙
  message "(continuing what they just said)", or context saying "The person continued the same
  thought", is the rest of their previous message: treat the two as one request.
- They may not be looking at the screen. Reply with `speak` in one short sentence: what you're
  about to do, a quick question, or that you're done. Keep the written reply short too.
- Never say the wake word ("Claude") in a spoken reply: the microphone could hear it. Don't open
  a spoken reply with "stop", "pause", "wait", "hold on", "hang on", "cancel" or "never mind"
  either: said first, those words cut you off.
- If a message says you were interrupted mid-task, say in one sentence where you stopped and
  whether anything was left half-done, then do what they asked.
- Only the session where the person ran `/quickhands` talks out loud. If `speak` is refused
  because voice is on in another session, just answer in text.
- Speech that arrives mid-task ("no, the other one", "stop") takes priority over your plan.
  "Stop" or "cancel" means stop acting right away and say so.
- A 🎙 message that clearly isn't meant for you (TV, a call, someone else in the room) can be
  ignored. Say nothing and do nothing.

## Read the screen as text first
- `look(mode="elements")` lists the front window's controls as short lines with ids:
  `e7 Button “Share” @812,64`. That costs far fewer tokens than a screenshot.
- `look(find="share")` narrows the list. Use `mode="screen"` or `"both"` only when the
  layout, an image, or a canvas-drawn app (games, design tools, some Electron apps) matters.

## Act in batches
- Put every step you can predict into one `act` call: open app → shortcut to focus a field →
  type → Return. Prefer `{"open": "App"}` and keyboard shortcuts over hunting for buttons.
- `act` waits for the screen to settle and returns what changed: a crop for a small change,
  or the element list and a screenshot for a big one. Don't follow it with `look`.
- Ids are renumbered after every listing, so use ids from the most recent result.
- Use `wait_for(text="…")` for page loads, downloads and other slow steps instead of polling.

## Risky steps need a spoken yes
- Sending, deleting, paying, posting and destructive shell commands are flagged by a guard.
  With voice on, the guard refuses the step and asks you to check first. Then `speak` one
  sentence saying exactly what will happen ("Send the email to Dana with the subject Q3?") and
  end your turn. If their 🎙 answer is a clear yes, repeat the same `act` with `"confirmed": true`.
  Anything else: don't do it.
- Never try to get around the guard: don't split the batch, don't switch to raw coordinates,
  don't use another tool to do the same thing.

## Split planning from doing
- For long tasks, plan here and give the `quickhands:operator` subagent (a fast, small model)
  one concrete UI goal at a time. Check its report, then give the next goal.

## When something seems blocked
- Blank or black screenshots, clicks doing nothing, an empty element list, or a voice
  notification about the microphone: call `setup`. It makes macOS ask for what's missing and
  tells you which app the person must switch on. Explain that to them in plain words.
- Notifications that start with `[screen]` come from the screen watcher. If one says the person
  moved the mouse, stop and ask before acting again.
