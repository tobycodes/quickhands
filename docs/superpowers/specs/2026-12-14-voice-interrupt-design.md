# Voice interrupt

## Intent

When Claude is talking or in the middle of a task, the person wants to cut it off by voice and redirect it: "sometimes when you're doing something I really want you to listen to me and do something else."

## Behaviour (approved)

- **Interrupt words cut Claude off:** "stop", "wait", "hold on", "hang on", "cancel", "never mind". They count only at the start of an utterance, so "don't stop the server" or "wait for the build" mid-sentence doesn't interrupt.
- **While Claude is working:** its running turn is cancelled (`$.turn.abort`). Whatever followed the interrupt word ("stop, open Mail instead") becomes the next prompt. A bare "stop" ends the turn and Claude waits.
- **While Claude is speaking:** the reply is cut off. The mic stays on during speech but only interrupt words are acted on, and anything that matches the spoken reply is ignored as echo.
- **The wake word does not interrupt.** "Claude, …" while Claude is busy still arrives between steps as today.
- **When a step is cut off half-done,** Claude says where it stopped.
- **After every spoken reply, the conversation stays open** for the follow-up window (20 s from when speech ends), so the person can answer without the wake word. Added by the person during planning.

## Non-goals

- Changing how follow-ups or the wake word work when Claude is idle.
- Interrupting a session other than the one that owns voice.

## Approaches

1. **Mod aborts the turn (picked).** The listener marks the inbox item as an interrupt, and the mod, which already watches the inbox and knows the running turn's id, calls `$.turn.abort` and then submits the rest of the utterance. This is the only way to stop a running tool or a long model step.
2. **Stop flag checked by `act` between steps.** This only stops screen batches, not shell commands or thinking. Kept as a cheap extra: `act` also stops early when an interrupt is waiting, because a batch is the step most likely to do the wrong thing on screen.
3. **PostToolUse note only (today).** This doesn't stop anything, which is the problem.

## Design

- `voice_logic.py`: `INTERRUPT_RE` matches an interrupt word at the start and returns the rest. `Gate.decide` returns a decision with `interrupt=True` (any mode except off, wake word not required, follow-up window not required), while Claude is busy or speaking.
- `listen.py`: while `speaking.json` is active, frames are no longer dropped. Utterances heard during speech are delivered only if they are interrupts and not echo. On an interrupt it kills the `say` process (its pid is now stored in `speaking.json`), clears `speaking.json`, and enqueues the item with `interrupt: true`.
- `voice.js`: records the main loop's `turnId` from `turn.start`. When an interrupt item arrives and Claude is busy, it claims the item, calls `$.turn.abort({ turnId })`, then submits the rest as the next prompt (or a short "the person said stop" prompt if nothing followed).
- `voice_inject.py` leaves interrupt items to the mod.
- `server.py`: `act` stops between steps if an interrupt item is waiting. `speak` stores the `say` pid.
- The skill tells Claude never to say the interrupt words in a spoken reply, and to report where it stopped after an interrupt.

## Left to the builder

The exact interrupt-word list beyond the approved ones, and the wording of the prompt sent after an abort.
