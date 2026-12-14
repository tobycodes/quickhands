# Voice Interrupt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the person cut Claude off by voice ("stop", "wait", "hold on"…) while it talks or works, and keep the conversation open after every spoken reply so they can answer without the wake word.

**Architecture:** The listener keeps transcribing while the Mac speaks, recognises interrupt words at the start of an utterance, kills the running `say`, and writes an inbox item flagged `interrupt`. The mod (voice.js) aborts the running turn with `$.turn.abort` and submits the rest of the utterance as the next prompt. `act` also stops between steps when an interrupt is waiting. A spoken reply opens the follow-up window from the moment speech ends.

**Tech Stack:** Python 3.10+ stdlib (voice_logic, listen, server, hooks), Claude Code mod API (voice.js), pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-voice-interrupt-design.md`

## Global Constraints

- Interrupt words: `stop`, `wait`, `hold on`, `hang on`, `cancel`, `never mind` (also `nevermind`). They count only at the start of an utterance, optionally after a filler (`hey|ok|okay|um|uh|so|oh`) and/or the wake word.
- The wake word alone never interrupts.
- `stop listening` and the other `STOP_RE` phrases keep their current meaning (end the session) and are checked first.
- No commits: the user commits when they choose.
- Tests run with: `uv run --quiet --with pytest --with numpy --with pillow --with 'mcp>=1.12,<2' --with faster-whisper --with sounddevice --with webrtcvad-wheels python -m pytest tests -q`. Tests must never call real `say`.

## Review Focus

- The Mac's own reply contains an interrupt word ("wait for the build"): must not self-interrupt. Covered by the echo check plus the skill rule. Test in Task 2.
- "Don't stop the server" mid-sentence while Claude works: must arrive as a normal follow-up, not an abort. Test in Task 1.
- An interrupt while Claude is idle: behaves as an ordinary utterance (no abort, no lost speech). Test in Task 1.
- An interrupt during a long `act` batch: the batch stops before its next step. Test in Task 3.
- A bare "stop": Claude ends its turn and waits, without a new instruction. Manual check in Task 4.

---

### Task 1: Interrupt rules and the post-reply window in `voice_logic.py`

**Files:**
- Modify: `quickhands/server/voice_logic.py` (`Decision`, `Gate.decide`, new `parse_interrupt`, `Gate.note_spoken`, `enqueue`, `claim_all`, new `interrupt_waiting`)
- Test: `tests/test_voice.py`

**Interfaces:**
- Produces:
  - `parse_interrupt(text: str) -> str | None`: the words after the interrupt word (may be `""`), or `None`.
  - `Decision.interrupt: bool = False`
  - `Gate.decide(text, now, avg_logprob=None, no_speech_prob=None, compression_ratio=None, speaking: bool = False) -> Decision`. When `parse_interrupt` matches and (`self.claude_busy` or `speaking`), and mode isn't off: `Decision(True, rest, "interrupt", "sent", interrupt=True)` and the conversation window opens. When `speaking` and it isn't an interrupt: `Decision(why="ignored")`.
  - `Gate.note_spoken(until: float)`: `conversation_until = max(conversation_until, until + follow_up_s)` in wake mode.
  - `enqueue(d, text, why, now=None, interrupt=False) -> str`. The item gets `"interrupt": true` when set.
  - `claim_all(d, skip_interrupts=False) -> list[dict]`: with the flag, interrupt items stay in the inbox.
  - `interrupt_waiting(d, since: float) -> bool`: any interrupt item in `inbox/` or `claimed/` with `at >= since`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("said, rest", [
    ("stop", ""), ("Stop, open Mail instead.", "open Mail instead."), ("hold on", ""),
    ("Claude, wait. Use the other file", "Use the other file"), ("um never mind", ""),
    ("don't stop the server", None), ("wait for the build to finish", "for the build to finish"),
    ("stopwatch app", None),
])
def test_parse_interrupt(said, rest):
    assert vl.parse_interrupt(said) == rest

def test_interrupt_only_while_busy_or_speaking():
    g = vl.Gate(mode="wake")
    assert not g.decide("stop, open Mail", 0).interrupt                  # idle: not an interrupt
    g.set_claude(True, 0)
    d = g.decide("stop, open Mail", 1)
    assert d.interrupt and d.deliver and d.text == "open Mail"
    assert not g.decide("don't stop the server", 2).interrupt             # mid-sentence
    g2 = vl.Gate(mode="wake")
    assert g2.decide("hold on", 0, speaking=True).interrupt
    assert g2.decide("Claude, open Safari", 0, speaking=True).why == "ignored"

def test_spoken_reply_opens_the_follow_up_window():
    g = vl.Gate(mode="wake", follow_up_s=20)
    g.note_spoken(100)
    assert g.conversation_open(115) and not g.conversation_open(121)

def test_interrupt_items(vdir):
    vl.enqueue(vdir, "open Mail", "interrupt", 100.0, interrupt=True)
    vl.enqueue(vdir, "also this", "follow-up", 101.0)
    assert vl.interrupt_waiting(vdir, 50) and not vl.interrupt_waiting(vdir, 150)
    assert [i["text"] for i in vl.claim_all(vdir, skip_interrupts=True)] == ["also this"]
    assert [i["text"] for i in vl.claim_all(vdir)] == ["open Mail"]
```

- [ ] **Step 2: Run them and see them fail** (`-k "interrupt or spoken_reply"`). Expected: AttributeError on `parse_interrupt`.

- [ ] **Step 3: Implement.** `INTERRUPT_RE = ^\W*(?:FILLER\W+)?(?:WAKE\W+)?(stop|wait|hold on|hang on|cancel|never ?mind)\b[\s,.:;!?\-]*(.*)$`, case-insensitive, with WAKE built from the matcher's words (`_alts`) and the leading filler from `LEADERS`. In `decide`, check `STOP_RE` before the interrupt branch, then the interrupt branch before the session and wake branches.

- [ ] **Step 4: Run the whole suite.** Expected: all pass.

### Task 2: Listener hears interrupts while the Mac speaks

**Files:**
- Modify: `quickhands/server/listen.py` (`handle_frame`, `handle_utterance`, `refresh`)
- Test: `tests/test_voice.py` (replace `test_listener_ignores_audio_while_speaking`)

**Interfaces:**
- Consumes: Task 1's `Gate.decide(speaking=…)`, `Gate.note_spoken`, `enqueue(interrupt=…)`.
- Produces: `speaking.json` may carry `"pid"` (written by Task 3). On an interrupt, the listener sends SIGTERM to that pid (ignoring `ProcessLookupError`) and writes `until: 0` to `speaking.json`.

- [ ] **Step 1: Write the failing tests.** Reuse `FakeMic`, `ScriptedTranscriber`, `speech()` and `make_owner`.

```python
def test_listener_speech_during_reply_only_interrupts(vdir, monkeypatch):
    # speaking.json active; transcripts: "Claude, this is the Mac talking", then "hold on, open Mail"
    # -> first is ignored, second is enqueued with interrupt=True and text "open Mail"
    # -> speaking.json "until" becomes 0

def test_listener_ignores_echo_with_an_interrupt_word(vdir, monkeypatch):
    # speaking.json text "Wait for the build, then I'll check"; transcript "wait for the build then I'll check"
    # -> nothing enqueued

def test_listener_opens_window_after_reply(vdir, monkeypatch):
    # gate in wake mode, speaking.json {"until": now - 1, "at": now - 3}; L.refresh()
    # transcript "open Safari" (no wake word) -> delivered as follow-up
```

- [ ] **Step 2: Run and see them fail.**

- [ ] **Step 3: Implement.** In `handle_frame`, stop dropping frames while speaking. Only reset the segmenter when a new reply starts (`speaking.json` `at` changed). In `handle_utterance`, compute `speaking = now < speaking_until + 0.5`, keep the echo check first, and pass `speaking` to `decide`. On `dec.interrupt`, stop the `say` pid and clear `until`, then `enqueue(..., interrupt=True)`. In `refresh`, call `gate.note_spoken(until)` whenever `speaking.json`'s `(at, until)` changes.

- [ ] **Step 4: Run the whole suite.** Expected: all pass.

### Task 3: `speak` records its pid, and `act` stops on an interrupt

**Files:**
- Modify: `quickhands/server/server.py` (`speak`, `act`)
- Test: `tests/test_quickhands.py` (fake backend, alongside `test_takeover_stops_batch`)

**Interfaces:**
- Consumes: Task 1's `interrupt_waiting(d, since)`.
- Produces: `speaking.json` gains `"pid"` once `say` starts. `act`'s head line reports `Stopped: the person interrupted by voice` when it stops for this.

- [ ] **Step 1: Write the failing test** `test_interrupt_stops_batch`: a 3-step batch whose first step's fake action enqueues an interrupt item (`at=time.time()`). Assert `"interrupted by voice" in out[0]` and that 1 step ran.
- [ ] **Step 2: Run and see it fail.**
- [ ] **Step 3: Implement.** Take a wall-clock `t_wall` at batch start, and check `vl.interrupt_waiting(vl.voice_dir(), t_wall)` beside the mouse check before each step. In `speak`, rewrite `speaking.json` with `"pid": proc.pid` right after `Popen`.
- [ ] **Step 4: Run the whole suite.** Expected: all pass.

### Task 4: The mod aborts the turn, and the hook leaves interrupts alone

**Files:**
- Modify: `quickhands/hooks/voice.js` (`turn.start` handler, timer, new `interruptIfBusy`, `claimOne`)
- Modify: `quickhands/hooks/voice_inject.py` (use `claim_all(d, skip_interrupts=True)`)
- Test: `tests/test_voice.py` (hook test: an interrupt item isn't claimed by `voice_inject.py`)

**Interfaces:**
- Consumes: interrupt items from Task 2 (`{"text", "via": "interrupt", "interrupt": true, "at"}`).
- Produces: `let currentTurn = ''`, set from `e.turnId` in `turn.start` (main loop only, `e.agentId === undefined`) and cleared in `turn.complete`. `claimOne($, { interruptOnly })`.

- [ ] **Step 1: Write the failing hook test** `test_inject_leaves_interrupts_for_the_mod`: enqueue an interrupt item, run `voice_inject.py` as the owner session, and assert no output and the item is still in `inbox/`.
- [ ] **Step 2: Implement the hook change and see the test pass.**
- [ ] **Step 3: Implement the mod.** In the 300 ms timer, before `deliverIfIdle`, `interruptIfBusy($)`: if `busy > 0 && currentTurn`, claim the oldest interrupt item. Await `$.turn.abort({ turnId: currentTurn })`, and on rejection put the item back. Then submit `'🎙 ' + (text || 'Stop.')` with `asUser: true`, preceded by one line saying Claude was interrupted mid-task and should say where it stopped. When idle, interrupt items go through `deliverIfIdle` like any other item. Check in the d.ts whether `turn.complete` fires after `turn.abort`. If it doesn't, also decrement `busy` and `markClaude($, false)` on `turn.abort`.
- [ ] **Step 4: Check the mod.** Run `node --check quickhands/hooks/voice.js` and the whole suite. Expected: syntax ok, all pass.
- [ ] **Step 5: Manual check (needs `/reload-plugins` + `/quickhands`).** Ask for a long task, then say "stop, open Calculator instead": the task stops and Calculator opens. Say "hold on" during a spoken reply: the speech cuts off. Say a bare "stop" mid-task: Claude stops and waits.

### Task 5: Skill and README

**Files:**
- Modify: `quickhands/skills/drive-desktop/SKILL.md`, `quickhands/README.md`

- [ ] **Step 1: Skill.** Never say the interrupt words in a spoken reply. After an interrupt, say in one sentence where you stopped and whether anything was left half-done, then do what they asked.
- [ ] **Step 2: README.** Under "Talking to it": interrupt words cut Claude off while it talks or works, only at the start of what you say. After a spoken reply you can answer without the wake word for 20 s.
- [ ] **Step 3: Run `claude plugin validate ./quickhands`.** Expected: passed.
