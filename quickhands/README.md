# Quickhands

Hands-free Mac control for Claude Code. Run `/quickhands`, then say **“Claude, …”** and Claude drives your Mac: it opens apps, clicks, types and navigates, and tells you out loud what it's doing.

## Install

You need macOS, [Claude Code](https://code.claude.com) signed in, and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

In Claude Code:

```
/plugin marketplace add tobycodes/quickhands
/plugin install quickhands@quickhands
```

Restart Claude Code, then in any session, anywhere on your Mac:

```
/quickhands
```

Claude checks what macOS still needs and walks you through it, then greets you. From then on, just talk.

## Permissions

macOS asks you once for each of these. Quickhands makes macOS show the prompts, and `/quickhands` tells you exactly which switch to turn on. They're granted to **the app you run Claude Code in** (Terminal, iTerm, Ghostty, VS Code…), not to Quickhands.

| Permission | Why |
|---|---|
| Screen & System Audio Recording | Seeing the screen. Takes effect after you restart that app. |
| Accessibility (on macOS 27, also check System & App Protection Override) | Reading buttons and controls, clicking and typing |
| Microphone | Hearing you |

No app can switch these on by itself. That's macOS protecting you. If a prompt doesn't appear (a known macOS 27.3 beta bug for screen recording), add the app with the **+** button in that Settings page.

## Talking to it

| Mode | How it works | Set with |
|---|---|---|
| **Wake word** (what `/quickhands` turns on) | Say “Claude, open Safari and go to the news.” After that, keep talking without the wake word while Claude works and for 20 s after it finishes, e.g. “no, the other one”. | `/listen wake` |
| **Session** | The mic is open only during a session. Start with a double-tap of the right ⌥ key or `/listen start`. End by saying “stop listening”, or after 3 quiet minutes. | `/listen session` |
| **Off** | Not listening. This is the state until you first run `/quickhands`. | `/listen off` or `/quickhands off` |

- **Voice belongs to one session**: the one where you last ran `/quickhands`. Only that session hears you, talks back and skips approval prompts. Your other Claude Code sessions stay normal, and their status line says voice is elsewhere. Run `/quickhands` in another session to move voice there. When that session closes, the mic turns off within a few seconds.
- **Interrupt any time.** Start with “stop”, “pause”, “wait”, “hold on”, “hang on”, “cancel” or “never mind” while Claude is talking or working, and it stops right away. Whatever you say next becomes its new instruction: “stop, open Mail instead”. While Claude is working the word only counts at the start, so “don't stop the server” is an ordinary request. While the Mac is speaking, the word counts anywhere you say it, unless the reply itself says it.
- After Claude answers out loud, you can reply without the wake word for 20 s.
- **Talk over the Mac.** On a Mac's own speakers and mic, the listener plays Claude's replies through a small helper (`voiceio`, compiled with `swiftc` the first time) that uses macOS voice processing, the echo cancellation FaceTime uses. The mic then doesn't hear the reply, so anything you say while the Mac talks stops the reply and goes to Claude. With Bluetooth headphones, without `swiftc`, or with `/listen mic` set to another input, it plays replies itself, and only the interrupt words get through while the Mac talks. `listener.log` says which one is in use (`voiceio READY vp=1` means echo cancellation is on).
- “Stop listening” ends a session or the follow-up window.
- In wake mode, double-tapping right ⌥ opens the follow-up window without saying the wake word.
- `/listen words claude,jarvis` changes the wake word.
- Speech becomes text with NVIDIA's Parakeet on the Mac's Neural Engine, in a helper (`quickhands-transcribe`) built with SwiftPM the first time. Whisper transcribes while it builds, and if it can't run. To use Whisper always, set `"engine": "whisper"` in `~/.quickhands/voice/config.json`. `/listen model base.en` then trades accuracy for speed (`tiny.en`, `base.en`, `small.en`, `medium.en`, `large-v3-turbo`).
- `/listen status` shows what it last heard and which microphone it uses. `/listen mic MacBook` picks a specific input; `/listen debug on` keeps the last 20 clips it heard (on your Mac only) so you can play them back.
- `/listen speak off` stops Claude talking back: it still hears you and answers in text. `/listen speak on` turns spoken replies back on.
- Claude talks back with Kokoro, an open-source voice that runs on your Mac. The first reply downloads it (about 350 MB, once) and uses the Mac's own voice until it's ready. `/listen voice mac` switches to the Mac's own voice, `/listen voice kokoro` switches back, and a Kokoro voice name such as `/listen voice bf_emma` picks a different Kokoro voice.
- You'll hear a *tink* when it's listening, a *pop* when it sent your words to Claude, and a *bottle* when a session ends.

## Safety

- **Risky steps need a spoken yes.** Before Claude sends a message, deletes something, pays, posts or runs a destructive shell command, it asks you out loud and waits. Only a “yes” you say after the question unlocks that exact step, and anything with “no” or “not” in it counts as no. With voice off, you get Claude Code's normal approval prompt instead. If the check itself fails, you get the approval prompt too.
- **You can always take over.** Moving the mouse stops a batch midway, and Claude is told you moved it.
- **After `/quickhands`, Quickhands' own tools stop asking permission** so voice control isn't stuck on a terminal prompt. Other tools (shell, file edits…) still follow your Claude Code permission mode. `/quickhands off` turns the prompts back on.
- The guard judges clicks on controls it has listed (by id or by a point inside them), shortcuts, typed text and apps opened in the same batch. It can't judge a click on a spot it hasn't listed, or Return in a web app such as Gmail, so treat it as a seatbelt, not a lock.

## Privacy

Speech is turned into text **on your Mac** with Parakeet (or Whisper, its fallback), and Claude's spoken replies are made on your Mac too, with Kokoro. Audio is never sent anywhere, and never saved unless you turn on `/listen debug on`, which keeps the last 20 clips on your Mac. Only the text of what you said to Claude reaches Claude, like typed messages, and it's kept on your Mac for 10 minutes (to check a spoken yes) before it's deleted. In wake mode, everything else the mic hears is transcribed locally and thrown away: the log notes that something was heard, not what. The orange mic dot stays on while it listens. Use session mode if you'd rather the mic only be open when you ask.

## How it's fast

Ordinary computer use is one model call per action: screenshot → think → one click → screenshot. Quickhands cuts both the number of calls and the tokens per call:

- `act` runs a whole batch of steps in one call, waits for the screen to settle, and returns only what changed.
- `look` reads the screen's controls as short text lines with ids, instead of pixels.
- Buttons are pressed through Accessibility, which works even when they're partly covered.
- `wait_for` waits for page loads without spending model turns.
- A background watcher tells Claude about things it didn't cause: dialogs, new windows, you grabbing the mouse.
- A fast Haiku subagent (`quickhands:operator`) can do the clicking while Claude plans.

## Limits

- macOS only, main display only. Interactive Claude Code sessions only (monitors don't run with `-p`).
- Not true streaming: Claude sees the screen in snapshots, so continuous motion (games, video, drawing) is out of reach.
- Apps that draw their UI on a canvas give little or no control list, so Claude falls back to screenshots.
- Speech reaches Claude as text right after you finish a sentence, not as live audio.
- One listener per Mac, owned by one Claude Code session at a time.
- English by default. For other languages, set `"engine": "whisper"` and a multilingual model: `/listen model small`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Status line stays on “voice starting…” | The first start installs the speech engine and downloads the model. Give it a minute. Building Parakeet takes a few minutes more, with Whisper transcribing meanwhile. `~/.quickhands/voice/listener.log` shows progress. |
| It never hears you | `/listen status`. If Claude mentions the microphone, allow it for your terminal app and restart that app. |
| Black screenshots, or clicks do nothing | Ask Claude to run `setup`, then switch on what it says and restart your terminal app. |
| `/quickhands` doesn't exist | Plugin not loaded: `/plugin` › Installed. Mods need Claude Code 2.1.287 or later. |
| Screen tools missing | `uv` isn't installed or isn't on your PATH: `brew install uv`, then restart Claude Code. |
| It hears the TV | Use session mode, or change the wake word. |
| It keeps hearing things you didn't say | `/listen status` shows the microphone: AirPods in call mode or a virtual mic sound bad to it. Pick another with `/listen mic …`. `/listen debug on` lets you play back what it heard. A bigger model (`/listen model medium.en`) is more accurate but slower. |
| Status line says voice is in another session | Run `/quickhands` in the session you want to talk to. |
| Voice stopped after Claude Code reloaded the plugin | Run `/quickhands` again; a reload gives the session a new identity. |

## Developing

```
claude --plugin-dir ./quickhands      # load from a checkout
uv run --with pytest --with numpy --with pillow --with 'mcp>=1.12,<2' \
  --with faster-whisper --with sounddevice --with onnxruntime \
  python -m pytest tests              # unit and end-to-end tests (no Mac needed)
claude plugin validate ./quickhands
```

| Path | What |
|---|---|
| `server/server.py` | MCP tools: look, act, wait_for, speak, setup |
| `server/mac.py` | macOS screen capture, input events, Accessibility tree |
| `server/listen.py` | Voice listener (runs as a monitor): mic, VAD, end of turn, speech to text, wake word |
| `server/transcriber/` | SwiftPM helper the listener runs: Parakeet TDT on the Neural Engine through FluidAudio. Given wav files, it is a `bench.py --engine-cmd` |
| `server/speech_models.py` | Silero VAD and Smart Turn v3 through onnxruntime, downloaded and verified on first use |
| `server/speak_worker.py` | Speaks one reply with Kokoro, sentence by sentence |
| `server/voiceio/` | Swift helper the listener runs: mic and reply playback through macOS voice processing. `check.py` measures how much echo is left |
| `server/voice_logic.py` | Wake words, follow-up and session rules, segmenter, inbox (pure, tested) |
| `server/permissions.py` | Checks and requests macOS permissions |
| `server/watch.py` | Screen watcher (runs as a monitor) |
| `server/rules.py`, `vision.py` | Action parsing, guard rules, change detection |
| `hooks/voice.js` | The mod: `/quickhands`, `/listen`, delivers speech while Claude is idle, status line |
| `hooks/voice_inject.py` | Delivers speech between tool calls while Claude works |
| `hooks/guard.py` | Auto-approve, and the spoken-yes check for risky steps |
| `skills/drive-desktop/` | How Claude should use all this |
| `agents/operator.md` | Haiku subagent for the clicking |
