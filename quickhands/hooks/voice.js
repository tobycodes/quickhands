// quickhands mod: /quickhands and /listen, speech delivery while Claude is idle,
// and a status line showing what the voice listener is doing.
//
// The listener (server/listen.py, a plugin monitor) writes each accepted utterance to
// ~/.quickhands/voice/inbox. While Claude is mid-turn, the PostToolUse hook
// (hooks/voice_inject.py) hands those to Claude between tool calls. When Claude is
// idle, this mod submits them as a new prompt. Both claim an item by moving it to
// claimed/, which only one of them can win.

let busy = 0              // main-conversation turns in progress
let submitting = false    // a prompt from us is waiting to start
let heldAfterStop = false // the person pressed Esc: wait for their next input
let lastLine = ''
let dirCache = ''
let myToken = ''          // identifies this session; /quickhands makes it the voice owner
let lastBeat = 0
let currentTurn = ''      // the main loop's running turn, which a spoken interrupt cancels

async function voiceDir($) {
  if (dirCache) return dirCache
  const custom = await $.env.get('QUICKHANDS_HOME')
  const home = await $.env.get('HOME')
  dirCache = (custom || (home + '/.quickhands')) + '/voice'
  await $.process.run(['mkdir', '-p', dirCache + '/inbox', dirCache + '/claimed'])
  return dirCache
}

async function readJson($, path) {
  try {
    if (!(await $.fs.exists(path))) return null
    return JSON.parse(await $.fs.read(path))
  } catch (err) {
    return null
  }
}

async function writeConfig($, changes) {
  const d = await voiceDir($)
  const cfg = (await readJson($, d + '/config.json')) || {}
  const next = Object.assign({}, cfg, changes)
  await $.fs.write(d + '/config.json', JSON.stringify(next, null, 2))
  return next
}

async function markClaude($, isBusy) {
  const d = await voiceDir($)
  await $.fs.write(d + '/claude.json', JSON.stringify({ busy: isBusy, at: Date.now() / 1000 }))
}

// Take the oldest waiting utterance. `mv` fails if the hook took it first.
async function claimOne($, interruptOnly = false) {
  const d = await voiceDir($)
  let entries = []
  try {
    entries = await $.fs.list(d + '/inbox')
  } catch (err) {
    return null
  }
  const names = entries.map(x => x.name).filter(n => n.endsWith('.json')).sort()
  for (const name of names) {
    if (interruptOnly && !((await readJson($, d + '/inbox/' + name)) || {}).interrupt) continue
    const r = await $.process.run(['mv', d + '/inbox/' + name, d + '/claimed/' + name])
    if (r.exitCode !== 0) continue
    const item = await readJson($, d + '/claimed/' + name)
    if (item && item.text) return { name: name, text: item.text, continues: !!item.continues }
  }
  return null
}

// A continuation finishes the person's previous message after a pause, so Claude reads both as one request.
function spoken(item) {
  return (item.continues ? '🎙 (continuing what they just said) ' : '🎙 ') + item.text
}

async function putBack($, name) {
  const d = await voiceDir($)
  await $.process.run(['mv', d + '/claimed/' + name, d + '/inbox/' + name])
}

async function isOwner($) {
  const d = await voiceDir($)
  const cfg = (await readJson($, d + '/config.json')) || {}
  return !!myToken && cfg.owner_token === myToken && (cfg.mode || 'off') !== 'off'
}

// Tell the listener this session is still open and holding voice.
async function heartbeat($) {
  const now = Date.now()
  if (now - lastBeat < 2000) return
  lastBeat = now
  const d = await voiceDir($)
  await $.fs.write(d + '/owner.json', JSON.stringify({ token: myToken, at: now / 1000 }))
}

// "Stop", "wait", "hold on"… while Claude works: end its turn, then hand it what followed.
async function interruptIfBusy($) {
  if (busy === 0 || !currentTurn || submitting) return
  const item = await claimOne($, true)
  if (!item) return
  try {
    await $.turn.abort({ turnId: currentTurn })
  } catch (err) {
    await putBack($, item.name)
    return
  }
  submitting = true
  const text = spoken(item) + '\n(This interrupted you mid-task. Say in one sentence where you stopped, then do what they ask.)'
  $.prompt.submit({ text: text, asUser: true }).then(
    async result => {
      submitting = false
      if (result && result.drop) {
        heldAfterStop = true
        await putBack($, item.name)
      }
    },
    async err => {
      submitting = false
      await putBack($, item.name)
    })
}

async function deliverIfIdle($) {
  if (busy > 0 || submitting || heldAfterStop) return
  const item = await claimOne($)
  if (!item) return
  submitting = true
  // Not awaited: submit resolves only when the new turn starts.
  $.prompt.submit({ text: spoken(item), asUser: true }).then(
    async result => {
      submitting = false
      if (result && result.drop) {
        heldAfterStop = true
        await putBack($, item.name)
      }
    },
    async err => {
      submitting = false
      heldAfterStop = true
      await putBack($, item.name)
    })
}

async function statusLine($) {
  const d = await voiceDir($)
  const cfg = (await readJson($, d + '/config.json')) || {}
  const st = (await readJson($, d + '/status.json')) || {}
  const now = Date.now() / 1000
  const alive = st.updated_at && now - st.updated_at < 10
  const mode = cfg.mode || 'off'
  const words = (cfg.wake_words && cfg.wake_words.length ? cfg.wake_words : ['claude'])
  const wake = words[0].charAt(0).toUpperCase() + words[0].slice(1)
  const mine = !!myToken && cfg.owner_token === myToken
  let line
  if (mode === 'off') line = '🎙 voice off · /quickhands to start'
  else if (!mine) line = '🎙 voice is on in another session · /quickhands to move it here'
  else if (!alive) line = '🎙 voice starting… (first run downloads the speech model)'
  else if (st.error) line = '🎙 ' + st.error
  else if (mode === 'session') line = st.session_active ? '🎙 listening · say “stop listening” to end' : '🎙 session mode · double-tap right ⌥ or /listen start'
  else line = st.conversation_open ? '🎙 listening' : '🎙 say “' + wake + ', …”'
  if (line !== lastLine) {
    lastLine = line
    $.ui.status(line)
  }
}

function kickoff(token) {
  return [
    'Quickhands was just switched on in this session with /quickhands. This session is now the one',
    'that hears the person; other sessions stay quiet. Get them ready for hands-free use:',
    '1. Call the quickhands `setup` tool with claim="' + token + '" (exactly this value).',
    '   If anything is missing, tell them in plain words which switch to turn on and for which app,',
    '   and that screen recording needs that app restarted. If the screen tools are not available',
    '   at all, the `uv` tool is probably missing: offer to install it (brew install uv) and then',
    '   restart Claude Code.',
    '2. If everything is on, call `speak` with exactly: "Quickhands is ready." Nothing more, and never',
    '   say the wake word out loud: the microphone could pick it up.',
    'From now on, messages starting with 🎙 are the person talking to you out loud. Do what they',
    'ask on their Mac with the quickhands tools, and confirm briefly with `speak`.',
  ].join('\n')
}

const HELP = [
  '/listen wake      say “Claude, …” to talk (what /quickhands turns on)',
  '/listen session   open mic during a session: double-tap right ⌥ or /listen start',
  '/listen start | stop   start or end a session',
  '/listen off       stop listening',
  '/listen words claude,jarvis   change the wake word(s)',
  '/listen model small.en        speech model: tiny.en, base.en, small.en, medium.en, large-v3-turbo',
  '/listen mic MacBook           use the input whose name contains this (empty = macOS default)',
  '/listen debug on|off          keep the last 20 heard clips in ~/.quickhands/voice/debug',
  '/listen speak on|off          read Claude’s replies aloud, or answer in text only',
  '/listen voice kokoro|mac|af_bella   reply voice: Kokoro (natural, on-device), the Mac’s own, or a Kokoro voice name',
  '/listen status    what the listener is doing',
].join('\n')

export function register(on) {
  on('session.start', async ($, e, next) => {
    busy = 0
    if (!myToken) myToken = crypto.randomUUID()
    $.clock.every(300, async () => {
      try {
        if (await isOwner($)) {
          await heartbeat($)
          await interruptIfBusy($)
          await deliverIfIdle($)
        }
        await statusLine($)
      } catch (err) {
        // keep the timer alive; errors land in the debug log
      }
    })
    try {
      await $.command.register({ name: 'quickhands', description: 'Turn on hands-free Mac control by voice', argumentHint: '[off|session]' })
      await $.command.register({ name: 'listen', description: 'Voice listening: wake, session, start, stop, off, words, model, status', argumentHint: '[wake|session|start|stop|off|status]', immediate: true })
    } catch (err) {
      $.ui.log('could not add a command: ' + err)
    }
    return next(e)
  })

  on('turn.start', async ($, e, next) => {
    if (e.agentId === undefined) {
      busy += 1
      currentTurn = e.turnId
      heldAfterStop = false
      if (await isOwner($)) await markClaude($, true)
    }
    return next(e)
  })

  on('turn.complete', async ($, e, next) => {
    if (e.agentId === undefined) {
      busy = Math.max(0, busy - 1)
      if (busy === 0) currentTurn = ''
      if (busy === 0 && (await isOwner($))) await markClaude($, false)
    }
    return next(e)
  })

  on('command.run', { command: 'quickhands' }, async ($, e) => {
    const arg = (e.args || '').trim().toLowerCase()
    if (arg === 'off') {
      await writeConfig($, { mode: 'off', auto_approve: false, owner_token: '', owner_session: '', session: { active: false, changed_at: Date.now() / 1000 } })
      return { text: 'Quickhands voice is off, and its tools will ask before running again.' }
    }
    if (!myToken) myToken = crypto.randomUUID()
    const mode = arg === 'session' ? 'session' : 'wake'
    await writeConfig($, { mode: mode, auto_approve: true, owner_token: myToken, owner_session: '', session: { active: mode === 'session', changed_at: Date.now() / 1000 } })
    lastBeat = 0
    await heartbeat($)
    // Without the kickoff, Claude never claims ownership and speech sent mid-task is dropped.
    $.prompt.submit({ text: kickoff(myToken), consent: 'Typed /quickhands' }).then(() => {}, () =>
      $.ui.status('🎙 /quickhands could not reach Claude: run /quickhands again'))
    return { text: mode === 'session'
      ? 'Quickhands is on: listening now. Say “stop listening” to end the session.'
      : 'Quickhands is on. Say “Claude, …” and tell it what to do.' }
  })

  on('command.run', { command: 'listen' }, async ($, e) => {
    const parts = (e.args || '').trim().split(/\s+/).filter(Boolean)
    const sub = (parts[0] || 'status').toLowerCase()
    const rest = parts.slice(1).join(' ')
    const now = Date.now() / 1000
    if (sub === 'wake' || sub === 'session' || sub === 'off') {
      await writeConfig($, { mode: sub, session: { active: false, changed_at: now } })
      return { text: 'Listening mode: ' + sub }
    }
    if (sub === 'start' || sub === 'stop') {
      await writeConfig($, { mode: 'session', session: { active: sub === 'start', changed_at: now } })
      return { text: sub === 'start' ? 'Session started: just talk.' : 'Session ended.' }
    }
    if (sub === 'words' && rest) {
      const words = rest.split(',').map(w => w.trim()).filter(Boolean)
      await writeConfig($, { wake_words: words })
      return { text: 'Wake word(s): ' + words.join(', ') }
    }
    if (sub === 'debug' && (rest === 'on' || rest === 'off')) {
      await writeConfig($, { debug: rest === 'on' })
      return { text: rest === 'on'
        ? 'Debug on: the last 20 things it hears are kept as audio in ~/.quickhands/voice/debug (on this Mac only).'
        : 'Debug off. Delete ~/.quickhands/voice/debug to remove saved clips.' }
    }
    if (sub === 'speak' && (rest === 'on' || rest === 'off')) {
      await writeConfig($, { speak: rest === 'on' })
      return { text: rest === 'on'
        ? 'Spoken replies on: Claude answers out loud.'
        : 'Spoken replies off: Claude answers in text. It still hears you.' }
    }
    if (sub === 'voice' && rest) {
      await writeConfig($, { voice: rest })
      return { text: rest === 'mac'
        ? 'Voice: the Mac’s own (say).'
        : 'Voice: Kokoro' + (rest === 'kokoro' ? '' : ' (' + rest + ')') + '. The first reply downloads it (about 350 MB) and uses the Mac’s voice meanwhile.' }
    }
    if (sub === 'mic') {
      await writeConfig($, { input_device: rest })
      return { text: rest ? 'Microphone: the input whose name contains “' + rest + '”' : 'Microphone: macOS default input' }
    }
    if (sub === 'model' && rest) {
      await writeConfig($, { model: rest })
      return { text: 'Speech model: ' + rest + ' (downloads on first use)' }
    }
    if (sub === 'status') {
      const d = await voiceDir($)
      const cfg = (await readJson($, d + '/config.json')) || {}
      const st = (await readJson($, d + '/status.json')) || {}
      const alive = st.updated_at && Date.now() / 1000 - st.updated_at < 10
      return { text: [
        'mode: ' + (cfg.mode || 'off') + (alive ? '' : '  (listener not running yet)'),
        'mic: ' + (st.mic_open ? 'open' : 'closed') + (st.input_device ? ' · ' + st.input_device : '') + (st.session_active ? ' · session on' : ''),
        'model: ' + (st.model || cfg.model || 'small.en'),
        'last heard: ' + (st.last_heard ? '“' + st.last_heard + '”' : '—'),
        st.error ? 'problem: ' + st.error : '',
        '', HELP,
      ].filter(x => x !== null).join('\n') }
    }
    return { text: HELP }
  })
}
