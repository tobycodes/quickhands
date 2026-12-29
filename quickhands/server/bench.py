# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "sounddevice",
#   "onnxruntime",
#   "faster-whisper>=1.0",
# ]
# ///
"""quickhands speech benchmark: record a test set of the person's own voice, then replay it
through the listener's real VAD, Segmenter and transcriber to measure each configuration.

Usage: bench.py record [--redo] [--synthetic]
       bench.py run [--config NAME=JSON ...] [--engine whisper] [--engine-cmd "CMD" ...] [--out FILE]

The test set lives in $QUICKHANDS_HOME/voice/testset (default ~/.quickhands). `--config` is merged
into the listener's config.json for one configuration, for example fixed={} or smart={"turn_detection": "smart"}.
`--engine-cmd` runs `CMD file1.wav file2.wav ...`, which prints one JSON object per line:
{"file": ..., "text": ..., "confidence": 0..1, "ms": ...}.
"""
from __future__ import annotations

import argparse
import atexit
import functools
import json
import os
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import listen  # noqa: E402
import speak_worker  # noqa: E402

vl = listen.vl

FRAME_S = listen.FRAME_MS / 1000
TAIL_PAD_S = 5.0          # quiet fed after each take, longer than any turn detector's hard cap
NOISE_RMS = 30.0          # synthetic room noise, about -61 dBFS, so no frame is digital silence
ECHO_LEVEL_DBFS = -34.0   # synthetic residual echo, inside the -38 to -30 dBFS measured on 2026-12-15
PERSON_VOICE = "Daniel"
MAC_VOICE = "Samantha"


def main():
    args = parse_args()
    folder = testset_dir()

    if args.command == "record" and args.synthetic:
        build_synthetic_testset(folder)
        print(f"synthetic test set written to {folder}")
    elif args.command == "record":
        record(folder, redo=args.redo)
    else:
        configs = [parse_config(c) for c in args.config] or [("fixed", {})]
        engines = [("whisper", WhisperEngine())] if "whisper" in args.engine or not args.engine_cmd else []
        engines += [(shlex.split(cmd)[0].rsplit("/", 1)[-1], CommandEngine(cmd)) for cmd in args.engine_cmd]
        run(folder, configs, engines, args.out or os.path.join(folder, "results.json"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record the test set")
    rec.add_argument("--redo", action="store_true", help="record every prompt again, not only missing ones")
    rec.add_argument("--synthetic", action="store_true", help="build the set with macOS `say` instead of a person")

    run_ = sub.add_parser("run", help="replay the test set and report")
    run_.add_argument("--config", action="append", default=[], metavar="NAME=JSON")
    run_.add_argument("--engine", action="append", default=[], choices=["whisper"])
    run_.add_argument("--engine-cmd", action="append", default=[], metavar="CMD")
    run_.add_argument("--out", help="JSON results file (default testset/results.json)")
    return parser.parse_args()


def parse_config(spec: str) -> tuple[str, dict]:
    name, _, cfg = spec.partition("=")
    return name, json.loads(cfg or "{}")


def testset_dir() -> str:
    base = os.environ.get("QUICKHANDS_HOME") or os.path.expanduser("~/.quickhands")
    return os.path.join(base, "voice", "testset")


# ------------------------------------------------------------------ record

def record(folder: str, redo: bool):
    os.makedirs(folder, exist_ok=True)
    prompts = pending_prompts(folder, redo)
    if not prompts:
        print("Every prompt is recorded. Use --redo to record them again.")
        return

    mic = open_recording_mic(folder)
    print(f"\nRecording {len(prompts)} takes through: {mic.device_name}")
    print("Turn quickhands listening off first (/listen off) so it doesn't act on what you read.\n")
    try:
        for n, prompt in enumerate(prompts, 1):
            print(f"--- {n}/{len(prompts)}  {prompt['id']} ({prompt['category']})")
            save_take(folder, prompt, record_until_kept(mic, prompt))
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on where you left off.")
    finally:
        mic.close()


def open_recording_mic(folder: str):
    """voiceio with its own socket in the test-set folder, so takes carry Apple voice processing."""
    if sys.platform == "darwin":
        try:
            binary = listen.build_voiceio(folder)
            mic = listen.Voiceio(folder, start_process=functools.partial(listen.launch_voiceio, binary))
            mic.open()
            return mic
        except (listen.HelperFailed, OSError) as e:
            print(f"voiceio unavailable ({e}), recording from the plain microphone")

    mic = listen.Mic()
    mic.open()
    return mic


def record_until_kept(mic, prompt: dict) -> bytes:
    while True:
        pcm = record_silent_reply(mic, prompt) if prompt["category"] == "silent" else record_reading(mic, prompt)
        answer = input(f"  {len(pcm) / 2 / listen.RATE:.1f} s recorded. Enter to keep, r then Enter to redo: ")
        if answer.strip().lower() != "r":
            return pcm


def record_reading(mic, prompt: dict) -> bytes:
    shown = re.sub(r"\[pause ([\d.]+) ?s\]", r"[...pause \1 s...]", prompt["text"])
    print(f"\n  {shown}\n")
    input("  Press Enter, then read it. ")
    return record_while(mic, lambda: input("  Press Enter when you've finished. "))


def record_silent_reply(mic, prompt: dict) -> bytes:
    print("\n  The Mac will speak a sentence. Stay quiet until it has finished.")
    input("  Press Enter to start. ")
    return record_while(mic, lambda: speak_and_wait(mic, prompt["text"]))


def record_while(mic, wait_for_end) -> bytes:
    """Everything the mic hears until `wait_for_end` returns."""
    mic._clear()
    frames: list[bytes] = []
    done = threading.Event()
    reader = threading.Thread(target=collect_frames, args=(mic, done, frames), daemon=True)
    reader.start()

    try:
        wait_for_end()
    finally:
        done.set()
        reader.join()

    return b"".join(f for f in frames if len(f) == listen.FRAME_BYTES)


def collect_frames(mic, done: threading.Event, frames: list[bytes]):
    while not done.is_set():
        frames.extend(mic.frames())


def speak_and_wait(mic, text: str):
    """Plays through voiceio PLAY, as replies do, so voice processing can cancel it. Waits 1.5 s more for any tail."""
    rate, samples = 24000, say_to_pcm(text, MAC_VOICE, 24000)
    helper = speak_worker.connect_to_helper(mic.socket_path) if isinstance(mic, listen.Voiceio) else None

    if helper is None:
        subprocess.run(["say", "-v", MAC_VOICE, text])
    else:
        import numpy as np
        floats = (np.frombuffer(samples, dtype=np.int16).astype("<f4") / 32768.0).tobytes()
        with helper:
            helper.sendall(f"PLAY 0 {rate} {len(floats) // 4}\n".encode() + floats)
            for line in helper.makefile("r"):
                if line.split()[:1] in (["FINISHED"], ["STOPPED"]):
                    break

    time.sleep(1.5)


# ------------------------------------------------------------------ synthetic test set

def build_synthetic_testset(folder: str):
    """The same prompts spoken by `say`, with real silences for the pauses and quiet echo for silent replies."""
    os.makedirs(folder, exist_ok=True)
    for prompt in PROMPTS:
        save_take(folder, prompt, synthetic_take(prompt))


def synthetic_take(prompt: dict) -> bytes:
    import numpy as np

    rate = listen.RATE
    parts = [np.zeros(rate // 2, dtype=np.float32)]

    if prompt["category"] == "silent":
        echo = np.frombuffer(say_to_pcm(prompt["text"], MAC_VOICE, rate), dtype=np.int16).astype(np.float32)
        level = vl.speech_level_dbfs(echo.astype(np.int16).tobytes())
        parts.append(echo * 10 ** ((ECHO_LEVEL_DBFS - level) / 20))
    else:
        for text, pause_s in prompt_pieces(prompt["text"]):
            parts.append(np.frombuffer(say_to_pcm(text, PERSON_VOICE, rate), dtype=np.int16).astype(np.float32))
            parts.append(np.zeros(int(rate * pause_s), dtype=np.float32))

    parts.append(np.zeros(rate, dtype=np.float32))
    audio = np.concatenate(parts)
    audio += np.random.default_rng(len(audio)).normal(0, NOISE_RMS, len(audio))
    return np.clip(audio, -32768, 32767).astype(np.int16).tobytes()


def say_to_pcm(text: str, voice: str, rate: int) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "say.wav")
        subprocess.run(["say", "-v", voice, "-o", path, "--file-format=WAVE", f"--data-format=LEI16@{rate}", text],
                       check=True)
        with wave.open(path) as w:
            return w.readframes(w.getnframes())


# ------------------------------------------------------------------ run

def run(folder: str, configs: list[tuple[str, dict]], engines: list[tuple[str, object]], out_path: str):
    takes = load_manifest(folder)
    if not takes:
        sys.exit(f"No test set in {folder}. Record one first: bench.py record")

    report = {}
    for config_name, cfg in configs:
        d = scratch_voice_dir(cfg)
        print(f"segmenting {len(takes)} takes with {config_name} {json.dumps(cfg)}", file=sys.stderr)
        segmented = [segment_take(read_wav(os.path.join(folder, t["file"])), d) for t in takes]
        utterance_files = write_utterances(takes, segmented)
        model = vl.load_config(d)["model"]

        for engine_name, engine in engines:
            print(f"transcribing with {engine_name}", file=sys.stderr)
            results, peak_rss = engine.transcribe(sum(utterance_files, []), model=model, d=d)
            records = take_records(folder, takes, segmented, utterance_files, results)
            summary = {**summarise(records, vl.load_config(d)["continue_s"]), "peak_rss_mb": peak_rss / 1e6}
            report[f"{config_name} / {engine_name}"] = {"config": cfg, "summary": summary, "takes": records}

    print(markdown_table([(name, r["summary"]) for name, r in report.items()]))
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nresults written to {out_path}", file=sys.stderr)


@dataclass
class Utterance:
    pcm: bytes
    ended_at: float   # seconds from the start of the take, on the simulated clock


class ReplayListener(listen.Listener):
    """The real listener, fed recorded frames, keeping each utterance instead of transcribing and gating it."""

    def __init__(self, d: str, clock, vad=None):
        detection_vad, new_segmenter = speech_detection_for(d)
        super().__init__(d, mic=ReplayMic(), vad=vad or detection_vad, transcriber_factory=lambda model: None,
                         clock=clock, new_segmenter=new_segmenter)
        self.utterances: list[Utterance] = []

    def handle_utterance(self, pcm: bytes, ended_at: float, voiced=None):
        self.utterances.append(Utterance(pcm, ended_at))


@functools.cache
def speech_detection_for(d: str):
    """The VAD and Segmenter maker the live listener would build from `d`'s config, loaded once per configuration."""
    return listen.speech_detection(d, listen.vl.load_config(d))


class ReplayMic:
    is_open = True
    device_name = "test set"

    def queued_seconds(self) -> float:
        return 0.0


def segment_take(pcm: bytes, d: str, vad_factory=None) -> list[Utterance]:
    """Utterances the listener built from `d`'s config cuts the take into, timed by a simulated clock."""
    import numpy as np

    # The clock starts far from zero because the listener reads "no reply yet" as a reply that ended at time 0.
    start = 1_000_000.0
    now = [start]
    listener = ReplayListener(d, clock=lambda: now[0], vad=vad_factory() if vad_factory else None)
    quiet = np.random.default_rng(0).normal(0, NOISE_RMS, int(listen.RATE * TAIL_PAD_S)).astype(np.int16)
    audio = pcm + quiet.tobytes()

    for i in range(len(audio) // listen.FRAME_BYTES):
        now[0] = start + (i + 1) * FRAME_S
        listener.handle_frame(audio[i * listen.FRAME_BYTES:(i + 1) * listen.FRAME_BYTES])

    return [Utterance(u.pcm, u.ended_at - start) for u in listener.utterances]


def scratch_voice_dir(cfg: dict) -> str:
    """A private voice dir holding `cfg`, sharing only the downloaded models, so a run never touches live state."""
    d = tempfile.mkdtemp(prefix="quickhands-bench-")
    atexit.register(shutil.rmtree, d, True)
    vl.write_json(os.path.join(d, "config.json"), cfg)

    models = os.path.join(vl.voice_dir(), "models")
    os.makedirs(models, exist_ok=True)
    os.symlink(models, os.path.join(d, "models"))
    return d


def write_utterances(takes: list[dict], segmented: list[list[Utterance]]) -> list[list[str]]:
    folder = tempfile.mkdtemp(prefix="quickhands-bench-utterances-")
    atexit.register(shutil.rmtree, folder, True)

    files = []
    for t, utterances in zip(takes, segmented):
        files.append([os.path.join(folder, f"{t['id']}-{k}.wav") for k in range(len(utterances))])
        for path, u in zip(files[-1], utterances):
            write_wav(path, u.pcm)
    return files


def take_records(folder, takes, segmented, utterance_files, results) -> list[dict]:
    records = []
    for t, utterances, files in zip(takes, segmented, utterance_files):
        records.append({
            **t,
            "speech_end": last_voiced_time(read_wav(os.path.join(folder, t["file"]))),
            "utterances": [{"text": results[f][0], "transcribe_s": results[f][1], "ended_at": u.ended_at,
                            "audio_s": len(u.pcm) / 2 / listen.RATE} for u, f in zip(utterances, files)],
        })
    return records


def last_voiced_time(pcm: bytes) -> float:
    """End of the last 30 ms frame within 26 dB of the take's loudest, a reference independent of any VAD."""
    import numpy as np

    n = len(pcm) // listen.FRAME_BYTES
    levels = np.array([listen.rms(pcm[i * listen.FRAME_BYTES:(i + 1) * listen.FRAME_BYTES]) for i in range(n)])
    if not n:
        return 0.0
    voiced = np.nonzero(levels >= max(vl.NoiseGate.min_rms, levels.max() / 20))[0]
    return (int(voiced[-1]) + 1) * FRAME_S if voiced.size else 0.0


# ------------------------------------------------------------------ engines

class WhisperEngine:
    """Today's listener Transcriber, run in this process."""

    def transcribe(self, paths: list[str], model: str = "small.en", d: str = "") -> tuple[dict, int]:
        transcriber = load_whisper(model, d)
        results = {}
        for path in paths:
            started = time.monotonic()
            text = transcriber(read_wav(path))[0]
            results[path] = (text, time.monotonic() - started)
        return results, peak_rss_bytes(resource.RUSAGE_SELF)


@functools.lru_cache(maxsize=None)
def load_whisper(model: str, d: str):
    return listen.Transcriber(model, d)


class CommandEngine:
    """An external CLI: `CMD file1.wav ...` prints {"file", "text", "confidence", "ms"} per line."""

    def __init__(self, command: str):
        self.command = command

    def transcribe(self, paths: list[str], model: str = "", d: str = "") -> tuple[dict, int]:
        if not paths:
            return {}, 0

        started = time.monotonic()
        process = subprocess.Popen(shlex.split(self.command) + paths, stdout=subprocess.PIPE, text=True)
        lines = process.stdout.read().splitlines()
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode != 0:
            raise RuntimeError(f"{self.command} exited with {process.returncode}")

        fallback_s = (time.monotonic() - started) / len(paths)
        results = {}
        for line in filter(str.strip, lines):
            item = json.loads(line)
            results[item["file"]] = (item.get("text", ""), item["ms"] / 1000 if "ms" in item else fallback_s)
        missing = [p for p in paths if p not in results]
        if missing:
            raise RuntimeError(f"{self.command} gave no result for {len(missing)} files, first {missing[0]}")
        return results, usage.ru_maxrss * rss_unit()


def peak_rss_bytes(who: int) -> int:
    return resource.getrusage(who).ru_maxrss * rss_unit()


def rss_unit() -> int:
    return 1 if sys.platform == "darwin" else 1024   # ru_maxrss is bytes on macOS, KiB on Linux


# ------------------------------------------------------------------ report

def summarise(takes: list[dict], continue_s: float = vl.DEFAULT_CONFIG["continue_s"]) -> dict:
    by_category: dict[str, list[dict]] = {}
    for t in takes:
        by_category.setdefault(t["category"], []).append(t)

    rambles = by_category.get("ramble", [])
    shorts = by_category.get("short", [])
    commands = by_category.get("command", [])
    latencies = [t["utterances"][-1]["ended_at"] - t["speech_end"] for t in shorts if t["utterances"]]
    audio_s = sum(u["audio_s"] for t in takes for u in t["utterances"])

    return {
        "rambles": len(rambles),
        "rambles_split": sum(len(t["utterances"]) > 1 for t in rambles),
        "rambles_one_thought": sum(delivered_as_one_thought(t, continue_s) for t in rambles),
        "short_latency_median_s": percentile(latencies, 50),
        "short_latency_p90_s": percentile(latencies, 90),
        "short_missed": len(shorts) - len(latencies),
        "wer": {c: category_wer(ts) for c, ts in by_category.items() if category_wer(ts) is not None},
        "commands": len(commands),
        "claude_heard": sum("claude" in normalise_words(transcript(t)) for t in commands),
        "echo_words": sum(echo_words(t) for t in by_category.get("silent", [])),
        "transcribe_s_per_audio_s": sum(u["transcribe_s"] for t in takes for u in t["utterances"]) / audio_s
        if audio_s else None,
    }


def delivered_as_one_thought(take: dict, continue_s: float) -> bool:
    """Every piece after the first began soon enough after the last to reach Claude as its continuation."""
    pieces = take["utterances"]
    return bool(pieces) and all(
        vl.continues_thought(later["ended_at"] - later["audio_s"], earlier["ended_at"], continue_s)
        for earlier, later in zip(pieces, pieces[1:]))


def transcript(take: dict) -> str:
    return " ".join(u["text"] for u in take["utterances"])


def category_wer(takes: list[dict]) -> float | None:
    errors, words = 0, 0
    for t in takes:
        e, n = word_errors(t["reference"], transcript(t))
        errors, words = errors + e, words + n
    return errors / words if words else None


def echo_words(take: dict) -> int:
    """Transcript words that are words of the reply the Mac was speaking."""
    spoken = set(normalise_words(take.get("echo_reference", "")))
    return sum(w in spoken for w in normalise_words(transcript(take)))


def percentile(values: list[float], pct: float) -> float | None:
    import numpy as np
    return float(np.percentile(values, pct)) if values else None


COLUMNS = [
    ("rambles split", lambda s: f"{s['rambles_split']}/{s['rambles']}"),
    ("rambles as one thought", lambda s: f"{s['rambles_one_thought']}/{s['rambles']}"),
    ("short end median s", lambda s: number(s["short_latency_median_s"], 2)),
    ("short end p90 s", lambda s: number(s["short_latency_p90_s"], 2)),
    ("short missed", lambda s: str(s["short_missed"])),
    ("WER ramble", lambda s: percent(s["wer"].get("ramble"))),
    ("WER short", lambda s: percent(s["wer"].get("short"))),
    ("WER command", lambda s: percent(s["wer"].get("command"))),
    ("Claude heard", lambda s: f"{s['claude_heard']}/{s['commands']}"),
    ("echo words", lambda s: str(s["echo_words"])),
    ("transcribe s per audio s", lambda s: number(s["transcribe_s_per_audio_s"], 3)),
    ("peak RSS MB", lambda s: number(s.get("peak_rss_mb"), 0)),
]


def markdown_table(rows: list[tuple[str, dict]]) -> str:
    header = ["configuration"] + [name for name, _ in COLUMNS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, summary in rows:
        lines.append("| " + " | ".join([name] + [cell(summary) for _, cell in COLUMNS]) + " |")
    return "\n".join(lines)


def number(value, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def percent(value) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


# ------------------------------------------------------------------ text

def normalise_words(text: str) -> list[str]:
    """Lowercase words with punctuation dropped, hyphens split and inner apostrophes kept, as WER scoring does."""
    text = re.sub(r"[-_/]", " ", text.lower())
    text = re.sub(r"[^\w\s']", "", text)
    words = [w.strip("'") for w in text.split() if w.strip("'")]
    return [NUMBER_WORDS[int(w)] if w.isdigit() and int(w) < len(NUMBER_WORDS) else w for w in words]


# shortcut: only 0 to 20 are spelled out, extend if prompts gain larger numbers
NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                "fifteen sixteen seventeen eighteen nineteen twenty").split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(substitutions + insertions + deletions, words in the reference) after normalising both."""
    ref, hyp = normalise_words(reference), normalise_words(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1], len(ref)


PAUSE_MARK = re.compile(r"\s*\[pause ([\d.]+) ?s\]\s*")


def reference_text(prompt_text: str) -> str:
    return PAUSE_MARK.sub(" ", prompt_text).strip()


def prompt_pieces(prompt_text: str) -> list[tuple[str, float]]:
    """The prompt's spoken pieces, each with the pause in seconds that follows it."""
    parts = PAUSE_MARK.split(prompt_text)
    texts, pauses = parts[0::2], [float(p) for p in parts[1::2]] + [0.0]
    return [(t.strip(), p) for t, p in zip(texts, pauses)]


# ------------------------------------------------------------------ manifest

def load_manifest(folder: str) -> list[dict]:
    return (vl.read_json(os.path.join(folder, "manifest.json"), {}) or {}).get("takes", [])


def save_take(folder: str, prompt: dict, pcm: bytes):
    """Writes the take as 16 kHz mono wav and records it in the manifest, replacing an earlier take."""
    os.makedirs(folder, exist_ok=True)
    take = {"id": prompt["id"], "category": prompt["category"], "file": f"{prompt['id']}.wav"}
    if prompt["category"] == "silent":
        take.update(reference="", echo_reference=prompt["text"])
    else:
        take["reference"] = reference_text(prompt["text"])

    write_wav(os.path.join(folder, take["file"]), pcm)
    order = {p["id"]: i for i, p in enumerate(PROMPTS)}
    takes = [t for t in load_manifest(folder) if t["id"] != take["id"]] + [take]
    takes.sort(key=lambda t: order.get(t["id"], len(order)))
    vl.write_json(os.path.join(folder, "manifest.json"), {"takes": takes})


def pending_prompts(folder: str, redo: bool) -> list[dict]:
    recorded = set() if redo else {t["id"] for t in load_manifest(folder)
                                   if os.path.exists(os.path.join(folder, t["file"]))}
    return [p for p in PROMPTS if p["id"] not in recorded]


def write_wav(path: str, pcm: bytes):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(listen.RATE)
        w.writeframes(pcm)


def read_wav(path: str) -> bytes:
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (listen.RATE, 1, 2):
            raise ValueError(f"{path} is not 16 kHz mono 16-bit")
        return w.readframes(w.getnframes())


# ------------------------------------------------------------------ prompts

def prompts(category: str, texts: list[str]) -> list[dict]:
    return [{"id": f"{category}-{i:02d}", "category": category, "text": t} for i, t in enumerate(texts, 1)]


PROMPTS = prompts("ramble", [
    "so I think we should [pause 2 s] probably move the voice stuff into its own module before it gets any bigger",
    "okay the thing that keeps bugging me is [pause 1.5 s] the listener cuts me off whenever I stop to think",
    "can you have a look at the test that's failing in the dashboard [pause 2 s] I think it's the date one but I'm not sure",
    "I want the worktrees to share node modules [pause 3 s] but only for the ones that don't run their own installs",
    "right so the plan is [pause 1 s] we record the test set first and then [pause 2 s] we swap the engine",
    "the memory on this Mac is getting really tight [pause 2.5 s] so maybe we stop running three docker stacks at once",
    "what I'd actually like is for it to [pause 2 s] wait until I've finished my sentence before it sends anything",
    "let's rebase the branch onto main [pause 1.5 s] and then open the pull request as a draft for now",
    "I was thinking about the echo problem [pause 3 s] and maybe voice processing just isn't enough on its own",
    "so when the Mac is talking and I say something [pause 2 s] it should stop straight away and listen to me",
    "the commit messages are getting way too long again [pause 1 s] keep them to one line like we agreed",
    "can you check whether the build is still broken on the [pause 2 s] the release branch from yesterday",
    "hmm I'm not sure about that approach [pause 2.5 s] it feels like we're tuning numbers instead of fixing the actual thing",
    "open the settings file and [pause 1.5 s] change the pause back to something shorter like one and a half seconds",
    "I'd like a script that [pause 2 s] goes through every repo and tells me which branches are stale",
    "the problem with whisper is [pause 2 s] it takes about a second per piece and it still mishears Claude as cloud",
    "okay so for the stack of pull requests [pause 3 s] use stitch and don't hand roll the bases this time",
    "when you finish that can you [pause 1 s] run the whole test suite and tell me if anything went red",
    "I keep forgetting where the logs end up [pause 2 s] I think they're somewhere under the quickhands folder in my home",
    "so the menu bar app should [pause 2 s] show a little dot when it's listening and [pause 1.5 s] hide it when it's not",
])

PROMPTS += prompts("short", [
    "yes", "yeah go ahead", "no, not that one", "push it", "do it", "wait", "the second one", "looks good",
    "nope", "sure", "ship it", "hold on", "run the tests", "yeah that's fine", "not yet", "both of them",
    "the left one", "okay", "skip it", "perfect",
])

PROMPTS += prompts("command", [
    "Claude, open Safari and go to GitHub",
    "Claude, run the tests in the quickhands repo",
    "Claude, what's on my calendar this afternoon",
    "Claude, stop talking",
    "Claude, commit this and push the branch",
    "Claude, open the terminal in the dashboard folder",
    "Claude, turn the volume down a bit",
    "Claude, show me the diff for the last commit",
    "Claude, take a screenshot of this window",
    "Claude, close all the Finder windows",
])

PROMPTS += prompts("silent", [
    "I've pushed the branch and opened a draft pull request.",
    "All one hundred and ninety five tests pass.",
    "The build failed on the type check, in the voice logic module.",
    "Do you want me to rebase onto main before I push?",
    "I found three stale branches. Shall I delete them?",
    "Safari is open on the pull request page now.",
    "The listener restarted and the microphone is working again.",
    "Your next meeting is at three, with the design team.",
    "I've changed the pause to one and a half seconds and restarted the listener.",
    "That folder has about two gigabytes of build caches. I can clear them if you like.",
])


if __name__ == "__main__":
    main()
