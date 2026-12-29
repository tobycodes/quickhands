import json
import os
import sys
import wave

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import bench  # noqa: E402

LOUD = (3000).to_bytes(2, "little", signed=True) * 480
QUIET = (20).to_bytes(2, "little", signed=True) * 480


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))
    return tmp_path


# ----------------------------------------------------------------- word error rate

def test_normalise_words_lowercases_and_drops_punctuation():
    assert bench.normalise_words("Hey, Claude! Open the Read-Me... it's \"done\".") == [
        "hey", "claude", "open", "the", "read", "me", "it's", "done"]


def test_normalise_words_spells_small_numbers_the_way_prompts_do():
    assert bench.normalise_words("stop 3 docker stacks, not 12") == ["stop", "three", "docker", "stacks", "not", "twelve"]


def test_word_errors_counts_substitutions_insertions_and_deletions():
    assert bench.word_errors("open the downloads folder", "open the downloads folder") == (0, 4)
    assert bench.word_errors("open the downloads folder", "open a downloads folder please") == (2, 4)
    assert bench.word_errors("push it", "") == (2, 2)
    assert bench.word_errors("", "um") == (1, 0)


# ------------------------------------------------------------------ prompts

def test_reference_text_drops_pause_markers():
    assert bench.reference_text("so I think [pause 2 s] we should [pause 1.5s] move it") == \
        "so I think we should move it"


def test_prompt_pieces_split_at_pauses():
    assert bench.prompt_pieces("so I think [pause 2 s] we should move it") == [
        ("so I think", 2.0), ("we should move it", 0.0)]
    assert bench.prompt_pieces("yes") == [("yes", 0.0)]


def test_prompts_cover_the_design_test_set():
    counts = {}
    for p in bench.PROMPTS:
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    assert counts == {"ramble": 20, "short": 20, "command": 10, "silent": 10}
    assert all("[pause" in p["text"] for p in bench.PROMPTS if p["category"] == "ramble")
    assert all(p["text"].lower().startswith("claude") for p in bench.PROMPTS if p["category"] == "command")
    assert len({p["id"] for p in bench.PROMPTS}) == 60


# ------------------------------------------------------------------ manifest

def test_save_take_writes_16k_mono_wav_and_manifest(tmp_path):
    prompt = {"id": "silent-01", "category": "silent", "text": "I've pushed the branch."}
    bench.save_take(str(tmp_path), prompt, LOUD * 10)

    manifest = bench.load_manifest(str(tmp_path))
    assert manifest == [{"id": "silent-01", "category": "silent", "reference": "",
                         "echo_reference": "I've pushed the branch.", "file": "silent-01.wav"}]
    with wave.open(str(tmp_path / "silent-01.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 4800)


def test_save_take_replaces_a_retake_and_keeps_the_others(tmp_path):
    ramble = {"id": "ramble-01", "category": "ramble", "text": "so [pause 1 s] then"}
    short = {"id": "short-01", "category": "short", "text": "yes"}
    bench.save_take(str(tmp_path), ramble, LOUD)
    bench.save_take(str(tmp_path), short, LOUD)
    bench.save_take(str(tmp_path), ramble, LOUD)

    manifest = bench.load_manifest(str(tmp_path))
    assert [t["id"] for t in manifest] == ["ramble-01", "short-01"]
    assert manifest[0]["reference"] == "so then"


def test_load_manifest_of_a_missing_folder_is_empty(tmp_path):
    assert bench.load_manifest(str(tmp_path / "nope")) == []


def test_pending_prompts_skip_recorded_takes(tmp_path):
    bench.save_take(str(tmp_path), bench.PROMPTS[0], LOUD)
    pending = bench.pending_prompts(str(tmp_path), redo=False)
    assert bench.PROMPTS[0] not in pending and len(pending) == 59
    assert len(bench.pending_prompts(str(tmp_path), redo=True)) == 60


# ------------------------------------------------------------------ replay

def test_last_voiced_time_finds_the_end_of_speech():
    pcm = QUIET * 10 + LOUD * 20 + QUIET * 30
    assert bench.last_voiced_time(pcm) == pytest.approx(30 * 0.03)


def test_segment_take_drives_the_listener_with_a_simulated_clock(home):
    pcm = QUIET * 10 + LOUD * 20 + QUIET * 120 + LOUD * 20 + QUIET * 10
    loud = lambda f: bench.listen.rms(f) > 1000  # noqa: E731

    utterances = bench.segment_take(pcm, bench.scratch_voice_dir({"turn_detection": "pause"}), vad_factory=lambda: loud)

    end_silence = bench.listen.vl.Segmenter().end_silence
    assert len(utterances) == 2
    assert utterances[0].ended_at == pytest.approx((30 + end_silence) * 0.03)
    assert utterances[1].ended_at <= len(pcm) / 32000 + bench.TAIL_PAD_S


def test_scratch_voice_dir_holds_the_configuration(home):
    d = bench.scratch_voice_dir({"model": "tiny.en", "turn_detection": "smart"})
    assert json.load(open(os.path.join(d, "config.json")))["turn_detection"] == "smart"
    assert d != bench.listen.vl.voice_dir()


# ------------------------------------------------------------------ engines

def test_engine_cmd_follows_the_json_lines_contract(tmp_path):
    fake = tmp_path / "fake_engine.py"
    fake.write_text(
        "import json, sys\n"
        "for f in sys.argv[1:]:\n"
        "    print(json.dumps({'file': f, 'text': 'heard ' + f[-6:-4], 'confidence': 0.9, 'ms': 12}))\n")
    paths = [str(tmp_path / "u0.wav"), str(tmp_path / "u1.wav")]

    results, peak_rss = bench.CommandEngine(f"{sys.executable} {fake}").transcribe(paths)

    assert results == {paths[0]: ("heard u0", 0.012), paths[1]: ("heard u1", 0.012)}
    assert peak_rss > 0


# ------------------------------------------------------------------ report

def take(category, reference, texts, ended=(), speech_end=0.0, echo="", audio_s=1.0):
    return {"category": category, "reference": reference, "echo_reference": echo, "speech_end": speech_end,
            "utterances": [{"text": t, "ended_at": e, "audio_s": audio_s, "transcribe_s": 0.5}
                           for t, e in zip(texts, ended or [0.0] * len(texts))]}


def test_summarise_reports_the_design_metrics():
    takes = [
        take("ramble", "so I think we should move it", ["so I think we should move it"]),
        take("ramble", "then we can ship", ["then we", "can ship"]),
        take("short", "yes", ["yes"], ended=[1.5], speech_end=1.0),
        take("short", "push it", ["push it"], ended=[3.0], speech_end=1.0),
        take("short", "no", ["no"], ended=[1.3], speech_end=1.0),
        take("short", "stop", [], speech_end=1.0),
        take("command", "Claude open Safari", ["Claude, open Safari."]),
        take("command", "Claude run the tests", ["Cloud, run tests"]),
        take("silent", "", ["the branch"], echo="I pushed the branch"),
        take("silent", "", [], echo="Tests pass"),
    ]

    s = bench.summarise(takes)

    assert s["rambles_split"] == 1 and s["rambles"] == 2
    assert s["short_latency_median_s"] == pytest.approx(0.5)
    assert s["short_latency_p90_s"] == pytest.approx(1.7)
    assert s["short_missed"] == 1
    assert s["wer"]["ramble"] == pytest.approx(0.0)
    assert s["wer"]["short"] == pytest.approx(1 / 5)
    assert s["wer"]["command"] == pytest.approx(2 / 7)
    assert s["claude_heard"] == 1 and s["commands"] == 2
    assert s["echo_words"] == 2
    assert s["transcribe_s_per_audio_s"] == pytest.approx(0.5)


def test_markdown_table_has_a_row_per_configuration():
    s = bench.summarise([take("short", "yes", ["yes"], ended=[1.5], speech_end=1.0)])
    table = bench.markdown_table([("fixed / whisper", {**s, "peak_rss_mb": 512.0})])
    lines = table.splitlines()
    assert lines[0].startswith("| configuration |") and "fixed / whisper" in lines[2]
    assert len(lines) == 3


def test_record_while_keeps_what_the_mic_hears_until_the_take_ends():
    mic = bench.listen.FrameQueue()
    mic._push(LOUD)  # heard before the take started

    def read_three_frames():
        for _ in range(3):
            mic._push(LOUD)
        while not mic.q.empty():
            pass

    assert bench.record_while(mic, read_three_frames) == LOUD * 3


def test_segment_take_ends_turns_the_way_the_configuration_says(home, monkeypatch):
    built = []
    monkeypatch.setattr(bench.listen, "speech_detection",
                        lambda d, cfg: built.append(cfg["turn_detection"]) or (None, bench.listen.vl.Segmenter))
    bench.segment_take(QUIET * 10, bench.scratch_voice_dir({"turn_detection": "smart"}))
    assert built == ["smart"]


def test_summarise_counts_a_split_ramble_resumed_soon_enough_as_one_thought():
    def ramble(*pieces):   # (began, ended) of each utterance, in seconds from the take's start
        t = take("ramble", "", ["x"] * len(pieces), ended=[e for _, e in pieces])
        for u, (b, e) in zip(t["utterances"], pieces):
            u["audio_s"] = e - b
        return t

    takes = [
        ramble((0.0, 3.0)),                           # never split
        ramble((0.0, 3.0), (6.5, 9.0)),               # resumed 3.5 s after the first piece ended
        ramble((0.0, 3.0), (5.0, 7.0), (10.9, 12.0)), # each pause under 4 s
        ramble((0.0, 3.0), (7.5, 9.0)),               # resumed too late
        ramble(),                                     # nothing heard
    ]

    s = bench.summarise(takes, continue_s=4)

    assert s["rambles_split"] == 3 and s["rambles_one_thought"] == 3
    assert bench.summarise(takes, continue_s=3)["rambles_one_thought"] == 1


def test_markdown_table_shows_rambles_delivered_as_one_thought():
    s = bench.summarise([take("ramble", "x", ["x"], ended=[1.0])])
    header, _, row = bench.markdown_table([("smart / parakeet", s)]).splitlines()
    assert "rambles as one thought" in header and "| 1/1 |" in row
