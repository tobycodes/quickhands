import os
import shutil
import subprocess
import sys
import wave

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import voice_logic as vl  # noqa: E402

FRAME = b"\x01\x00" * 480


@pytest.fixture()
def vdir(tmp_path, monkeypatch):
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))
    return vl.voice_dir()


class FakeTurnModel:
    """Answers each turn check from a script and remembers how much audio it was given."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.heard_frames = []

    def __call__(self, pcm: bytes) -> bool:
        self.heard_frames.append(len(pcm) // len(FRAME))
        return self.answers.pop(0)


def frames_until_utterance(seg, flags):
    """How many frames were fed when the utterance came out, or None if it never did."""
    for i, is_speech in enumerate(flags, 1):
        if seg.feed(FRAME, is_speech):
            return i
    return None


def test_a_pause_judged_incomplete_does_not_end_the_utterance():
    model = FakeTurnModel(False, False)
    seg = vl.Segmenter(end_silence=100, is_turn_complete=model)

    flags = [True] * 40 + [False] * 30 + [True] * 40 + [False] * 30

    assert frames_until_utterance(seg, flags) is None
    assert len(model.heard_frames) == 2
    assert seg.active


def test_a_pause_judged_complete_ends_the_utterance_within_about_200_ms():
    model = FakeTurnModel(True)
    seg = vl.Segmenter(end_silence=100, is_turn_complete=model)

    ended_at = frames_until_utterance(seg, [True] * 40 + [False] * 100)

    assert ended_at is not None and (ended_at - 40) * 30 <= 210
    assert model.heard_frames == [ended_at]


def test_the_turn_model_hears_the_whole_utterance_so_far():
    model = FakeTurnModel(False, True)
    seg = vl.Segmenter(end_silence=100, is_turn_complete=model)

    frames_until_utterance(seg, [True] * 40 + [False] * 10 + [True] * 40 + [False] * 10)

    assert model.heard_frames[1] > model.heard_frames[0] + 40


def test_the_pause_cap_ends_the_utterance_when_the_model_keeps_saying_no():
    seg = vl.Segmenter(end_silence=100, is_turn_complete=FakeTurnModel(False))

    assert frames_until_utterance(seg, [True] * 40 + [False] * 200) == 40 + 100


def test_pause_mode_never_asks_and_ends_after_the_fixed_pause():
    seg = vl.Segmenter()

    assert seg.is_turn_complete is None
    assert frames_until_utterance(seg, [True] * 40 + [False] * 200) == 40 + seg.end_silence


def test_config_defaults_to_smart_turn_detection_with_a_three_second_cap(vdir):
    cfg = vl.load_config(vdir)

    assert cfg["turn_detection"] == "smart" and cfg["max_pause_s"] == 3


def test_an_unknown_turn_detection_setting_means_smart(vdir):
    vl.write_json(os.path.join(vdir, "config.json"), {"turn_detection": "psychic"})

    assert vl.load_config(vdir)["turn_detection"] == "smart"


def test_smart_mode_builds_segmenters_that_ask_the_turn_model(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen.speech_models, "SileroVad", lambda path: (lambda frame: True))
    monkeypatch.setattr(listen.speech_models, "SmartTurn", lambda path: FakeSmartTurn(0.9))
    monkeypatch.setattr(listen.speech_models, "fetch_model", lambda models_dir, name: name)

    vad, new_segmenter = listen.speech_detection(vdir, vl.load_config(vdir))
    seg = new_segmenter()

    assert seg.end_silence == 100 and seg.is_turn_complete is not None
    assert seg.is_turn_complete(FRAME * 40) is True
    assert "turn complete" in open(os.path.join(vdir, "listener.log")).read()


def test_pause_mode_builds_the_fixed_pause_segmenter(vdir, monkeypatch):
    import listen
    monkeypatch.setattr(listen.speech_models, "fetch_model", lambda models_dir, name: name)
    monkeypatch.setattr(listen.speech_models, "SileroVad", lambda path: (lambda frame: True))
    vl.write_json(os.path.join(vdir, "config.json"), {"turn_detection": "pause"})

    vad, new_segmenter = listen.speech_detection(vdir, vl.load_config(vdir))
    seg = new_segmenter()

    assert seg.is_turn_complete is None and seg.end_silence == vl.Segmenter().end_silence


def test_falls_back_to_pause_mode_when_the_models_cannot_be_loaded(vdir, monkeypatch):
    import listen

    def offline(models_dir, name):
        raise OSError("no network")

    monkeypatch.setattr(listen.speech_models, "fetch_model", offline)

    vad, new_segmenter = listen.speech_detection(vdir, vl.load_config(vdir))
    seg = new_segmenter()

    assert seg.is_turn_complete is None and seg.end_silence == vl.Segmenter().end_silence
    assert vad((3000).to_bytes(2, "little", signed=True) * 480) is True   # the loudness gate alone still works
    assert "pause" in open(os.path.join(vdir, "listener.log")).read()


def test_a_corrupt_download_is_rejected(tmp_path, monkeypatch):
    import speech_models as sm
    monkeypatch.setattr(sm, "download", lambda url, path: open(path, "wb").write(b"not a model"))

    with pytest.raises(OSError):
        sm.fetch_model(str(tmp_path), "smart_turn")
    assert not os.listdir(tmp_path)


class FakeSmartTurn:
    def __init__(self, probability):
        self.probability = probability

    def completion_probability(self, pcm: bytes) -> float:
        return self.probability


# ------------------------------------------------------------------ real models

@pytest.fixture(scope="module")
def models_dir(request):
    pytest.importorskip("onnxruntime")
    import speech_models as sm
    d = str(request.config.cache.mkdir("quickhands-models"))
    try:
        for name in sm.MODELS:
            sm.fetch_model(d, name)
    except OSError as e:
        pytest.skip(f"models unavailable: {e}")
    return d


def say(tmp_path, text: str) -> bytes:
    if not shutil.which("say"):
        pytest.skip("needs macOS say")
    path = str(tmp_path / "said.wav")
    # Samantha, the default voice, ends a trailing clause with a falling, finished-sounding tone.
    if subprocess.run(["say", "-v", "Daniel", "-o", path, "--data-format=LEI16@16000", text]).returncode:
        subprocess.run(["say", "-o", path, "--data-format=LEI16@16000", text], check=True)
    with wave.open(path) as w:
        return w.readframes(w.getnframes())


def test_smart_turn_ranks_a_finished_sentence_above_one_that_trails_off(models_dir, tmp_path):
    import speech_models as sm
    smart_turn = sm.SmartTurn(sm.fetch_model(models_dir, "smart_turn"))
    pause = b"\x00\x00" * 3200   # the 200 ms pause after which the listener asks

    finished = smart_turn.completion_probability(say(tmp_path, "Please open my calendar for tomorrow.") + pause)
    trailing = smart_turn.completion_probability(say(tmp_path, "so what I was thinking is that we could") + pause)

    assert 0 <= trailing < finished <= 1


def test_silero_flags_speech_but_not_silence(models_dir, tmp_path):
    import speech_models as sm
    silero = sm.SileroVad(sm.fetch_model(models_dir, "silero_vad"))
    frame_bytes = 960
    audio = say(tmp_path, "Hey Claude, open Safari and go to the news.")

    speech_flags = [silero(audio[i:i + frame_bytes]) for i in range(0, len(audio) - frame_bytes, frame_bytes)]
    silence_flags = [silero(b"\x00\x00" * 480) for _ in range(50)]

    assert sum(speech_flags) > len(speech_flags) / 2
    assert not any(silence_flags[10:])
