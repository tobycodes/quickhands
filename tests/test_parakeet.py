"""The Parakeet engine: the quickhands-transcribe helper protocol, falling back to Whisper, and choosing the engine."""
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import listen  # noqa: E402
import voice_logic as vl  # noqa: E402

FAKE_HELPER = os.path.join(os.path.dirname(__file__), "fake_transcriber.py")
AUDIO = (7).to_bytes(2, "little", signed=True) * 480 + b"\x01\x00" * 1120   # 1600 samples, the first is 7


@pytest.fixture()
def vdir(tmp_path, monkeypatch):
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))
    d = vl.voice_dir()
    os.makedirs(d, exist_ok=True)
    return d


class FakeWhisper:
    def __init__(self):
        self.loads = 0

    def load(self):
        self.loads += 1
        return lambda pcm: ("whisper heard you", -0.2, 0.01, 1.1)


def fake_helper(*args, starts=None):
    def start():
        if starts is not None:
            starts.append(args)
        return subprocess.Popen([sys.executable, FAKE_HELPER, *args],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return start


def wait_until_ready(transcriber, timeout=10.0):
    deadline = time.monotonic() + timeout
    while transcriber.helper is None:
        assert time.monotonic() < deadline, "the helper never became ready"
        time.sleep(0.01)


def listener_log(d):
    with open(os.path.join(d, "listener.log")) as f:
        return f.read()


def test_audio_goes_to_the_helper_framed_and_each_reply_comes_back(vdir):
    whisper = FakeWhisper()
    transcriber = listen.ParakeetTranscriber(vdir, fake_helper(), whisper.load)
    wait_until_ready(transcriber)

    assert transcriber(AUDIO) == ("1600 samples, first 7", None, None, None)
    assert transcriber(AUDIO[:960]) == ("480 samples, first 7", None, None, None)
    assert whisper.loads == 0
    transcriber.close()


def test_whisper_stands_in_until_the_helper_is_ready(vdir):
    whisper = FakeWhisper()

    def slow_start():
        time.sleep(0.5)
        return fake_helper()()
    transcriber = listen.ParakeetTranscriber(vdir, slow_start, whisper.load)

    assert transcriber(AUDIO)[0] == "whisper heard you"
    wait_until_ready(transcriber)
    assert transcriber(AUDIO)[0] == "1600 samples, first 7"
    assert transcriber.whisper is None   # dropped once Parakeet is ready, it holds over a gigabyte
    transcriber.close()


def test_whisper_takes_over_when_the_helper_cannot_be_built(vdir):
    def cannot_build():
        raise listen.HelperFailed("could not build quickhands-transcribe: swift not found")
    transcriber = listen.ParakeetTranscriber(vdir, cannot_build, FakeWhisper().load)
    time.sleep(0.2)

    assert transcriber(AUDIO)[0] == "whisper heard you"
    assert "swift not found" in listener_log(vdir)


def test_whisper_takes_over_when_the_models_do_not_load(vdir):
    transcriber = listen.ParakeetTranscriber(vdir, fake_helper("--no-ready"), FakeWhisper().load)
    time.sleep(0.5)

    assert transcriber(AUDIO)[0] == "whisper heard you"
    assert transcriber.helper is None
    assert "did not start" in listener_log(vdir)


def test_a_helper_that_dies_is_restarted_and_whisper_covers_the_gap(vdir):
    starts = []
    transcriber = listen.ParakeetTranscriber(vdir, fake_helper("--die-after", "1", starts=starts), FakeWhisper().load)
    wait_until_ready(transcriber)

    assert transcriber(AUDIO)[0] == "1600 samples, first 7"
    assert transcriber(AUDIO)[0] == "whisper heard you"
    wait_until_ready(transcriber)
    assert transcriber(AUDIO)[0] == "1600 samples, first 7"
    assert len(starts) == 2
    transcriber.close()


def test_engine_defaults_to_parakeet_and_an_unknown_one_means_parakeet(vdir):
    assert vl.load_config(vdir)["engine"] == "parakeet"

    vl.write_json(os.path.join(vdir, "config.json"), {"engine": "dragon"})
    assert vl.load_config(vdir)["engine"] == "parakeet"

    vl.write_json(os.path.join(vdir, "config.json"), {"engine": "whisper"})
    assert vl.load_config(vdir)["engine"] == "whisper"


def test_the_whisper_engine_never_starts_the_helper(vdir, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(listen, "Transcriber", lambda model, d: f"whisper {model}")
    monkeypatch.setattr(listen, "ParakeetTranscriber", lambda *a, **kw: pytest.fail("started Parakeet"))
    cfg = {**vl.load_config(vdir), "engine": "whisper"}

    assert listen.make_transcriber(vdir, cfg) == "whisper small.en"


def test_changing_the_engine_replaces_and_closes_the_transcriber(vdir):
    made = []

    class Closable:
        closed = False

        def __call__(self, pcm):
            return "open mail", None, None, None

        def close(self):
            self.closed = True

    def factory(cfg):
        made.append(Closable())
        return made[-1]
    listener = listen.Listener(vdir, mic=None, vad=lambda f: True, transcriber_factory=factory)

    assert listener.current_transcriber() is listener.current_transcriber() is made[0]
    listener.cfg["engine"] = "whisper"
    assert listener.current_transcriber() is made[1]
    assert made[0].closed
