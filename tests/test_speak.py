import importlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quickhands")
sys.path.insert(0, os.path.join(ROOT, "server"))

import speak_worker  # noqa: E402


class FakeProc:
    """Exits at once, or, when held, only once the test calls finish()."""

    def __init__(self, args, pid, held=False):
        self.args, self.pid, self.returncode = args, pid, None
        self.exited = threading.Event()
        self.terminated = False
        if not held:
            self.finish(0)

    def finish(self, code):
        self.returncode = code
        self.exited.set()

    def poll(self):
        return self.returncode

    def wait(self):
        self.exited.wait(3)
        return self.returncode

    def terminate(self):
        self.terminated = True


def wait_until(condition, timeout=3):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "timed out waiting"
        time.sleep(0.01)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A server with a private ~/.quickhands and a Popen that records instead of running."""
    monkeypatch.setenv("QUICKHANDS_BACKEND", "fake")
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(tmp_path))
    monkeypatch.setenv("QUICKHANDS_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "darwin")

    class Env:
        pass
    e = Env()
    e.started, e.procs, e.failing, e.hold = [], [], set(), False

    def fake_popen(args, **kw):
        if args[0] in e.failing:
            raise FileNotFoundError(args[0])
        e.started.append(args)
        e.procs.append(FakeProc(args, 1000 + len(e.started), held=e.hold))
        return e.procs[-1]
    e.server = server = importlib.reload(importlib.import_module("server"))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    e.voice = voice = os.path.join(str(tmp_path), "voice")
    e.config = lambda cfg: json.dump(cfg, open(os.path.join(voice, "config.json"), "w"))
    e.speaking = lambda: json.load(open(os.path.join(voice, "speaking.json")))
    e.drain = lambda: wait_until(lambda: getattr(server, "_speech_queue", None) is None
                                 or server._speech_queue.unfinished_tasks == 0)
    return e


def install_models(voice):
    for path in speak_worker.model_paths(os.path.join(voice, "models", "kokoro")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").close()


def test_speak_uses_kokoro_worker_by_default(env):
    install_models(env.voice)
    assert env.server.speak("Hello there. All done.") == "Speaking."
    env.drain()
    args = env.started[0]
    assert args[:4] == ["uv", "run", "--quiet", "--script"]
    assert args[4].endswith("speak_worker.py")
    assert args[args.index("--voice") + 1] == "af_heart"
    assert args[-1] == "Hello there. All done."
    assert env.speaking()["pid"] == 1001


def test_speak_passes_a_chosen_kokoro_voice(env):
    install_models(env.voice)
    env.config({"voice": "bf_emma"})
    env.server.speak("Hi.")
    env.drain()
    args = env.started[0]
    assert args[args.index("--voice") + 1] == "bf_emma"


def test_speak_uses_say_when_voice_is_mac(env):
    install_models(env.voice)
    env.config({"voice": "mac"})
    env.server.speak("Hello.")
    env.drain()
    assert env.started == [["say", "-r", "210", "Hello."]]
    assert env.speaking()["pid"] == 1001


def test_speak_falls_back_to_say_when_worker_cannot_start(env):
    install_models(env.voice)
    env.failing.add("uv")
    assert env.server.speak("Hello.") == "Speaking."
    env.drain()
    assert env.started == [["say", "-r", "210", "Hello."]]
    assert env.speaking()["pid"] == 1001


def test_speak_uses_say_and_downloads_models_when_missing(env):
    env.server.speak("Hello.")
    env.server.speak("Again.")
    env.drain()
    says = [a for a in env.started if a[0] == "say"]
    warmups = [a for a in env.started if "--warmup" in a]
    assert [s[-1] for s in says] == ["Hello.", "Again."]
    assert len(warmups) == 1
    assert env.speaking()["pid"] == env.started.index(says[-1]) + 1001


def test_speak_off_still_wins(env):
    install_models(env.voice)
    env.config({"speak": False})
    assert "off" in env.server.speak("Hello.")
    assert env.started == []


def test_a_long_reply_is_spoken_whole(env):
    install_models(env.voice)
    text = " ".join(f"This is sentence number {i}." for i in range(36))
    assert 900 <= len(text) < 1000
    env.server.speak(text)
    env.drain()
    assert env.started[0][-1] == text


def test_a_reply_over_the_limit_is_cut_at_a_sentence_end(env):
    install_models(env.voice)
    text = " ".join(f"Sentence {i} is version 1.{i} of the plan." for i in range(80))
    assert len(text) > 2500
    env.server.speak(text)
    env.drain()
    spoken = env.started[0][-1]
    assert 1900 < len(spoken) <= 2000
    assert text.startswith(spoken)
    assert spoken.endswith("of the plan.")


def test_a_second_reply_waits_for_the_first_instead_of_cutting_it_off(env):
    install_models(env.voice)
    env.hold = True
    env.server.speak("First chunk.")
    wait_until(lambda: len(env.procs) == 1)

    assert env.server.speak("Second chunk.") == "Speaking."
    time.sleep(0.1)
    assert len(env.procs) == 1
    assert not env.procs[0].terminated

    env.procs[0].finish(0)
    wait_until(lambda: len(env.procs) == 2)
    assert env.procs[1].args[-1] == "Second chunk."
    env.procs[1].finish(0)
    env.drain()


@pytest.mark.parametrize("returncode, listener_stopped", [(-15, False), (143, False), (0, True)])
def test_an_interrupted_reply_drops_the_queued_ones(env, returncode, listener_stopped):
    install_models(env.voice)
    env.hold = True
    env.server.speak("First chunk.")
    wait_until(lambda: len(env.procs) == 1)
    env.server.speak("Second chunk.")
    env.server.speak("Third chunk.")

    if listener_stopped:
        env.server.vl.write_json(os.path.join(env.voice, "speaking.json"), {**env.speaking(), "until": 0})
    env.procs[0].finish(returncode)
    env.drain()
    assert len(env.procs) == 1

    env.hold = False
    env.server.speak("After the stop.")
    env.drain()
    assert env.procs[-1].args[-1] == "After the stop."


def test_speaking_json_names_the_reply_that_is_playing(env):
    install_models(env.voice)
    env.hold = True
    env.server.speak("First chunk.")
    wait_until(lambda: len(env.procs) == 1)
    env.server.speak("Second chunk.")
    time.sleep(0.1)
    assert env.speaking()["pid"] == env.procs[0].pid
    assert env.speaking()["text"] == "First chunk."

    env.procs[0].finish(0)
    wait_until(lambda: len(env.procs) == 2 and env.speaking().get("pid") == env.procs[1].pid)
    assert env.speaking()["text"] == "Second chunk."
    assert env.speaking()["until"] > time.time() + 1

    env.procs[1].finish(0)
    env.drain()
    assert env.speaking()["until"] <= time.time() + 0.8


@pytest.mark.parametrize("text, sentences", [
    ("Hello there. All done.", ["Hello there.", "All done."]),
    ("Ready? Yes! Go.", ["Ready?", "Yes!", "Go."]),
    ("No final stop", ["No final stop"]),
    ("Version 1.5 is out.  It works…  Great", ["Version 1.5 is out.", "It works…", "Great"]),
    ("   ", []),
])
def test_worker_splits_text_into_sentences(text, sentences):
    assert speak_worker.split_sentences(text) == sentences


def test_each_sentence_ends_in_silence_so_its_last_word_is_not_clipped():
    import numpy as np
    padded = speak_worker.pad_end(np.ones(100, dtype=np.float32), 1000)
    assert len(padded) == 100 + speak_worker.TAIL_SILENCE_S * 1000
    assert not padded[100:].any()
