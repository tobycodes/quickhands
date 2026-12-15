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
import voice_logic as vl  # noqa: E402
from fake_voiceio import FakeVoiceio, short_vdir  # noqa: E402,F401


class FakeProc:
    """Exits at once, or, when held, only once the test calls finish()."""

    def __init__(self, args, pid, held=False, output=()):
        self.args, self.pid, self.returncode = args, pid, None
        self.exited = threading.Event()
        self.terminated = False
        self.stdout = self._print_then_exit(list(output))
        if not held:
            self.finish(0)

    def _print_then_exit(self, lines):
        yield from lines
        self.exited.wait(3)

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
    e.started, e.procs, e.failing, e.hold, e.output = [], [], set(), False, []

    def fake_popen(args, **kw):
        if args[0] in e.failing:
            raise FileNotFoundError(args[0])
        e.started.append(args)
        e.procs.append(FakeProc(args, 1000 + len(e.started), held=e.hold, output=e.output))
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


def test_until_is_when_the_worker_says_its_sound_ends(env):
    install_models(env.voice)
    env.hold = True
    sound_ends = time.time() + 0.2
    env.output = [f"until {sound_ends:.3f}\n"]
    env.server.speak("Want me to commit and push them?")
    wait_until(lambda: len(env.procs) == 1)
    wait_until(lambda: env.speaking()["until"] == pytest.approx(sound_ends, abs=0.01))

    env.procs[0].finish(0)               # the process exits a while after its sound has stopped
    env.drain()
    assert env.speaking()["until"] == pytest.approx(sound_ends, abs=0.01)


def test_worker_reports_when_its_last_sentence_stops_sounding(monkeypatch, capsys):
    import types
    sd = types.SimpleNamespace(play=lambda samples, rate: None, wait=lambda: None,
                               get_stream=lambda: types.SimpleNamespace(latency=0.05))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    before = time.time()
    speak_worker.speak(OneSecondPerWord(), ["Two words.", "Three more words."], "af_heart", 1.0,
                       play=True, started=before)
    printed = capsys.readouterr().out.split()
    assert len(printed) == 2 and printed[0] == "until"
    assert before + 3.049 <= float(printed[1]) <= time.time() + 3.051   # printed to the millisecond


class OneSecondPerWord:
    def create(self, sentence, voice, speed):
        import numpy as np
        return np.zeros(24000 * len(sentence.split()), dtype=np.float32), 24000


def no_sounddevice(monkeypatch):
    import types

    def refuse(*args, **kw):
        raise AssertionError("played with sounddevice")
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(play=refuse, wait=refuse))


def test_speaking_json_follows_the_sound_voiceio_reports(env):
    install_models(env.voice)
    env.hold = True
    sound_starts, sound_ends = time.time() + 1, time.time() + 3
    env.output = [f"at {sound_starts:.3f}\n", f"until {sound_ends:.3f}\n"]
    env.server.speak("Want me to commit and push them?")
    wait_until(lambda: len(env.procs) == 1)
    wait_until(lambda: env.speaking()["until"] == pytest.approx(sound_ends, abs=0.01))
    assert env.speaking()["at"] == pytest.approx(sound_starts, abs=0.01)
    assert env.speaking()["via"] == "voiceio"

    env.procs[0].finish(0)
    env.drain()
    assert env.speaking()["until"] == pytest.approx(sound_ends, abs=0.01)


def test_worker_plays_through_voiceio_and_reports_the_real_sound(short_vdir, monkeypatch, capsys):
    no_sounddevice(monkeypatch)
    helper = FakeVoiceio(vl.voiceio_socket(short_vdir))
    speak_worker.speak(OneSecondPerWord(), ["Two words.", "Three more words."], "af_heart", 1.0,
                       play=True, started=time.time(), helper_socket=vl.voiceio_socket(short_vdir))
    assert helper.played == [("0", 24000, 48000), ("1", 24000, 72000)]

    (at_word, at), (until_word, until) = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert (at_word, until_word) == ("at", "until")
    assert float(until) - float(at) == pytest.approx(3, abs=0.1)
    helper.die(0)


def test_worker_plays_itself_when_voiceio_is_not_running(short_vdir, monkeypatch):
    import types
    played = []
    sd = types.SimpleNamespace(play=lambda samples, rate: played.append(rate), wait=lambda: None,
                               get_stream=lambda: types.SimpleNamespace(latency=0.05))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    open(vl.voiceio_socket(short_vdir), "w").close()        # left behind by a helper that crashed

    speak_worker.speak(OneSecondPerWord(), ["Hi."], "af_heart", 1.0, play=True, started=time.time(),
                       helper_socket=vl.voiceio_socket(short_vdir))
    assert played == [24000]


def test_sigterm_tells_voiceio_to_stop(short_vdir, monkeypatch):
    import signal
    no_sounddevice(monkeypatch)
    helper = FakeVoiceio(vl.voiceio_socket(short_vdir), hold=True)

    def stop_when_playing():
        wait_until(lambda: helper.played)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=stop_when_playing, daemon=True).start()

    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as exited:
            speak_worker.speak(OneSecondPerWord(), ["Two words."], "af_heart", 1.0, play=True,
                               started=time.time(), helper_socket=vl.voiceio_socket(short_vdir))
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert exited.value.code == 143
    wait_until(lambda: "STOP" in helper.commands)
    helper.die(0)


def test_worker_stops_sending_sentences_once_voiceio_stops_them(short_vdir, monkeypatch, capsys):
    no_sounddevice(monkeypatch)
    socket_path = vl.voiceio_socket(short_vdir)
    helper = FakeVoiceio(socket_path, hold=True)

    class StoppedDuringSecondSentence(OneSecondPerWord):
        calls = 0

        def create(self, sentence, voice, speed):
            self.calls += 1
            if self.calls == 2:
                speak_worker.stop_playback(socket_path)    # the listener heard the person cut in
                wait_until(lambda: "STOP" in helper.commands)
                time.sleep(0.1)
            return super().create(sentence, voice, speed)

    speak_worker.speak(StoppedDuringSecondSentence(), ["One.", "Two.", "Three."], "af_heart", 1.0,
                       play=True, started=time.time(), helper_socket=socket_path)
    assert [item_id for item_id, _, _ in helper.played] == ["0"]
    assert "until" not in capsys.readouterr().out
    helper.die(0)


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
