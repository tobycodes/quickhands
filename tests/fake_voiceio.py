"""A stand-in for the voiceio helper process: it serves the helper's socket protocol on a real Unix
socket and feeds scripted microphone audio on its stdout, so tests never touch the real mic or speaker."""
from __future__ import annotations

import os
import socket
import tempfile
import threading
import time

import pytest


@pytest.fixture()
def short_vdir(monkeypatch):
    """A voice dir whose socket path fits macOS's 104-byte limit, which pytest's tmp_path exceeds."""
    import voice_logic as vl

    with tempfile.TemporaryDirectory() as home:
        monkeypatch.setenv("QUICKHANDS_HOME", home)
        yield vl.voice_dir()


class FakeVoiceio:
    """Looks like the subprocess.Popen of `voiceio --socket PATH` to the listener.

    `played` records each PLAY as (id, rate, sample_count), `commands` every other line it was sent.
    Each PLAY is answered at once with STARTED and FINISHED, timed as if it played, unless `hold` is set.
    """

    def __init__(self, socket_path: str, ready: str = "READY vp=1", hold: bool = False):
        self.socket_path = socket_path
        self.hold = hold
        self.played: list[tuple[str, int, int]] = []
        self.commands: list[str] = []
        self.returncode = None
        self._playing: dict[str, socket.socket] = {}

        mic_read, self._mic = os.pipe()
        log_read, self._log = os.pipe()
        self.stdout = os.fdopen(mic_read, "rb")
        self.stderr = os.fdopen(log_read, "rb")
        self.stdin = _Stdin(lambda: self.die(0))

        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(socket_path)
        self._listener.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()
        if ready:
            self.log(ready)

    def feed(self, pcm: bytes) -> None:
        os.write(self._mic, pcm)

    def log(self, line: str) -> None:
        os.write(self._log, (line + "\n").encode())

    def die(self, code: int = 1) -> None:
        if self.returncode is not None:
            return
        self.returncode = code
        self._listener.close()
        for fd in (self._mic, self._log):
            os.close(fd)
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.die(-9)

    def _accept(self):
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection: socket.socket):
        reader = connection.makefile("rb")
        for line in reader:
            words = line.decode().split()
            if words[0] == "PLAY":
                item_id, rate, count = words[1], int(words[2]), int(words[3])
                reader.read(count * 4)
                self.played.append((item_id, rate, count))
                self._play(connection, item_id, count / rate)
                continue
            self.commands.append(words[0])
            if words[0] == "PING":
                connection.sendall(b"PONG\n")
            elif words[0] == "STOP":
                for item_id, client in list(self._playing.items()):
                    _send(client, f"STOPPED {item_id} {time.time():.6f}")
                self._playing.clear()

    def _play(self, connection: socket.socket, item_id: str, seconds: float):
        started = time.time()
        _send(connection, f"STARTED {item_id} {started:.6f}")
        if self.hold:
            self._playing[item_id] = connection
            return
        _send(connection, f"FINISHED {item_id} {started + seconds:.6f}")


class _Stdin:
    def __init__(self, on_close):
        self.on_close = on_close

    def close(self):
        self.on_close()


def _send(connection: socket.socket, line: str) -> None:
    try:
        connection.sendall((line + "\n").encode())
    except OSError:
        pass
