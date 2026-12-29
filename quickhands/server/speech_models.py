"""On-device speech models for the listener: Silero VAD for the per-frame speech flag, and
Smart Turn v3 for whether a pause ends the person's turn. Both run through onnxruntime.

Models download on first use from pinned URLs and are checked against pinned sha256 hashes.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request

import numpy as np

RATE = 16000

MODELS = {
    "silero_vad": (
        "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx",
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    ),
    "smart_turn": (
        "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/"
        "f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
        "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
    ),
}


def fetch_model(models_dir: str, name: str) -> str:
    """Path of the named model in `models_dir`, downloaded and verified first if needed. Raises OSError."""
    url, sha256 = MODELS[name]
    path = os.path.join(models_dir, os.path.basename(url))
    if os.path.exists(path) and file_sha256(path) == sha256:
        return path

    os.makedirs(models_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=models_dir, prefix=".download-")
    os.close(fd)
    try:
        download(url, tmp)
        if file_sha256(tmp) != sha256:
            raise OSError(f"{name} download does not match its pinned sha256")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def download(url: str, path: str):
    with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as f:
        while chunk := response.read(1 << 16):
            f.write(chunk)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def onnx_session(path: str, threads: int = 0):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


class SileroVad:
    """Speech flag per audio frame of any size. Silero reads 512-sample windows, each with the
    64 samples before it, and carries its recurrent state from one window to the next."""

    window = 512
    context = 64
    threshold = 0.5

    def __init__(self, path: str):
        self.session = onnx_session(path, threads=1)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.previous = np.zeros(self.context, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.probability = 0.0

    def __call__(self, frame: bytes) -> bool:
        """Whether the latest complete window holds speech."""
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= self.window:
            self.probability = self.speech_probability(self.pending[:self.window])
            self.pending = self.pending[self.window:]
        return self.probability > self.threshold

    def speech_probability(self, window: np.ndarray) -> float:
        x = np.concatenate([self.previous, window])[None, :]
        out, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": np.array(RATE, dtype=np.int64)})
        self.previous = window[-self.context:]
        return float(out[0][0])


class SmartTurn:
    """Smart Turn v3: the probability that the person has finished their turn, judged from the
    last 8 s of their audio. Preprocessing mirrors github.com/pipecat-ai/smart-turn inference.py."""

    seconds = 8

    def __init__(self, path: str):
        self.session = onnx_session(path)
        self.mel_filters = slaney_mel_filters()
        self.completion_probability(b"\x00\x00" * RATE)   # the first run is ~30x slower, so pay for it at load

    def completion_probability(self, pcm: bytes) -> float:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        audio = last_seconds_padded_at_front(audio, self.seconds)
        features = whisper_log_mel(audio, self.mel_filters)
        return float(self.session.run(None, {"input_features": features[None, :, :]})[0][0][0])


def last_seconds_padded_at_front(audio: np.ndarray, seconds: int) -> np.ndarray:
    n = seconds * RATE
    audio = audio[-n:]
    return np.pad(audio, (n - len(audio), 0))


def whisper_log_mel(audio: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """80-bin log-mel as transformers' WhisperFeatureExtractor makes it, with do_normalize."""
    n_fft, hop = 400, 160
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)

    padded = np.pad(audio.astype(np.float64), n_fft // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    power = np.abs(np.fft.rfft(frames * hann, axis=1)) ** 2

    log_spec = np.log10(np.maximum(1e-10, power @ mel_filters))[:-1].T
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def slaney_mel_filters(n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    """Triangular mel filters, Slaney scale and area-normalised, shaped (n_fft // 2 + 1, n_mels)."""
    fft_freqs = np.linspace(0, RATE // 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(RATE / 2), n_mels + 2))

    widths = np.diff(edges)
    slopes = edges[:, None] - fft_freqs[None, :]
    rising = -slopes[:-2] / widths[:-1, None]
    falling = slopes[2:] / widths[1:, None]
    filters = np.maximum(0, np.minimum(rising, falling))

    filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return filters.T


def hz_to_mel(hz):
    hz = np.asarray(hz, dtype=np.float64)
    log_part = 15.0 + np.log(np.maximum(hz, 1e-10) / 1000.0) * 27.0 / np.log(6.4)
    return np.where(hz >= 1000.0, log_part, 3.0 * hz / 200.0)


def mel_to_hz(mel):
    mel = np.asarray(mel, dtype=np.float64)
    return np.where(mel >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel - 15.0)), 200.0 * mel / 3.0)
