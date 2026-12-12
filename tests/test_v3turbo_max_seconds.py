"""Regression tests for Task 076-R6/R7: configurable custom-reference duration.

These tests use fake encoders so they run without downloading model weights.
They assert the duration actually reaching the encoder arrays, not just the
keyword argument, and they cover the default-8s backward-compatible path.
"""
from __future__ import annotations

import ast
import os
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
from vieneu.v3turbo import V3TurboVieNeuTTS

SR = 16000


def _write_wav(path: Path, seconds: float, sr: int = SR) -> Path:
    n = max(1, int(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    data = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    pcm = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    return pcm, sr


class _RecordingEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[float, int, int]] = []

    def prepare_reference(
        self,
        ref_audio,
        *,
        denoise: bool = True,
        use_ref_codes: bool = True,
        max_seconds: float = 8.0,
    ):
        wav, sr = _read_wav(Path(ref_audio))
        max_n = int(max_seconds * sr)
        if len(wav) > max_n:
            wav = wav[:max_n]
        self.calls.append((float(max_seconds), len(wav), sr))
        return np.zeros(4, dtype=np.float32), np.zeros(1, dtype=np.int64)


class _RecordingEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def embed(self, wav, sr: int):
        self.calls.append((len(wav), sr))
        return np.zeros(4, dtype=np.float32)


class _RecordingCodec:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, wav, sr: int):
        self.calls.append((len(wav), sr))
        return np.zeros(1, dtype=np.int64)


def _tts_with(engine: _RecordingEngine) -> V3TurboVieNeuTTS:
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)
    tts.engine = engine
    tts._ref_cache = OrderedDict()
    tts.REF_CACHE_MAX = 32
    tts._preclean_reference_audio = lambda p: str(p)
    return tts


def test_enroll_default_8s_and_cache_key_separates_max_seconds(tmp_path):
    wav = _write_wav(tmp_path / "ref.wav", 40.0)
    engine = _RecordingEngine()
    tts = _tts_with(engine)

    emb1, codes1 = tts.encode_reference(wav)  # backward-compatible default
    emb2, codes2 = tts.encode_reference(wav, max_seconds=32)
    emb3, codes3 = tts.encode_reference(wav, max_seconds=32)  # cache hit

    assert len(engine.calls) == 2
    assert engine.calls[0][0] == 8.0
    assert engine.calls[1][0] == 32.0
    assert engine.calls[1][1] == 32 * SR
    assert len(tts._ref_cache) == 2
    assert np.array_equal(emb1, emb2)
    assert np.array_equal(emb2, emb3)


def test_resolve_ref_and_infer_forward_max_seconds(tmp_path):
    wav = _write_wav(tmp_path / "ref.wav", 40.0)
    tts = _tts_with(_RecordingEngine())
    seen: list[float] = []

    def fake_enroll(ref_audio, denoise, use_ref_codes, max_seconds=8.0):
        seen.append(float(max_seconds))
        return np.zeros(4, dtype=np.float32), np.zeros(1, dtype=np.int64)

    tts._enroll_reference = fake_enroll
    tts._resolve_ref(None, wav, True, True, max_seconds=45)
    assert seen == [45.0]

    tts._infer_chunks = lambda chunks, emb, codes, use, bs, sampling: [
        np.zeros(100, dtype=np.float32) for _ in chunks
    ]
    tts._apply_watermark = lambda x: x
    tts.sample_rate = 48000
    tts.max_batch_size = 1

    tts.infer("Xin chào, đây là test.", ref_audio=wav, max_seconds=45)
    assert seen[-1] == 45.0


def test_infer_batch_forwards_max_seconds(tmp_path):
    wav = _write_wav(tmp_path / "ref.wav", 40.0)
    tts = _tts_with(_RecordingEngine())
    seen: list[float] = []

    def fake_resolve(voice, ref_audio, denoise, use_ref_codes, max_seconds=8.0):
        seen.append(float(max_seconds))
        return np.zeros(4, dtype=np.float32), np.zeros(1, dtype=np.int64)

    tts._resolve_ref = fake_resolve
    tts._infer_chunks = lambda chunks, emb, codes, use, bs, sampling: [
        np.zeros(100, dtype=np.float32) for _ in chunks
    ]
    tts._apply_watermark = lambda x: x
    tts.sample_rate = 48000
    tts.max_batch_size = 1

    tts.infer_batch(["Xin chào 1.", "Xin chào 2."], ref_audio=wav, max_seconds=45)
    assert seen == [45.0]


def _onnx_engine(speaker: _RecordingEncoder, codec: _RecordingCodec) -> OnnxV3LiteEngine:
    eng = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    eng.use_speaker_embedding = True
    eng.denoiser = None
    eng._load_mono = lambda ref, sr=None: _read_wav(Path(ref))
    eng._ensure_speaker_encoder = lambda: speaker
    eng._encode_ref_wav = codec
    return eng


def test_onnx_prepare_reference_trims_to_max_seconds(tmp_path):
    wav = _write_wav(tmp_path / "ref.wav", 40.0)
    speaker, codec = _RecordingEncoder(), _RecordingCodec()
    eng = _onnx_engine(speaker, codec)

    emb, codes = eng.prepare_reference(wav, max_seconds=12)
    assert emb is not None and codes is not None
    assert speaker.calls == [(12 * SR, SR)]
    assert codec.calls == [(12 * SR, SR)]

    speaker2, codec2 = _RecordingEncoder(), _RecordingCodec()
    eng2 = _onnx_engine(speaker2, codec2)
    emb2, codes2 = eng2.prepare_reference(wav)  # default 8s
    assert emb2 is not None and codes2 is not None
    assert speaker2.calls == [(8 * SR, SR)]
    assert codec2.calls == [(8 * SR, SR)]


def test_pytorch_prepare_reference_trims_to_max_seconds(tmp_path):
    pytest.importorskip("torch")
    from vieneu._v3_turbo_engine.inference_v3_turbo import VieNeuTTSv3Turbo

    wav = _write_wav(tmp_path / "ref.wav", 40.0)
    speaker, codec = _RecordingEncoder(), _RecordingCodec()
    eng = VieNeuTTSv3Turbo.__new__(VieNeuTTSv3Turbo)
    eng.denoiser = None
    eng.speaker_encoder = speaker
    eng._load_mono = lambda ref, sr=None: _read_wav(Path(ref))
    eng._encode_ref_wav = codec

    emb, codes = eng.prepare_reference(wav, max_seconds=12, denoise=False, use_ref_codes=True)
    assert emb is not None and codes is not None
    assert speaker.calls == [(12 * SR, SR)]
    assert codec.calls == [(12 * SR, SR)]

    speaker2, codec2 = _RecordingEncoder(), _RecordingCodec()
    eng2 = VieNeuTTSv3Turbo.__new__(VieNeuTTSv3Turbo)
    eng2.denoiser = None
    eng2.speaker_encoder = speaker2
    eng2._load_mono = lambda ref, sr=None: _read_wav(Path(ref))
    eng2._encode_ref_wav = codec2
    emb2, codes2 = eng2.prepare_reference(wav, denoise=False, use_ref_codes=True)
    assert emb2 is not None and codes2 is not None
    assert speaker2.calls == [(8 * SR, SR)]
    assert codec2.calls == [(8 * SR, SR)]


def _gradio_helpers() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "apps" / "gradio_main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_resolve_reference_max_seconds", "_encode_reference_compat"}
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == 2, f"expected 2 helpers, found {len(funcs)}"
    mod = ast.Module(body=funcs, type_ignores=[])
    ns: dict[str, Any] = {"os": os}
    exec(compile(mod, str(path), "exec"), ns)
    return ns


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, 32.0),
        ("0", 32.0),
        ("-1", 32.0),
        ("301", 32.0),
        ("abc", 32.0),
        ("nan", 32.0),
        ("inf", 32.0),
        ("12.5", 12.5),
        ("300", 300.0),
    ],
)
def test_gradio_reference_max_seconds_fallback(monkeypatch, raw, expected):
    ns = _gradio_helpers()
    if raw is None:
        monkeypatch.delenv("VIENEU_MAX_REF_SECONDS", raising=False)
    else:
        monkeypatch.setenv("VIENEU_MAX_REF_SECONDS", raw)
    assert ns["_resolve_reference_max_seconds"]() == expected


def test_gradio_compat_helper_uses_max_seconds_when_supported(monkeypatch):
    ns = _gradio_helpers()
    monkeypatch.setenv("VIENEU_MAX_REF_SECONDS", "45")

    class Supported:
        def encode_reference(self, ref_audio, denoise: bool = True, max_seconds: float = 8.0):
            return ("supported", float(max_seconds))

    class Legacy:
        def encode_reference(self, ref_audio, denoise: bool = True):
            return ("legacy", None)

    assert ns["_encode_reference_compat"](Supported(), "x.wav")[1] == 45.0
    assert ns["_encode_reference_compat"](Legacy(), "x.wav")[0] == "legacy"


def test_add_voice_forwards_max_seconds(tmp_path):
    wav = _write_wav(tmp_path / "ref.wav", 60.0)
    engine = _RecordingEngine()
    tts = _tts_with(engine)
    tts._preset_voices = {}
    tts._default_voice = ""
    tts.default_style = "tu_nhien"
    tts.save_voices = lambda *a, **k: None

    tts.add_voice("test", wav, max_seconds=45)
    assert engine.calls[-1][0] == 45.0
    assert engine.calls[-1][1] == 45 * SR