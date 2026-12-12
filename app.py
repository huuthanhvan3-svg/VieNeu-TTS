"""
Lacia TTS — /tts Flask API for VieNeu-TTS v3 Turbo (CPU / ONNX).

Contract (preserved from the previous Space):
    POST /tts   JSON {"text": "..."}  -> audio/wav
    GET  /      JSON status
    GET  /debug JSON reference/request diagnostics

The voice reference is loaded from VIENEU_REFERENCE_PATH (default
/workspace/Lacia_full.wav) and enrolled once at startup with
VIENEU_MAX_REF_SECONDS (default 32; valid 0 < v <= 300; invalid -> 32).
No reference audio is embedded in this file.
"""
from __future__ import annotations

import io
import os
import resource
import time
import traceback
from typing import Optional

import numpy as np
import soundfile as sf
from flask import Flask, Response, jsonify, request

from vieneu import Vieneu

REFERENCE_PATH = os.getenv("VIENEU_REFERENCE_PATH", "/workspace/Lacia_full.wav")
VOICE_NAME = os.getenv("VIENEU_VOICE_NAME", "Lacia")


def _resolve_max_seconds() -> float:
    raw = os.getenv("VIENEU_MAX_REF_SECONDS", "32")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 32.0
    if not (0.0 < value <= 300.0):
        return 32.0
    return value


MAX_SECONDS = _resolve_max_seconds()
SR = 48000


def _log(msg: str) -> None:
    print(f"[076R9] {msg}", flush=True)


def _peak_rss_mb() -> float:
    # ru_maxrss is KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _samples(x) -> int:
    shape = getattr(x, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[-1])
    return len(x)


def _wrap_engine_logging(tts) -> None:
    """Log the exact arrays handed to the speaker/codec reference encoders."""
    eng = getattr(tts, "engine", None)
    if eng is None:
        return
    try:
        spk = eng._ensure_speaker_encoder()
    except Exception as exc:
        _log(f"speaker encoder unavailable for logging: {exc!r}")
        spk = None
    if spk is not None and hasattr(spk, "embed"):
        orig_embed = spk.embed

        def embed(wav, sr, *args, **kwargs):
            try:
                n = _samples(wav)
                _log(f"speaker_encoder input samples={n} sr={sr} seconds={n / float(sr):.3f}")
            except Exception:
                pass
            return orig_embed(wav, sr, *args, **kwargs)

        try:
            spk.embed = embed
        except Exception:
            pass
    orig_codec = getattr(eng, "_encode_ref_wav", None)
    if orig_codec is not None:

        def codec(wav, sr, *args, **kwargs):
            try:
                n = _samples(wav)
                _log(f"codec_encoder input samples={n} sr={sr} seconds={n / float(sr):.3f}")
            except Exception:
                pass
            return orig_codec(wav, sr, *args, **kwargs)

        try:
            eng._encode_ref_wav = codec
        except Exception:
            pass


app = Flask(__name__)
tts = None
REF_INFO: dict = {}
LAST: dict = {}


def _load_model() -> None:
    global tts, SR, REF_INFO
    if not os.path.exists(REFERENCE_PATH):
        raise RuntimeError(f"reference audio not found: {REFERENCE_PATH}")
    info = sf.info(REFERENCE_PATH)
    _log(
        f"reference path={REFERENCE_PATH} duration={info.duration:.3f}s "
        f"sr={info.samplerate} ch={info.channels}"
    )
    _log(f"VIENEU_MAX_REF_SECONDS={MAX_SECONDS:.3f} peak_rss_mb={_peak_rss_mb():.1f}")
    tts = Vieneu()
    SR = int(tts.sample_rate)
    _wrap_engine_logging(tts)
    tts.add_voice(VOICE_NAME, REFERENCE_PATH, denoise=True, max_seconds=MAX_SECONDS)
    REF_INFO = {
        "voice": VOICE_NAME,
        "reference_path": REFERENCE_PATH,
        "reference_duration_s": round(float(info.duration), 3),
        "max_seconds": float(MAX_SECONDS),
        "sample_rate": SR,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }
    _log(f"voice '{VOICE_NAME}' enrolled; peak_rss_mb={_peak_rss_mb():.1f}")


_load_model()


EN_RE = __import__("re").compile(
    r"\b(?:AI|RAM|CPU|GPU|FBI|ARTEX|Nvidia|Blue Origin|Google|Microsoft|Apple|Meta|Amazon|"
    r"CEO|eBay|iPhone|MacBook|Android|iOS|CRM|API|HTTP|JSON|OpenAI|ChatGPT|TypeSafe|Jev|"
    r"AWS|Gmail|FaceTime|Oregon|Lacia|VieNeu|Edge|USB|Docker|Linux|Windows|Python|Memora|Mem0|"
    r"Skelf|Red Hat|Autodesk|CogMem|Hugging Face|Anthropic|arXiv|Research)\b",
    __import__("re").IGNORECASE,
)

GAP_LANG = 0.1
GAP_DOT = 0.12
GAP_COMMA = 0.06


def split_segments(text: str):
    import re

    toks = re.split(r"([.,:;!?])", text)
    out = []
    for t in toks:
        if not t.strip():
            continue
        if t in ".,:;!?":
            out.append(("PUNC", t))
            continue
        matches = list(EN_RE.finditer(t))
        if not matches:
            out.append(("VI", t.strip()))
            continue
        last = 0
        for idx, m in enumerate(matches):
            if m.start() > last:
                out.append(("VI", t[last:m.start()].strip()))
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(t)
            out.append(("EN", t[m.start():end].strip()))
            last = end
    return [x for x in out if x[1]]


def fix_name(text: str) -> str:
    import re

    return re.sub(r"\bLacia\b", "Lây xi a", text, flags=re.IGNORECASE)


@app.route("/", methods=["GET"])
def index():
    return jsonify(
        {
            "status": "ok",
            "voice": VOICE_NAME,
            "sr": SR,
            "ref": "full",
            "max_seconds": MAX_SECONDS,
            "reference_duration_s": REF_INFO.get("reference_duration_s"),
        }
    )


@app.route("/debug", methods=["GET"])
def debug():
    return jsonify({"reference": REF_INFO, "last": LAST})


@app.route("/tts", methods=["POST"])
def tts_endpoint():
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "missing text"}), 400
    text = fix_name(text)
    try:
        chunks = []
        prev_kind = None
        for kind, val in split_segments(text):
            if kind == "PUNC":
                chunks.append(
                    np.zeros(
                        int(SR * (GAP_DOT if val in ".!?" else GAP_COMMA)),
                        dtype=np.float32,
                    )
                )
                continue
            if prev_kind and prev_kind != kind:
                chunks.append(np.zeros(int(SR * GAP_LANG), dtype=np.float32))
            prev_kind = kind
            a = tts.infer(val, voice=VOICE_NAME)
            chunks.append(a if a.ndim == 1 else a.mean(axis=1))
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        buf = io.BytesIO()
        sf.write(buf, audio.astype(np.float32), SR, format="WAV")
        buf.seek(0)
        LAST.update(
            {
                "ok": True,
                "chars": len(text),
                "output_seconds": round(len(audio) / SR, 3),
                "latency_s": round(time.perf_counter() - t0, 3),
                "peak_rss_mb": round(_peak_rss_mb(), 1),
            }
        )
        _log(
            f"/tts ok chars={len(text)} output_seconds={len(audio) / SR:.3f} "
            f"latency_s={time.perf_counter() - t0:.3f} peak_rss_mb={_peak_rss_mb():.1f}"
        )
        return Response(
            buf.getvalue(),
            mimetype="audio/wav",
            headers={"X-Sample-Rate": str(SR)},
        )
    except Exception as e:
        LAST.update(
            {
                "ok": False,
                "error": str(e),
                "latency_s": round(time.perf_counter() - t0, 3),
                "peak_rss_mb": round(_peak_rss_mb(), 1),
            }
        )
        _log(f"/tts error: {e!r}\n{traceback.format_exc()[-2000:]}")
        return (
            jsonify({"error": str(e), "trace": traceback.format_exc()[-1500:], "text": text}),
            500,
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))