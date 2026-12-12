"""CPU serving wrapper: Gradio UI + the legacy POST /tts WAV contract.

The Gradio app is the UI; this module mounts it and adds the original API
endpoint used by integrations: ``POST /tts`` with ``{"text": "..."}`` returns
a 48 kHz WAV. The model is the same CPU v3-Turbo ONNX backend the UI uses by
default, so the API and the UI cannot drift onto different engines.
"""
import io
import os

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

import gradio as gr

from apps import gradio_main as gm

WARMUP = os.getenv("VIENEU_TTS_WARMUP", "1") == "1"


def _default_tts():
    """Build the same default CPU v3-Turbo engine the UI selects."""
    from vieneu import Vieneu

    backbone = gm.BACKBONE_CONFIGS.get("VieNeu-TTS-v3-Turbo")
    if backbone is None and gm.BACKBONE_CONFIGS:
        backbone = next(iter(gm.BACKBONE_CONFIGS.values()))
    if backbone is None:
        raise RuntimeError("No v3-Turbo backbone configured in config.yaml")
    return Vieneu(
        mode="v3turbo",
        backbone_repo=backbone["repo"],
        device="cpu",
        precision=backbone.get("precision", "fp32"),
    )


def ensure_tts():
    """Return the shared UI/model instance, loading the default CPU model once."""
    if gm.tts is not None and gm.model_loaded:
        return gm.tts
    tts = _default_tts()
    gm.tts = tts
    gm.model_loaded = True
    return tts


if WARMUP:
    try:
        ensure_tts()
        print("✅ /tts model ready.", flush=True)
    except Exception as exc:  # pragma: no cover - startup diagnostics
        print(f"⚠️ /tts warmup failed (will retry on first request): {exc}", flush=True)


app = FastAPI(title="VieNeu-TTS", version="3.8.3")


@app.get("/")
def index():
    return {"status": "ok", "ui": "/ui", "tts": "/tts"}


@app.post("/tts")
async def tts_endpoint(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"}, status_code=400)
    text = (data.get("text") or "").strip() if isinstance(data, dict) else ""
    if not text:
        return JSONResponse({"error": "missing text"}, status_code=400)
    try:
        tts = ensure_tts()
        voice = getattr(tts, "_default_voice", None)
        wav = tts.infer(text, voice=voice) if voice else tts.infer(text)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        buf = io.BytesIO()
        sf.write(buf, wav, int(tts.sample_rate), format="WAV")
        buf.seek(0)
        return Response(
            buf.getvalue(),
            media_type="audio/wav",
            headers={"X-Sample-Rate": str(int(tts.sample_rate))},
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


app = gr.mount_gradio_app(app, gm.demo, path="/ui")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))