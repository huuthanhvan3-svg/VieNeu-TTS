"""Contract test for the legacy POST /tts WAV endpoint in the CPU server wrapper."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["VIENEU_TTS_WARMUP"] = "0"  # unit test must not download/load weights

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from fastapi.testclient import TestClient

import apps.server as server


def test_index_and_ui_paths():
    with TestClient(server.app) as client:
        assert client.get("/").json() == {"status": "ok", "ui": "/ui", "tts": "/tts"}
        assert client.get("/ui").status_code == 200


def test_tts_missing_text_returns_400():
    with TestClient(server.app) as client:
        resp = client.post("/tts", json={})
        assert resp.status_code == 400
        assert resp.json()["error"] == "missing text"


def test_tts_returns_wav(monkeypatch):
    class FakeTTS:
        sample_rate = 48000

        def infer(self, text, voice=None):
            return np.zeros(48000, dtype=np.float32)

    monkeypatch.setattr(server, "ensure_tts", lambda: FakeTTS())

    with TestClient(server.app) as client:
        resp = client.post("/tts", json={"text": "Xin chào"})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        assert resp.headers["X-Sample-Rate"] == "48000"
        assert len(resp.content) > 44