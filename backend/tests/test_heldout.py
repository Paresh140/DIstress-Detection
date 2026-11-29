import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import heldout, main
from app.dataset import TEST_ACTORS


def test_clips_come_only_from_held_out_actors():
    heldout.check_split()
    assert {int(name[-6:-4]) for name in heldout.CLIPS} == set(TEST_ACTORS)


def test_clips_are_balanced_and_keep_mistakes():
    report = json.loads(heldout.REPORT.read_text())
    tested = {row["file"]: row for row in report["predictions"]}
    assert set(heldout.CLIPS) <= set(tested), "every clip must be one the Kaggle run scored as a test clip"
    rows = heldout.listing()
    truths = [row["truth"] for row in rows]
    assert 8 <= len(rows) <= 12
    assert truths.count("calm") >= 4 and truths.count("distress") >= 4
    wrong = [name for name in heldout.CLIPS if not tested[name]["correct"]]
    assert len(wrong) >= 2


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tone = (np.sin(np.linspace(0, 400, 16000)) * 3000).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(tone.tobytes())


class FakeVoice:
    def score(self, path, calm=None):
        assert calm is None, "dataset clips are never scored against the visitor's calm reading"
        return {"probability": 0.2, "threshold": 0.5, "model": "fake"}


def test_predict_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(heldout, "SAMPLE_DIR", tmp_path)
    monkeypatch.setattr(heldout, "RAVDESS_DIR", tmp_path / "none")
    monkeypatch.setattr(main, "_voice_model", lambda: FakeVoice())
    sad = "03-01-04-01-01-01-21.wav"
    _write_wav(tmp_path / sad)
    client = TestClient(main.app)

    listing = client.get("/api/heldout").json()
    available = {row["file"]: row["available"] for row in listing["samples"]}
    assert available[sad] and not available["03-01-01-01-01-01-21.wav"]
    assert listing["report"]["test_clips"] == 144

    assert client.get(f"/api/heldout/{sad}/audio").status_code == 200
    result = client.post(f"/api/heldout/{sad}/predict").json()
    assert result["truth"] == "distress" and result["label"] == "calm" and result["correct"] is False
    assert result["confidence"] == pytest.approx(0.8)
    assert client.post("/api/heldout/03-01-01-01-01-01-21.wav/predict").status_code == 404
    assert client.get("/api/heldout/..%2Fartifacts%2Fvoice_head.pt/audio").status_code == 404
