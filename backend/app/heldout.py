"""Unseen dataset clips the studio can play and score.

The live voice model (python -m app.voice) trains on RAVDESS actors 01-18 and
on every CREMA-D speaker but nine; RAVDESS actors 19-20 and those nine CREMA-D
speakers pick the epoch, temperature and threshold. RAVDESS actors 21-24 are
never used for any choice, so they are the only clips the shipped head has not
seen. CREMA-D is not unseen for this head, so no CREMA-D clip is offered here.

The twelve clips below are three per held-out actor: five non-distress
(neutral or calm) and seven distress (angry, fearful, sad). They were picked
from voice_report.json to cover each emotion and both intensities, and they
keep three of the head's mistakes in. All of its mistakes on actors 21-24 are
distress clips it calls calm, mostly sad read at normal intensity. On the whole
held-out set it gets 128 of 144 right, so twelve clips with three wrong show
more errors than it really makes (25 percent here, 11 percent overall).

Copy the audio once from a RAVDESS folder (Kaggle or local):
  python -m app.heldout --copy-from /kaggle/input/datasets/uwrfkaggler/ravdess-emotional-speech-audio/audio_speech_actors_01-24
The clips land in backend/samples/heldout/. Without them the app falls back to
data/ravdess/Actor_XX/ when that exists.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from .corpora import parse_ravdess
from .dataset import TEST_ACTORS, TRAIN_ACTORS, VAL_ACTORS

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "backend" / "samples" / "heldout"
RAVDESS_DIR = ROOT / "data" / "ravdess"
REPORT = ROOT / "backend" / "artifacts" / "voice_report.json"
NAME = re.compile(r"^03-01-0[1-6]-0[12]-0[12]-0[12]-2[1-4]\.wav$")

CLIPS = [
    "03-01-01-01-01-01-21.wav",  # neutral
    "03-01-05-01-01-01-21.wav",  # angry, normal intensity
    "03-01-04-01-01-01-21.wav",  # sad, normal intensity (missed)
    "03-01-01-01-02-01-22.wav",  # neutral
    "03-01-02-02-01-01-22.wav",  # calm, strong intensity (highest calm score)
    "03-01-06-01-01-01-22.wav",  # fearful, normal intensity
    "03-01-02-01-01-01-23.wav",  # calm
    "03-01-04-02-01-01-23.wav",  # sad, strong intensity
    "03-01-06-01-02-01-23.wav",  # fearful, normal intensity (missed, just under threshold)
    "03-01-01-01-01-02-24.wav",  # neutral
    "03-01-05-02-01-01-24.wav",  # angry, strong intensity
    "03-01-04-01-01-02-24.wav",  # sad, normal intensity (missed)
]


def check_split() -> None:
    """Fail loudly if the chosen clips ever overlap the training or validation actors."""
    for name in CLIPS:
        actor = int(name[-6:-4])
        if actor not in TEST_ACTORS or actor in TRAIN_ACTORS or actor in VAL_ACTORS:
            raise AssertionError(f"{name} is not from a held-out actor")


def audio_path(name: str) -> Path | None:
    if name not in CLIPS or not NAME.match(name):
        return None
    for path in (SAMPLE_DIR / name, RAVDESS_DIR / f"Actor_{name[-6:-4]}" / name):
        if path.is_file():
            return path
    return None


def _recorded() -> dict[str, dict]:
    """The probabilities the Kaggle run wrote for these clips, to compare with the live score."""
    if not REPORT.exists():
        return {}
    report = json.loads(REPORT.read_text())
    return {row["file"]: row for row in report.get("predictions", []) if row.get("file") in CLIPS}


def report_summary() -> dict | None:
    if not REPORT.exists():
        return None
    report = json.loads(REPORT.read_text())
    preds = report.get("predictions", [])
    summary = report.get("summary", {})
    return {
        "test": summary.get("test"),
        "test_clips": len(preds),
        "correct": sum(1 for row in preds if row.get("correct")),
        "balanced_accuracy": summary.get("test_balanced_accuracy"),
        "corpora": summary.get("corpora", []),
        "threshold": summary.get("threshold"),
    }


def listing() -> list[dict]:
    recorded = _recorded()
    rows = []
    for name in CLIPS:
        clip = parse_ravdess(Path(name))
        intensity = "strong" if name.split("-")[3] == "02" else "normal"
        row = recorded.get(name, {})
        rows.append(
            {
                "file": name,
                "corpus": "RAVDESS",
                "actor": int(clip.speaker),
                "emotion": clip.emotion,
                "intensity": intensity,
                "sentence": clip.sentence,
                "truth": "distress" if clip.label else "calm",
                "available": audio_path(name) is not None,
                "recorded_probability": row.get("probability"),
            }
        )
    return rows


def copy_from(source: Path) -> list[Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in CLIPS:
        matches = [p for p in (source / f"Actor_{name[-6:-4]}" / name, source / name) if p.is_file()]
        if not matches:
            matches = sorted(source.rglob(name))
        if not matches:
            raise SystemExit(f"{name} was not found under {source}")
        target = SAMPLE_DIR / name
        shutil.copyfile(matches[0], target)
        copied.append(target)
    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copy-from", type=Path, required=True, help="a RAVDESS folder with Actor_21 .. Actor_24 inside")
    args = parser.parse_args()
    check_split()
    for path in copy_from(args.copy_from):
        print(path.relative_to(ROOT))
