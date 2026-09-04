import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from validate_smoke_run import validate_smoke_manifest  # noqa: E402


def _smoke_run(tmp_path: Path) -> Path:
    (tmp_path / "checkpoint-10").mkdir()
    checkpoint = tmp_path / "final-checkpoint"
    checkpoint.mkdir()
    metrics = tmp_path / "metrics_smoke.csv"
    fields = [
        "step",
        "loss",
        "reward",
        "snr/n_groups",
        "snr/n_kept",
        "snr/zero_variance_groups",
        "snr/advantage_std",
        "snr/structured_call_fraction",
    ]
    with metrics.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "step": 20,
                "loss": 0.3,
                "reward": 0.25,
                "snr/n_groups": 4,
                "snr/n_kept": 2,
                "snr/zero_variance_groups": 2,
                "snr/advantage_std": 0.4,
                "snr/structured_call_fraction": 1.0,
            }
        )
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "complete",
                "smoke": True,
                "resumed_at": "2026-09-05T00:00:00Z",
                "resume_from_checkpoint": str(tmp_path / "checkpoint-10"),
                "metrics": str(metrics),
                "final_checkpoint": str(checkpoint),
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_smoke_validator_requires_gradient_signal_four_groups_checkpoint_and_resume(tmp_path):
    report = validate_smoke_manifest(_smoke_run(tmp_path))
    assert report == {
        "last_step": 20,
        "finite_loss": True,
        "four_groups": True,
        "reward_variance": True,
        "nonzero_advantage": True,
        "structured_calls": True,
        "kept_groups": True,
        "checkpoint": True,
        "resume": True,
    }


def test_smoke_validator_rejects_flat_advantage_or_missing_resume(tmp_path):
    manifest = _smoke_run(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    del payload["resumed_at"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="resume"):
        validate_smoke_manifest(manifest)

    payload["resumed_at"] = "now"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    metrics = Path(payload["metrics"])
    with metrics.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["snr/advantage_std"] = "0.0"
    with metrics.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="advantage"):
        validate_smoke_manifest(manifest)
