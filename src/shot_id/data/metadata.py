"""metadata.csv okuma ve anonimlik / şema doğrulama yardımcıları."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = (
    "clip_id",
    "player_id",
    "session_id",
    "camera_view",
    "fps",
    "source",
)


@dataclass(frozen=True)
class ClipRecord:
    """Tek bir şut klibinin üst verisi."""

    clip_id: str
    player_id: str
    session_id: str
    camera_view: str
    fps: float
    source: str
    shooting_hand: str = "R"
    shot_id: str = ""
    consent_code: str = ""


def load_metadata(csv_path: str | Path) -> list[ClipRecord]:
    """metadata.csv dosyasını okuyup doğrulanmış ClipRecord listesi döner."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Boş metadata dosyası: {path}")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Eksik metadata sütunları: {missing}")

        records: list[ClipRecord] = []
        for row in reader:
            records.append(
                ClipRecord(
                    clip_id=row["clip_id"].strip(),
                    player_id=row["player_id"].strip(),
                    session_id=row["session_id"].strip(),
                    camera_view=row["camera_view"].strip(),
                    fps=float(row["fps"]),
                    source=row["source"].strip(),
                    shooting_hand=(row.get("shooting_hand") or "R").strip().upper(),
                    shot_id=(row.get("shot_id") or "").strip(),
                    consent_code=(row.get("consent_code") or "").strip(),
                )
            )
    validate_metadata(records)
    return records


def validate_metadata(records: list[ClipRecord]) -> None:
    """Tekil clip_id, geçerli atış kolu, sonlu fps ve temel tutarlılığı doğrular."""
    if not records:
        raise ValueError("Metadata içinde hiç kayıt yok.")
    seen_ids: set[str] = set()
    for rec in records:
        if not rec.clip_id or not rec.player_id or not rec.session_id:
            raise ValueError(f"Boş kimlik alanı içeren kayıt: {rec}")
        if rec.clip_id in seen_ids:
            raise ValueError(f"Yinelenen clip_id: {rec.clip_id}")
        seen_ids.add(rec.clip_id)
        if rec.shooting_hand not in {"R", "L"}:
            raise ValueError(f"Geçersiz shooting_hand ({rec.shooting_hand}): {rec.clip_id}")
        if not math.isfinite(rec.fps) or rec.fps <= 0.0:
            raise ValueError(f"Geçersiz fps ({rec.fps}): {rec.clip_id}")
