"""metadata.csv okuma ve anonimlik / şema doğrulama yardımcıları."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = (
    "clip_id",
    "player_id",
    "session_id",
    "camera_view",
    "fps",
    "shooting_hand",
    "shot_id",
    "source",
    "consent_code",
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
    shooting_hand: str
    shot_id: str
    consent_code: str


def _required_text(row: dict[str, str | None], column: str, line_number: int) -> str:
    """Return a non-empty CSV value or raise a row-specific schema error."""
    value = (row.get(column) or "").strip()
    if not value:
        raise ValueError(f"Zorunlu '{column}' alanı boş (CSV satırı {line_number}).")
    return value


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
        for line_number, row in enumerate(reader, start=2):
            try:
                fps = float(_required_text(row, "fps", line_number))
            except ValueError as exc:
                raise ValueError(f"Geçersiz fps (CSV satırı {line_number}): {exc}") from exc
            records.append(
                ClipRecord(
                    clip_id=_required_text(row, "clip_id", line_number),
                    player_id=_required_text(row, "player_id", line_number).upper(),
                    session_id=_required_text(row, "session_id", line_number),
                    camera_view=_required_text(row, "camera_view", line_number),
                    fps=fps,
                    source=_required_text(row, "source", line_number),
                    shooting_hand=_required_text(row, "shooting_hand", line_number).upper(),
                    shot_id=_required_text(row, "shot_id", line_number),
                    consent_code=_required_text(row, "consent_code", line_number),
                )
            )
    validate_metadata(records)
    return records


def validate_metadata(records: list[ClipRecord]) -> None:
    """Anonim oyuncu kodu, zorunlu alanlar, benzersiz klip ve shot/session tutarlılığını doğrular."""
    if not records:
        raise ValueError("Metadata içinde hiç kayıt yok.")
    seen_ids: set[str] = set()
    for rec in records:
        required_values = {
            "clip_id": rec.clip_id,
            "player_id": rec.player_id,
            "session_id": rec.session_id,
            "camera_view": rec.camera_view,
            "shooting_hand": rec.shooting_hand,
            "shot_id": rec.shot_id,
            "source": rec.source,
            "consent_code": rec.consent_code,
        }
        empty = [name for name, value in required_values.items() if not value.strip()]
        if empty:
            raise ValueError(f"Zorunlu metadata alanları boş ({', '.join(empty)}): {rec.clip_id!r}")
        if re.fullmatch(r"P\d+", rec.player_id) is None:
            raise ValueError(
                f"player_id anonim P-kod biçiminde olmalıdır (ör. P01): {rec.player_id!r}"
            )
        if rec.clip_id in seen_ids:
            raise ValueError(f"Yinelenen clip_id: {rec.clip_id}")
        seen_ids.add(rec.clip_id)
        if rec.shooting_hand not in {"R", "L"}:
            raise ValueError(f"Geçersiz shooting_hand ({rec.shooting_hand}): {rec.clip_id}")
        if not math.isfinite(rec.fps) or rec.fps <= 0.0:
            raise ValueError(f"Geçersiz fps ({rec.fps}): {rec.clip_id}")

    shot_sessions: dict[tuple[str, str], str] = {}
    for rec in records:
        key = (rec.player_id, rec.shot_id)
        previous_session = shot_sessions.setdefault(key, rec.session_id)
        if previous_session != rec.session_id:
            raise ValueError(
                f"Aynı oyuncu/shot_id farklı session_id değerlerinde bulundu: "
                f"{rec.player_id}/{rec.shot_id} ({previous_session}, {rec.session_id})."
            )
