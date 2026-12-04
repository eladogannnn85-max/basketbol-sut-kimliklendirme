"""Proje yapılandırma sınıfları ve YAML yükleyicisi."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class PoseConfig:
    """MediaPipe pose çıkarma ayarları."""

    model_complexity: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_visibility: float = 0.5


@dataclass
class FeatureConfig:
    """Öznitelik çıkarımı ve normalizasyon ayarları."""

    sequence_length: int = 64
    savgol_window: int = 9
    savgol_polyorder: int = 2
    min_valid_frames: int = 5
    max_interp_gap_frames: int | None = 5
    normalize_bones: bool = False


@dataclass
class AugmentationConfig:
    """Kamera açısı veri artırma ayarları."""

    use_random_y_rotation: bool = True
    max_rotation_deg: float = 60.0
    use_canonical_alignment: bool = False

    def validate(self) -> None:
        """Bölüm 5 çelişki uyarısını ve açı sınırlarını doğrular."""
        if self.use_random_y_rotation and self.use_canonical_alignment:
            raise ValueError(
                "Kanonik hizalama ile rastgele Y-ekseni döndürme aynı hatta "
                "birlikte kullanılamaz; biri yönü sabitler, diğeri bozar."
            )
        if self.max_rotation_deg < 0.0:
            raise ValueError("max_rotation_deg negatif olamaz.")


@dataclass
class ModelConfig:
    """ST-GCN benzeri iskelet encoder ve metric learning ayarları."""

    embedding_dim: int = 64
    triplet_margin: float = 0.3


@dataclass
class TrainingConfig:
    """Eğitim döngüsü ayarları."""

    epochs: int = 200
    steps_per_epoch: int = 20
    players_per_batch: int = 8
    clips_per_player: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "cpu"


@dataclass
class EvaluationConfig:
    """Değerlendirme protokolü ayarları."""

    cross_view: bool = True
    require_session_split: bool = True


@dataclass
class ProjectConfig:
    """Tüm alt yapılandırmaları birleştiren kök ayar nesnesi."""

    pose: PoseConfig = field(default_factory=PoseConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        """Tüm alt yapılandırmaların tutarlılığını ve geçerliliğini kontrol eder."""
        self.augmentation.validate()
        if not (0.0 <= self.pose.min_visibility <= 1.0):
            raise ValueError("pose.min_visibility [0, 1] aralığında olmalıdır.")
        if not (0.0 <= self.pose.min_detection_confidence <= 1.0):
            raise ValueError("pose.min_detection_confidence [0, 1] aralığında olmalıdır.")
        if not (0.0 <= self.pose.min_tracking_confidence <= 1.0):
            raise ValueError("pose.min_tracking_confidence [0, 1] aralığında olmalıdır.")
        if self.features.sequence_length < 2:
            raise ValueError("features.sequence_length en az 2 olmalıdır.")
        if self.features.min_valid_frames < 1:
            raise ValueError("features.min_valid_frames en az 1 olmalıdır.")
        if self.features.max_interp_gap_frames is not None and (
            type(self.features.max_interp_gap_frames) is not int
            or self.features.max_interp_gap_frames < 0
        ):
            raise ValueError("features.max_interp_gap_frames sıfır veya pozitif tam sayı ya da null olmalıdır.")
        if self.features.savgol_window % 2 == 0 or self.features.savgol_window < 3:
            raise ValueError("savgol_window tek sayı ve >= 3 olmalıdır.")
        if self.features.savgol_polyorder < 0 or self.features.savgol_polyorder >= self.features.savgol_window:
            raise ValueError("savgol_polyorder [0, savgol_window) aralığında olmalıdır.")
        if self.model.embedding_dim < 1:
            raise ValueError("model.embedding_dim en az 1 olmalıdır.")
        if self.model.triplet_margin < 0.0:
            raise ValueError("model.triplet_margin negatif olamaz.")
        if self.training.epochs < 1 or self.training.steps_per_epoch < 1:
            raise ValueError("training.epochs ve steps_per_epoch en az 1 olmalıdır.")
        if self.training.players_per_batch < 2 or self.training.clips_per_player < 2:
            raise ValueError("Triplet learning için players_per_batch >= 2 ve clips_per_player >= 2 olmalıdır.")
        if self.training.learning_rate <= 0.0:
            raise ValueError("training.learning_rate pozitif olmalıdır.")


def _update_dataclass(obj: Any, data: dict[str, Any] | None, section: str) -> None:
    if not data:
        return
    valid_names = {f.name for f in fields(obj)}
    unknown = set(data.keys()) - valid_names
    if unknown:
        raise ValueError(f"'{section}' bölümünde bilinmeyen ayar anahtarları: {sorted(unknown)}")
    for key, val in data.items():
        setattr(obj, key, val)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """YAML dosyasından ProjectConfig yükler; yol verilmezse varsayılanları döner."""
    cfg = ProjectConfig()
    if path is None:
        cfg.validate()
        return cfg

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "YAML yüklemek için `pyyaml` gereklidir: pip install pyyaml"
        ) from exc

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed_sections = {"project", "pose", "features", "augmentation", "model", "training", "evaluation"}
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Bilinmeyen YAML yapılandırma bölümleri: {sorted(unknown_sections)}")

    _update_dataclass(cfg.pose, raw.get("pose"), "pose")
    _update_dataclass(cfg.features, raw.get("features"), "features")
    _update_dataclass(cfg.augmentation, raw.get("augmentation"), "augmentation")
    _update_dataclass(cfg.model, raw.get("model"), "model")
    _update_dataclass(cfg.training, raw.get("training"), "training")
    _update_dataclass(cfg.evaluation, raw.get("evaluation"), "evaluation")
    cfg.validate()
    return cfg
