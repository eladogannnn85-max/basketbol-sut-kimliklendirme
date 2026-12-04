"""Her sistem güncellemesi ve deney sonrasında çalışan bilimsel öz-eleştiri denetçisi."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from shot_id.data.splits import DataLeakageError, validate_no_session_leakage
from shot_id.eval.metrics import RetrievalReport


@dataclass(frozen=True)
class CritiqueFinding:
    """Tek bir öz-eleştiri bulgusu."""

    severity: str  # "CRITICAL" | "WARNING" | "INFO"
    category: str
    message: str
    recommendation: str


@dataclass(frozen=True)
class ExperimentAuditContext:
    """Öz-eleştiri denetimi için gereken deney ve konfigürasyon bağlamı."""

    train_sessions: Sequence[str]
    test_sessions: Sequence[str]
    cross_view_enabled: bool
    dtw_report: RetrievalReport | None
    model_report: RetrievalReport | None
    bone_length_ablation_run: bool
    use_random_y_rotation: bool
    use_canonical_alignment: bool
    is_synthetic_demo: bool = False
    num_players: int = 0
    num_clips: int = 0


@dataclass
class SelfCritiqueReport:
    """Sistem güncellemesi / deney sonrası üretilen öz-eleştiri raporu."""

    findings: list[CritiqueFinding] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(f.severity == "CRITICAL" for f in self.findings)

    def to_markdown(self) -> str:
        lines = ["## Öz-Eleştiri Denetim Raporu (Self-Critique)", ""]
        if not self.findings:
            lines.append("- Kritik sorun bulunamadı.")
            return "\n".join(lines)
        for item in self.findings:
            lines.append(
                f"- **[{item.severity}] ({item.category})**: {item.message} "
                f"-> *Öneri:* {item.recommendation}"
            )
        return "\n".join(lines)


def _check_report_validity(name: str, report: RetrievalReport, findings: list[CritiqueFinding]) -> bool:
    valid = True
    if report.num_queries == 0 or not math.isfinite(report.rank1) or not math.isfinite(report.map_score):
        findings.append(
            CritiqueFinding(
                severity="CRITICAL",
                category="empty_or_nan_evaluation",
                message=(
                    f"{name} değerlendirmesi geçersiz sonuç üretti "
                    f"(num_queries={report.num_queries}, rank1={report.rank1}, mAP={report.map_score})."
                ),
                recommendation="Sorgu-galeri eşleşmesini ve oturum/açı maskelemesini kontrol edin.",
            )
        )
        valid = False
    if report.players_without_valid_queries:
        findings.append(
            CritiqueFinding(
                severity="CRITICAL",
                category="missing_player_coverage",
                message=(
                    f"{name} değerlendirmesinde geçerli sorgusu olmayan oyuncular var: "
                    f"{', '.join(report.players_without_valid_queries)}. "
                    f"Atlanan sorgu={report.num_skipped_queries}."
                ),
                recommendation=(
                    "Her sorgu oyuncusu için maskeleme sonrası aynı oyuncuya ait galeri örneği "
                    "sağlayın veya protokolü geçersiz/eksik olarak raporlayın."
                ),
            )
        )
    elif report.num_skipped_queries:
        findings.append(
            CritiqueFinding(
                severity="WARNING",
                category="skipped_queries",
                message=f"{name} değerlendirmesinde {report.num_skipped_queries} sorgu geçerli eşleşme bulamadığı için atlandı.",
                recommendation="Atlanan sorgu oranını raporlayın ve oturum, görünüm, shot_id filtrelerini inceleyin.",
            )
        )
    return valid


def run_self_critique(ctx: ExperimentAuditContext) -> SelfCritiqueReport:
    """Rehberdeki bilimsel dürüstlük ve mühendislik kurallarına göre öz-eleştiri üretir."""
    findings: list[CritiqueFinding] = []

    # 1. Oturum bazlı veri sızıntısı kontrolü
    try:
        validate_no_session_leakage(ctx.train_sessions, ctx.test_sessions)
    except DataLeakageError as exc:
        findings.append(
            CritiqueFinding(
                severity="CRITICAL",
                category="data_leakage",
                message=str(exc),
                recommendation="Eğitim ve test kümelerini klip değil oturum bazında kesin olarak ayırın.",
            )
        )

    # 2. Kanonik hizalama vs rastgele Y-döndürme çelişkisi
    if ctx.use_random_y_rotation and ctx.use_canonical_alignment:
        findings.append(
            CritiqueFinding(
                severity="CRITICAL",
                category="augmentation_contradiction",
                message="Kanonik hizalama ile rastgele Y-döndürme aynı hatta birlikte etkin.",
                recommendation="Biri yönü sabitlerken diğeri bozar; birini seçip diğerini ablation yapın.",
            )
        )

    # 3. Cross-view değerlendirme kontrolü
    if not ctx.cross_view_enabled:
        findings.append(
            CritiqueFinding(
                severity="WARNING",
                category="cross_view_protocol",
                message="Cross-view maskelemesi kapalı; aynı açıdan kolay eşleşmeler sonucu şişirebilir.",
                recommendation="Sorgu ve galeri için hem farklı oturum hem farklı kamera açısı şartı koyun.",
            )
        )

    # 4. DTW ve Model rapor geçerliliği (NaN / num_queries==0 yakalama)
    dtw_valid = ctx.dtw_report is not None and _check_report_validity(
        "DTW Baseline", ctx.dtw_report, findings
    )
    model_valid = ctx.model_report is not None and _check_report_validity(
        "ST-GCN Model", ctx.model_report, findings
    )

    if ctx.dtw_report is None:
        findings.append(
            CritiqueFinding(
                severity="WARNING",
                category="missing_baseline",
                message="DTW baseline raporu olmadan yalnızca derin model sonucu sunuluyor.",
                recommendation="Aynı protokolde DTW baseline Rank-1 ve mAP değerlerini hesaplayın.",
            )
        )

    # 5. Derin model vs DTW dürüst kıyaslama kontrolü
    if dtw_valid and model_valid and ctx.dtw_report is not None and ctx.model_report is not None:
        if ctx.model_report.rank1 < ctx.dtw_report.rank1:
            findings.append(
                CritiqueFinding(
                    severity="INFO",
                    category="honest_comparison",
                    message=(
                        f"Derin model (Rank-1={ctx.model_report.rank1:.3f}) şu an DTW baseline'ın "
                        f"(Rank-1={ctx.dtw_report.rank1:.3f}) gerisinde. Küçük veride bu beklenen bir durumdur."
                    ),
                    recommendation="Sonucu dürüstçe raporlayın; augmentation, margin ve veri miktarını inceleyin.",
                )
            )
        if ctx.model_report.rank1 <= ctx.model_report.chance_level:
            findings.append(
                CritiqueFinding(
                    severity="WARNING",
                    category="below_chance",
                    message=(
                        f"Model Rank-1 ({ctx.model_report.rank1:.3f}) şans seviyesini "
                        f"({ctx.model_report.chance_level:.3f}) geçemedi."
                    ),
                    recommendation="Triplet margin, öğrenme oranı ve pose visibility filtrelemesini gözden geçirin.",
                )
            )

    # 6. Bone-length shortcut learning kontrolü
    if not ctx.bone_length_ablation_run:
        findings.append(
            CritiqueFinding(
                severity="WARNING",
                category="shortcut_learning",
                message="Kemik uzunluğu (bone-length) normalizasyonu ablation'ı çalıştırılmadı; model uzuv oranlarını ezberleyebilir.",
                recommendation="`--run-ablation` veya `normalize_bones=True` ile karşılaştırmalı ablation koşun.",
            )
        )

    # 7. Sentetik demo veya yetersiz veri uyarısı
    if ctx.is_synthetic_demo:
        findings.append(
            CritiqueFinding(
                severity="INFO",
                category="synthetic_data",
                message="Bu çalışma sentetik demo verisi üzerinde koşuldu; gerçek kamera gürültüsünü yansıtmaz.",
                recommendation="Gerçek 60 fps çok açılı serbest atış çekimleriyle doğrulayın.",
            )
        )
    elif ctx.num_players < 5 or ctx.num_clips < 100:
        findings.append(
            CritiqueFinding(
                severity="WARNING",
                category="data_scarcity",
                message=f"Veri seti küçük (oyuncu={ctx.num_players}, klip={ctx.num_clips}). Aşırı öğrenme riski yüksek.",
                recommendation="En az 5-8 oyuncu ve 2+ ayrı oturumda 300+ klip hedefleyin.",
            )
        )

    return SelfCritiqueReport(findings=findings)
