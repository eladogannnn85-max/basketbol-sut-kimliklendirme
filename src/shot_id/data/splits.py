"""Oturum bazlı, veri sızıntısını önleyen eğitim/test bölme kuralları."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


class DataLeakageError(ValueError):
    """Eğitim ve test oturumları veya aynı şut kayıtları arasında sızıntı tespit edildiğinde fırlatılır."""


def effective_session_keys(
    player_ids: Sequence[str],
    session_ids: Sequence[str],
) -> list[str]:
    """Farklı oyuncuların aynı kısa oturum adını (ör. 'S1') kullanması durumunda
    çarpışmayı önlemek için (player_id::session_id) anahtarı üretir."""
    if len(player_ids) != len(session_ids):
        raise ValueError("player_ids ve session_ids uzunlukları eşit olmalıdır.")
    return [f"{p}::{s}" for p, s in zip(player_ids, session_ids)]


def effective_shot_keys(
    player_ids: Sequence[str],
    shot_ids: Sequence[str],
) -> list[str]:
    """Scope shot IDs by player so per-player shot numbering cannot collide."""
    if len(player_ids) != len(shot_ids):
        raise ValueError("player_ids ve shot_ids uzunlukları eşit olmalıdır.")
    return [f"{p}::{shot}" if shot else "" for p, shot in zip(player_ids, shot_ids)]


def validate_no_session_leakage(
    train_sessions: Sequence[str],
    test_sessions: Sequence[str],
    train_shot_ids: Sequence[str] | None = None,
    test_shot_ids: Sequence[str] | None = None,
) -> None:
    """Eğitim/test oturumlarının ve kapsamlandırılmış (oyuncu::shot_id) şutların ayrık olduğunu doğrular."""
    overlap = set(train_sessions) & set(test_sessions)
    if overlap:
        raise DataLeakageError(
            f"Oturum sızıntısı tespit edildi! Hem eğitim hem testte bulunan oturumlar: {sorted(overlap)}"
        )

    if train_shot_ids is not None and test_shot_ids is not None:
        tr_shots = {s for s in train_shot_ids if s}
        te_shots = {s for s in test_shot_ids if s}
        shot_overlap = tr_shots & te_shots
        if shot_overlap:
            raise DataLeakageError(
                f"Aynı şut sızıntısı tespit edildi! Hem eğitim hem testte bulunan shot_id'ler: {sorted(shot_overlap)}"
            )


def make_session_splits(
    player_ids: Sequence[str],
    session_ids: Sequence[str],
    shot_ids: Sequence[str] | None = None,
    test_ratio: float = 0.4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Oyuncuların oturumlarını bölerek sızıntısız eğitim/test indeksleri üretir.

    Protokol (Bölüm 6):
        1. Bölme klip bazında değil, oyuncu içi oturum bazında yapılır.
        2. Her oyuncu için en az 1 oturum eğitime, en az 1 oturum teste ayrılır.
        3. Eğitim ve test oturum kümeleri (ve varsa shot_id'ler) kesişmez.
    """
    if len(player_ids) != len(session_ids):
        raise ValueError("player_ids ve session_ids uzunlukları eşit olmalıdır.")
    if shot_ids is not None and len(shot_ids) != len(player_ids):
        raise ValueError("shot_ids uzunluğu player_ids ile eşit olmalıdır.")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError("test_ratio 0 ile 1 arasında olmalıdır.")

    rng = np.random.default_rng(seed)
    eff_sessions = effective_session_keys(player_ids, session_ids)

    player_sessions: dict[str, set[str]] = defaultdict(set)
    for pid, eff_sid in zip(player_ids, eff_sessions):
        player_sessions[pid].add(eff_sid)

    train_sess_set: set[str] = set()
    test_sess_set: set[str] = set()

    for pid, sess_set in sorted(player_sessions.items()):
        sessions = sorted(sess_set)
        if len(sessions) < 2:
            raise ValueError(
                f"Oyuncu '{pid}' için yalnızca {len(sessions)} oturum var; "
                "sızıntısız oturum bölmesi için en az 2 ayrı oturum gerekir."
            )
        perm = rng.permutation(len(sessions))
        n_test = max(1, min(len(sessions) - 1, round(len(sessions) * test_ratio)))
        for idx in perm[:n_test]:
            test_sess_set.add(sessions[idx])
        for idx in perm[n_test:]:
            train_sess_set.add(sessions[idx])

    train_idx = np.array([i for i, s in enumerate(eff_sessions) if s in train_sess_set], dtype=np.int64)
    test_idx = np.array([i for i, s in enumerate(eff_sessions) if s in test_sess_set], dtype=np.int64)

    scoped_shots = effective_shot_keys(player_ids, shot_ids) if shot_ids is not None else None
    tr_shots = [scoped_shots[i] for i in train_idx] if scoped_shots is not None else None
    te_shots = [scoped_shots[i] for i in test_idx] if scoped_shots is not None else None
    validate_no_session_leakage(
        [eff_sessions[i] for i in train_idx],
        [eff_sessions[i] for i in test_idx],
        train_shot_ids=tr_shots,
        test_shot_ids=te_shots,
    )
    return train_idx, test_idx
