"""SPL serbest atış JSON dosyalarını yerel Shotlab 3B girdisine dönüştürür."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from shot_id.config import ProjectConfig, load_config
from shot_id.eval.dtw_baseline import dtw_distance, prepare_angle_series
from shot_id.features.angles import EDGES, JOINTS, angle_features, prepare_clip

SCHEMA = "shotlab-spl-freethrow-v1"
SPL_URL = "https://github.com/Sport-Performance-Lab/SPL-Open-Data"
SPL_LICENSE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
SESSION_FPS = {"2024-08-28": 30, "2025-12-18": 60}
FEET_TO_METERS = 0.3048
SPL_JOINTS = (
    "NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE",
    "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)


def convert_trial(source: bytes, revision: str | None = None) -> dict[str, np.ndarray]:
    """Belgelendirilmiş SPL oturumunda eklem adı, kare ve zaman şemasını doğrula."""
    raw = json.loads(source)
    if not isinstance(raw, dict):
        raise ValueError("SPL denemesi bir JSON nesnesi olmalı.")
    session = raw.get("trial_date")
    fps = raw.get("sampling_rate")
    if not isinstance(session, str) or session not in SESSION_FPS:
        raise ValueError(f"Desteklenmeyen SPL oturumu: {session!r}.")
    if type(fps) not in (int, float) or fps != SESSION_FPS[session]:
        raise ValueError(f"{session} için sampling_rate {SESSION_FPS[session]} FPS olmalı.")

    player = raw.get("participant_id")
    trial = raw.get("trial_id")
    if not isinstance(player, str) or not re.fullmatch(r"P[0-9]{4}", player):
        raise ValueError("participant_id anonim SPL P-kodu olmalı.")
    if not isinstance(trial, str) or not re.fullmatch(r"T[0-9]{4}", trial):
        raise ValueError("trial_id SPL T-kodu olmalı.")
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--source-revision 40 karakterlik Git commit özeti olmalı.")

    frames = raw.get("tracking")
    if not isinstance(frames, list) or not frames:
        raise ValueError("tracking boş olmayan bir kare listesi olmalı.")

    world = np.full((len(frames), 33, 4), np.nan, dtype=np.float32)
    observed = np.zeros(world.shape[:2], dtype=bool)
    times = np.empty(len(frames), dtype=np.float64)
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or type(frame.get("frame")) is not int or frame["frame"] != index:
            raise ValueError(f"tracking[{index}].frame kesintisiz, sıfır tabanlı olmalı.")
        timestamp = frame.get("time")
        expected = index * 1000 / fps
        if type(timestamp) not in (int, float) or not abs(timestamp - expected) <= 1.0:
            raise ValueError(f"tracking[{index}].time, {fps:g} FPS ile uyumlu milisaniye olmalı.")
        data = frame.get("data")
        if not isinstance(data, dict) or "player" not in data:
            raise ValueError(f"tracking[{index}].data.player alanı bulunamadı.")
        joints = data["player"]
        if joints is not None and not isinstance(joints, dict):
            raise ValueError(f"tracking[{index}].data.player eklem nesnesi veya null olmalı.")
        times[index] = timestamp
        if joints is None:
            continue
        for joint, name in zip(JOINTS, SPL_JOINTS, strict=True):
            point = joints.get(name)
            if point is None:
                continue
            if (not isinstance(point, list) or len(point) != 3
                    or any(type(value) not in (int, float, type(None)) for value in point)):
                raise ValueError(f"tracking[{index}].data.player.{name} üç XYZ koordinatı olmalı.")
            xyz = np.asarray(point, dtype=np.float64)
            if np.isfinite(xyz).all():
                x, y, z = xyz * FEET_TO_METERS
                if max(abs(x), abs(y), abs(z)) > np.finfo(np.float32).max:
                    raise ValueError(f"tracking[{index}].data.player.{name} float32 aralığı dışında.")
                world[index, joint, :3] = (x, -z, y)
                observed[index, joint] = True

    absent = [name for joint, name in zip(JOINTS, SPL_JOINTS, strict=True) if not observed[:, joint].any()]
    if absent:
        raise ValueError(f"Klip boyunca ölçülmemiş çekirdek eklem: {', '.join(absent)}.")
    # 0/1, mevcut özellik okuyucusuyla uyumlu geçerlilik bayrağıdır.
    world[..., 3] = observed
    source_path = f"basketball/freethrow/data/{session}/{player}/BB_FT_{player}_{trial}.json"
    return {
        "world": world,
        "observed": observed,
        "fps": np.asarray(fps),
        "t_ms": times - times[0],
        "schema": np.asarray(SCHEMA),
        "source_url": np.asarray(f"{SPL_URL}/blob/{revision}/{source_path}" if revision else SPL_URL),
        "source_path": np.asarray(source_path),
        "source_sha256": np.asarray(hashlib.sha256(source).hexdigest()),
        "source_license": np.asarray(SPL_LICENSE),
        "clip_id": np.asarray(f"spl_{session}_{player}_{trial}"),
        "session_id": np.asarray(f"spl_{session}_{player}"),
        "player_id": np.asarray(player),
        "shooting_hand": np.asarray("unknown"),
        "camera_view": np.asarray("unknown"),
        "coordinate_units": np.asarray("m"),
        "coordinate_transform": np.asarray("SPL ft (x,y,z) -> m (x,-z,y)"),
        "visibility_kind": np.asarray("finite_source_xyz_binary"),
    }


def load_trial(path: Path) -> dict[str, np.ndarray]:
    """Dönüştürücünün ürettiği bir NPZ girdisini oku."""
    with np.load(path, allow_pickle=False) as archive:
        if "schema" not in archive or archive["schema"].item() != SCHEMA:
            raise ValueError(f"SPL dönüştürücü çıktısı bekleniyor: {path.name}.")
        trial = dict(archive)
    world, observed, times = trial["world"], trial["observed"], trial["t_ms"]
    fps = trial["fps"].item()
    if (world.ndim != 3 or world.shape[1:] != (33, 4) or not len(world)
            or observed.shape != world.shape[:2] or observed.dtype != np.bool_
            or times.shape != (len(world),) or fps not in SESSION_FPS.values()):
        raise ValueError(f"{path.name}: NPZ boyutu, maske veya FPS geçersiz.")
    if (not np.array_equal(observed, np.isfinite(world[..., :3]).all(axis=2))
            or not np.array_equal(world[..., 3], observed)
            or not (np.abs(times - np.arange(len(world)) * 1000 / fps) <= 2).all()
            or times[0] != 0):
        raise ValueError(f"{path.name}: NPZ noktaları, maskesi veya zamanları uyuşmuyor.")
    return trial


def compare_trials(ref: dict, candidate: dict, cfg: ProjectConfig) -> dict:
    """Her anatomik taraf için mevcut tüm-klip DTW mesafesini raporla."""
    if ref["fps"].item() != candidate["fps"].item():
        raise ValueError("Karşılaştırmada FPS aynı olmalı, filtre penceresi kare cinsinden uygulanıyor.")
    inputs = []
    for trial in (ref, candidate):
        world = trial["world"]
        try:
            skeleton = prepare_clip(
                world, length=cfg.features.sequence_length,
                min_valid_frames=cfg.features.min_valid_frames, min_vis=cfg.pose.min_visibility,
                normalize_bones=cfg.features.normalize_bones, max_gap_frames=cfg.features.max_interp_gap_frames,
            )
        except ValueError as exc:
            raise ValueError(f"{trial['clip_id'].item()}: {exc}") from exc
        inputs.append({
            **{key: trial[key].item() for key in (
                "clip_id", "session_id", "source_url", "source_path", "source_sha256", "fps",
                "camera_view", "shooting_hand", "coordinate_transform", "visibility_kind",
            )},
            "frames": len(world),
            "duration_ms": float(trial["t_ms"][-1]),
            "observed_per_core_joint": dict(zip(SPL_JOINTS, trial["observed"][:, JOINTS].sum(axis=0).tolist())),
            "prepared_skeleton_shape": list(skeleton.shape),
        })
    distances = {}
    for side in ("R", "L"):
        series = []
        for trial in (ref, candidate):
            try:
                series.append(prepare_angle_series(trial["world"], cfg, side=side))
            except ValueError as exc:
                raise ValueError(f"{trial['clip_id'].item()}, taraf {side}: {exc}") from exc
        distances[side] = dtw_distance(*series)
    return {
        "source": "SPL Open Data, Sport Performance Lab (MLSE)",
        "source_license": SPL_LICENSE,
        "scope": "same_fps_whole_clip_anatomical_side_distance",
        "metric": "angle_dtw_distance",
        "score_kind": "distance",
        "channels": ["elbow", "shoulder", "knee"],
        "settings": {
            "sequence_length": cfg.features.sequence_length,
            "savgol_window": cfg.features.savgol_window,
            "savgol_polyorder": cfg.features.savgol_polyorder,
            "min_valid_frames": cfg.features.min_valid_frames,
            "max_interp_gap_frames": cfg.features.max_interp_gap_frames,
            "min_point_validity": cfg.pose.min_visibility,
            "normalize_bones_for_skeleton": cfg.features.normalize_bones,
        },
        "reference": inputs[0],
        "candidate": inputs[1],
        "distance_by_side": distances,
    }


def plot_comparison(ref: dict, candidate: dict, report: dict, path: Path, cfg: ProjectConfig) -> None:
    """Video izdüşümü gerektirmeyen 3B iskelet ve açı grafiği kaydet."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 8), layout="constrained")
    colors = ("#155E75", "#A33D16")
    trials = (ref, candidate)
    for i, (trial, color) in enumerate(zip(trials, colors, strict=True)):
        ax = figure.add_subplot(2, 2, i + 1, projection="3d")
        world = trial["world"]
        complete = np.flatnonzero(trial["observed"][:, JOINTS].all(axis=1))
        if not len(complete):
            ax.text2D(0.12, 0.52, "13 eklemin birlikte ölçüldüğü kare yok", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        wrist = JOINTS[SPL_JOINTS.index("RIGHT_WRIST")]
        frame = int(complete[np.argmin(world[complete, wrist, 1])])
        points = world[frame, JOINTS, :3]
        hips = [SPL_JOINTS.index(name) for name in ("LEFT_HIP", "RIGHT_HIP")]
        points -= points[hips].mean(axis=0)
        x, down, y = points.T
        ax.scatter(x, y, -down, color=color, s=18)
        for a, b in EDGES:
            ax.plot(x[[a, b]], y[[a, b]], -down[[a, b]], color=color, lw=2)
        ax.set_aspect("equal")
        ax.set_axis_off()
        role = ("Referans", "Aday")[i]
        ax.set_title(f"{role} · {trial['player_id'].item()} · {trial['t_ms'][frame] / 1000:.2f} s")

    labels = ("Dirsek", "Omuz", "Diz")
    for i, (side, title) in enumerate((("R", "Sağ"), ("L", "Sol"))):
        ax = figure.add_subplot(2, 2, i + 3)
        for index, (trial, color) in enumerate(zip(trials, colors, strict=True)):
            angles = angle_features(trial["world"], side=side, min_vis=cfg.pose.min_visibility)
            times = trial["t_ms"] / 1000
            role = ("Ref.", "Aday")[index]
            for channel, (name, style) in enumerate(zip(labels, ("-", "--", ":"), strict=True)):
                ax.plot(times, angles[:, channel], style, color=color, label=f"{role} {name}")
        distance = report["distance_by_side"][side]
        ax.set(title=f"{title} taraf · DTW {distance:.2f}", xlabel="Kaynak klip zamanı (s)", ylabel="Açı (°)")
        ax.grid(alpha=0.25)
        ax.legend(ncols=2, fontsize=8)
    figure.suptitle("Shotlab | Gerçek SPL serbest atışları", fontsize=18)
    figure.supxlabel(
        "Üstte kalça merkezli 3B iskelet ve sağ bileğin en yüksek olduğu kare. Altta ham 3B açılar.\n"
        "SPL Open Data (MLSE) · CC BY-NC-SA 4.0 · Shotlab koordinat dönüşümü",
        fontsize=9,
    )
    with _new_output(path) as output:
        figure.savefig(output, format="png", dpi=145, metadata={"Source": SPL_URL, "License": SPL_LICENSE})


@contextmanager
def _new_output(path: Path):
    """Mevcut dosyayı koru ve başarısız yazımdan kalan çıktıyı kaldır."""
    output = path.open("xb")
    try:
        with output:
            yield output
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="SPL JSON dosyasından yerel NPZ üret")
    convert.add_argument("input", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--source-revision", help="İndirilen SPL verisinin Git commit özeti")
    compare = commands.add_parser("compare", help="İki NPZ girdisini mevcut açı DTW hattında karşılaştır")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--config", type=Path)
    compare.add_argument("--plot", type=Path, help="Yerel PNG grafiği, matplotlib gerektirir")
    args = parser.parse_args()
    try:
        if args.command == "convert":
            if args.output.suffix.lower() != ".npz":
                raise ValueError("Çıktı uzantısı .npz olmalı.")
            trial = convert_trial(args.input.read_bytes(), args.source_revision)
            with _new_output(args.output) as output:
                np.savez_compressed(output, **trial)
            return
        cfg = load_config(args.config)
        ref, candidate = load_trial(args.reference), load_trial(args.candidate)
        report = compare_trials(ref, candidate, cfg)
        if args.plot:
            if args.plot.suffix.lower() != ".png":
                raise ValueError("--plot .png uzantılı bir dosyaya yazmalı.")
            plot_comparison(ref, candidate, report, args.plot, cfg)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, ImportError, BadZipFile, EOFError) as exc:
        parser.exit(2, f"SPL aktarımı: {exc}\n")


if __name__ == "__main__":
    main()
