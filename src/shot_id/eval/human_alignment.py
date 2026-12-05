"""Başka sporcuların şut sıralamasını bağımsız antrenör puanlarıyla değerlendir."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.stats import kendalltau, spearmanr

from shot_id.config import load_config
from shot_id.data.metadata import load_metadata
from shot_id.eval.dtw_baseline import dtw_distance, prepare_angle_series
from shot_id.pose.extract import flip_landmarks_horizontal

POOL_COLUMNS = ("query_id", "candidate_id")
RATING_COLUMNS = (*POOL_COLUMNS, "rater_id", "rating")
SCORE_COLUMNS = (*POOL_COLUMNS, "method", "score", "score_kind")


def _csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(required).issubset(names):
            raise ValueError(f"{path.name} için beklenen başlık: {','.join(required)}")
        for row in reader:
            fields = tuple((row.get(field) or "").strip() for field in required)
            if None in row or not all(fields):
                raise ValueError(f"{path.name}:{reader.line_num} eksik alan veya fazla sütun.")
            yield reader.line_num, fields


def load_pool(path, records):
    """Shotlab metadata kayıtlarından doğrulanmış bir referans–aday havuzu oku."""
    pools = defaultdict(set)
    shots = defaultdict(set)
    for line, (query, candidate) in _csv_rows(path, POOL_COLUMNS):
        origin = f"{path.name}:{line}"
        if query not in records or candidate not in records:
            raise ValueError(f"{origin} query_id ve candidate_id metadata içinde bulunmalı.")
        if records[query].player_id == records[candidate].player_id:
            raise ValueError(f"{origin} referans ve aday farklı sporculardan olmalı.")
        clip = records[candidate]
        shot = (clip.player_id, clip.shot_id)
        if shot in shots[query]:
            raise ValueError(f"{origin} bu sorguda aynı fiziksel aday şut yineleniyor.")
        shots[query].add(shot)
        pools[query].add(candidate)
    if not pools:
        raise ValueError("Aday havuzu boş.")
    return dict(pools)


def load_ratings(path, pools, rating_max):
    ratings = defaultdict(dict)
    allowed = {str(grade) for grade in range(1, rating_max + 1)}
    for line, (query, candidate, rater, rating) in _csv_rows(path, RATING_COLUMNS):
        origin = f"{path.name}:{line}"
        if candidate not in pools.get(query, ()):
            raise ValueError(f"{origin} çift aday havuzunda yok.")
        key = (query, candidate)
        if rater in ratings[key]:
            raise ValueError(f"{origin} antrenör puanı yineleniyor.")
        if rating not in allowed:
            raise ValueError(f"{origin} puan 1–{rating_max} arasında tam sayı olmalı.")
        ratings[key][rater] = int(rating)
    return dict(ratings)


def load_scores(paths, pools):
    """Yöntem skorlarını büyük değer daha benzer olacak yönde oku."""
    scores = defaultdict(dict)
    directions = {}
    for path in paths:
        has_rows = False
        for line, (query, candidate, method, score, kind) in _csv_rows(path, SCORE_COLUMNS):
            has_rows = True
            origin = f"{path.name}:{line}"
            if candidate not in pools.get(query, ()):
                raise ValueError(f"{origin} çift aday havuzunda yok.")
            key = (query, candidate)
            if key in scores[method]:
                raise ValueError(f"{origin} yöntem skoru yineleniyor.")
            if kind not in {"distance", "similarity"}:
                raise ValueError(f"{origin} score_kind distance veya similarity olmalı.")
            if directions.setdefault(method, kind) != kind:
                raise ValueError(f"{origin} yöntem içinde skor yönü değişiyor.")
            try:
                value = float(score)
            except ValueError as exc:
                raise ValueError(f"{origin} geçersiz sayısal skor.") from exc
            if not math.isfinite(value):
                raise ValueError(f"{origin} skor sonlu olmalı.")
            scores[method][key] = -value if kind == "distance" else value
        if not has_rows:
            raise ValueError(f"{path.name} içinde yöntem skoru yok.")
    if not scores:
        raise ValueError("En az bir yöntem skoru dosyası gerekli.")
    return dict(scores)


def write_dtw_scores(pools, records, keypoints_dir, cfg, output, diagnostics):
    """Pilot adaylarına mevcut tüm-klip DTW hattıyla model skoru üret."""
    root = keypoints_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Keypoint dizini bulunamadı: {keypoints_dir}")

    series = {}
    clip_ids = set(pools).union(*pools.values())
    for clip_id in sorted(clip_ids):
        path = (root / f"{clip_id}.npz").resolve()
        if path.parent != root:
            raise ValueError(f"Geçersiz keypoint yolu: {clip_id}")
        try:
            with np.load(path, allow_pickle=False) as row:
                world = row["world"]
            if records[clip_id].shooting_hand == "L":
                world = flip_landmarks_horizontal(world)
            series[clip_id] = prepare_angle_series(world, cfg)
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
            print(f"Atlanan klip {clip_id}: {exc}", file=diagnostics)

    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(SCORE_COLUMNS)
    for query, candidates in sorted(pools.items()):
        for candidate in sorted(candidates):
            if query in series and candidate in series:
                value = dtw_distance(series[query], series[candidate])
                writer.writerow((query, candidate, "DTW", value, "distance"))


def ndcg_at_5(grades, predicted):
    """Eşit skorların katkısını ortalayarak dereceli nDCG@5 üret."""
    # Linear gain, mapping the lowest rating to zero.
    gains = [grade - 1 for grade in grades]
    discounts = [1 / math.log2(rank + 2) for rank in range(5)]
    ideal = sum(gain * weight for gain, weight in zip(sorted(gains, reverse=True), discounts))
    if ideal == 0 or len(set(gains)) < 2:
        return None

    ordered = sorted(zip(predicted, gains, strict=True), key=lambda row: row[0], reverse=True)
    dcg = 0.0
    offset = 0
    for _, group in itertools.groupby(ordered, key=lambda row: row[0]):
        tied_gains = [gain for _, gain in group]
        end = offset + len(tied_gains)
        dcg += statistics.mean(tied_gains) * sum(discounts[offset:end])
        if end >= len(discounts):
            break
        offset = end
    return dcg / ideal


def correlation(function, x, y, **options):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    value = float(function(x, y, **options).statistic)
    return value if math.isfinite(value) else None


def coach_agreement(keys, ratings):
    by_rater = defaultdict(dict)
    for key in keys:
        for rater, grade in ratings.get(key, {}).items():
            by_rater[rater][key] = grade
    values = []
    pairs = list(itertools.combinations(by_rater.values(), 2))
    for left, right in pairs:
        shared = sorted(left.keys() & right.keys())
        value = correlation(
            kendalltau, [left[key] for key in shared], [right[key] for key in shared], variant="b"
        )
        if value is not None:
            values.append(value)
    return {
        "tau_b_mean": statistics.mean(values) if values else None,
        "rater_pairs_evaluable": len(values),
        "rater_pairs_total": len(pairs),
    }


def evaluate_alignment(pools, ratings, scores, *, rating_max=4):
    """Sorgu başına antrenör uyumu ve ortak kapsamı raporla."""
    queries = []
    for query, candidates in sorted(pools.items()):
        keys = [(query, candidate) for candidate in sorted(candidates)]
        label_count = sum(len(ratings.get(key, {})) >= 2 for key in keys)
        missing = {
            method: sum(key not in scores[method] for key in keys)
            for method in sorted(scores)
        }
        result = {
            "query_id": query,
            "candidates": len(keys),
            "pairs_with_two_ratings": label_count,
            "missing_scores_by_method": missing,
            "coach_agreement": coach_agreement(keys, ratings),
            "metrics": {},
        }
        if len(keys) < 5:
            result["status"] = "fewer_than_five_candidates"
        elif label_count < len(keys):
            result["status"] = "insufficient_coach_ratings"
        elif any(missing.values()):
            result["status"] = "missing_model_scores"
        else:
            grades = [statistics.median(ratings[key].values()) for key in keys]
            result["status"] = "scored" if len(set(grades)) > 1 else "no_grade_variation"
            for method in sorted(scores):
                predicted = [scores[method][key] for key in keys]
                result["metrics"][method] = {
                    "ndcg_at_5": ndcg_at_5(grades, predicted),
                    "spearman_rho": correlation(spearmanr, grades, predicted),
                }
        queries.append(result)

    summary = {}
    for method in sorted(scores):
        summary[method] = {}
        for metric in ("ndcg_at_5", "spearman_rho"):
            visible = [query["metrics"].get(method, {}).get(metric) for query in queries]
            observed = [value for value in visible if value is not None]
            summary[method][metric] = {
                "macro_average": statistics.mean(observed) if observed else None,
                "queries_rated": len(observed),
            }
    return {
        "protocol": "fixed_pool_coach_validation_v1",
        "rating_scale": [1, rating_max],
        "queries_total": len(queries),
        "query_rater_pairs_total": sum(
            query["coach_agreement"]["rater_pairs_total"] for query in queries
        ),
        "query_rater_pairs_evaluable": sum(
            query["coach_agreement"]["rater_pairs_evaluable"] for query in queries
        ),
        "queries_scored_on_common_pool": sum(query["status"] == "scored" for query in queries),
        "candidate_pairs_total": sum(query["candidates"] for query in queries),
        "pairs_with_two_ratings": sum(query["pairs_with_two_ratings"] for query in queries),
        "summary": summary,
        "queries": queries,
    }


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--metadata", required=True, type=Path, help="Shotlab klip metadata CSV")
    common.add_argument("--pool", required=True, type=Path, help="Sabit referans–aday çifti CSV")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    dtw = commands.add_parser("dtw-scores", parents=[common], help="DTW skor CSV'si üret")
    dtw.add_argument("--keypoints-dir", required=True, type=Path, help="Yerel .npz dizini")
    dtw.add_argument("--config", type=Path, help="Shotlab YAML yapılandırması")

    evaluate = commands.add_parser("evaluate", parents=[common], help="JSON uyum raporu üret")
    evaluate.add_argument("--ratings", required=True, type=Path, help="Bağımsız antrenör puanları")
    evaluate.add_argument("--scores", required=True, type=Path, action="append", help="Yöntem skor CSV")
    evaluate.add_argument("--rating-max", type=int, choices=(4, 5), default=4, help="Puan ölçeğinin üst sınırı")

    args = parser.parse_args(argv)
    try:
        records = {rec.clip_id: rec for rec in load_metadata(args.metadata)}
        pools = load_pool(args.pool, records)
        if args.command == "dtw-scores":
            write_dtw_scores(
                pools, records, args.keypoints_dir, load_config(args.config), sys.stdout, sys.stderr
            )
            return
        ratings = load_ratings(args.ratings, pools, args.rating_max)
        scores = load_scores(args.scores, pools)
        result = evaluate_alignment(pools, ratings, scores, rating_max=args.rating_max)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
