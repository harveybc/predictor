#!/usr/bin/env python3
"""One CPU ridge probe of the causal intrabar family. No training and no 2024 score."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```intrabar-probe\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_intrabar_probe.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "ridge":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("ridge_lambda") != 1.0 or plan.get("keep_margin") != 1e-5:
        raise SystemExit("PLAN_LAMBDA")
    if plan.get("sealed_columns") != 118 or plan.get("parent_columns") != 164:
        raise SystemExit("PLAN_COLUMNS")
    if plan.get("window_lags") != 13 or len(plan.get("intrabar_columns", [])) != 12:
        raise SystemExit("PLAN_COLUMNS")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-intrabar-probe":
        raise SystemExit("PLAN_OUT")
    if plan.get("recipe_identity") != "recipe_c1c386eb49593197":
        raise SystemExit("PLAN_RECIPE")
    return plan


def refuse_finished(plan: dict) -> Path:
    out = Path(plan["out_dir"])
    for finished in plan["finished_dirs"]:
        if out == Path(finished) or str(out).startswith(finished + "/"):
            raise SystemExit(f"REFUSING_FINISHED {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def labels_for(ts: np.ndarray, series: np.ndarray, by_avail: dict, bounds: dict, horizon: int):
    increment = np.full(len(ts), np.nan, np.float64)
    admitted = np.zeros(len(ts), dtype=bool)
    step = horizon * exp.HOUR
    for i, origin in enumerate(ts):
        segment = bounds.get(int(origin))
        if segment is None:
            continue
        op, ff = segment
        label_ts = int(origin) + step
        if not (op <= label_ts < ff) or bounds.get(label_ts) != segment:
            continue
        origin_i = by_avail.get(int(origin))
        label_i = by_avail.get(label_ts)
        if origin_i is None or label_i is None:
            continue
        left = series[origin_i]
        right = series[label_i]
        if not np.isfinite(left) or not np.isfinite(right):
            continue
        increment[i] = right - left
        admitted[i] = True
    return increment, admitted


def contains(outer: np.ndarray, inner: np.ndarray) -> bool:
    return len(np.intersect1d(outer, inner)) == len(inner)


def design(flat: np.ndarray, stats: tuple[np.ndarray, np.ndarray] | None):
    raw = flat.astype(np.float64)
    if stats is None:
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        stats = (mean, std)
    mean, std = stats
    scaled = (raw - mean) / std
    if not np.isfinite(scaled).all():
        raise SystemExit("RIDGE_NONFINITE")
    ones = np.ones((len(scaled), 1), np.float64)
    return np.concatenate([scaled, ones], axis=1), stats


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    penalty = np.eye(x.shape[1], dtype=np.float64) * lam
    penalty[-1, -1] = 0.0
    try:
        beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    except np.linalg.LinAlgError:
        raise SystemExit("RIDGE_SINGULAR")
    return beta


def mae(x: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    err = np.abs(x @ beta - y)
    if not np.isfinite(err).all():
        raise SystemExit("RIDGE_NONFINITE")
    return float(err.mean())


def main() -> None:
    global exp
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    # export_dataset changes the working directory on import.
    plan = load_plan(Path(sys.argv[2]).resolve())
    sys.path.insert(0, "/var/tmp/retsu-phase1")
    import export_dataset as exp
    out = refuse_finished(plan)
    done = out / "probe.json"
    if done.exists():
        print("ALREADY_SCORED", flush=True)
        print("INTRABAR_PROBE_DONE", flush=True)
        return

    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
    base = np.load(plan["base_dataset"])
    loaded = np.load(phase / "windows.npz")
    if not np.array_equal(data["ts"], base["ts"]) or not np.array_equal(loaded["ts"], data["ts"]):
        raise SystemExit("WINDOWS_TS")
    full = loaded["windows"]
    if full.shape[1] != 13 or full.shape[2] != 164:
        raise SystemExit(f"WINDOWS_SHAPE {full.shape}")
    names = json.loads((phase / "MANIFEST.json").read_text())["columns"]
    recipe = json.loads(Path(plan["recipe_path"]).read_text())
    columns = recipe["list"]["columns"]
    if recipe.get("identity") != plan["recipe_identity"] or len(columns) != 118 or len(names) != 164:
        raise SystemExit("RECIPE_COLUMNS")
    index = {name: i for i, name in enumerate(names)}
    take = [index[name] for name in columns]
    windows = np.ascontiguousarray(full[:, :, take])
    nonzero = np.any(full != 0, axis=(1, 2))
    if not np.all(nonzero[data["ok_short"]]):
        raise SystemExit("ZERO_WINDOW_ON_SHORT")

    series = np.load(plan["stl_series"])
    avail = series["avail_ns"].astype(np.int64)
    seasonal = series["seasonal"].astype(np.float64)
    by_avail = {int(stamp): i for i, stamp in enumerate(avail)}
    ts = data["ts"].astype(np.int64)
    bundle_dir = exp.ROOT / "model/61/bundle"
    joined, real = exp.assemble(exp.PARENT, bundle_dir, exp.ROOT / "history397-61-r2")
    risk = json.loads((exp.PARENT / "RISK.json").read_text())
    bounds = {
        **exp.segment_bounds(joined, risk, "2016-01-01", "2024-01-01"),
        **exp.segment_bounds(real, risk, "2024-01-01", "2025-01-01"),
    }
    print("PROBE_BOUNDS", flush=True)
    increment, admitted = labels_for(ts, seasonal, by_avail, bounds, 1)
    common = np.flatnonzero(data["ok_short"])
    gap = float(np.nanmax(np.abs(increment[common] - data["y_short"][common, 0].astype(np.float64))))
    if not np.isfinite(gap) or gap > 1e-6:
        raise SystemExit(f"LABEL_GAP {gap}")
    mask = admitted & nonzero & np.isfinite(increment)
    score_from = pd.Timestamp(plan["mask_score_from"]).value
    score_until = pd.Timestamp(plan["mask_score_until"]).value
    monitor_from = pd.Timestamp(plan["monitor_from"]).value
    if not (score_from < score_until <= monitor_from):
        raise SystemExit("PLAN_DATES")
    fit_idx = np.flatnonzero(mask & (ts < score_from))
    score_idx = np.flatnonzero(mask & (ts >= score_from) & (ts < score_until))
    joint_fit = np.flatnonzero(data["ok_short"] & (ts < score_from))
    joint_score = np.flatnonzero(data["ok_short"] & (ts >= score_from) & (ts < score_until))
    if not contains(fit_idx, joint_fit) or not contains(score_idx, joint_score):
        raise SystemExit("ROW_DRIFT")
    if len(fit_idx) < len(joint_fit) or len(score_idx) < len(joint_score):
        raise SystemExit("ROW_DRIFT")
    if int(ts[score_idx].max()) >= monitor_from or int(ts[fit_idx].max()) >= score_from:
        raise SystemExit("SPLIT_OVERLAP")
    if not np.isfinite(windows[fit_idx]).all() or not np.isfinite(windows[score_idx]).all():
        raise SystemExit("WINDOWS_NONFINITE")
    print(
        f"ROWS fit {len(fit_idx)} score {len(score_idx)} joint_fit {len(joint_fit)} joint_score {len(joint_score)}",
        flush=True,
    )

    frame = pd.read_parquet(plan["parquet"])
    wanted = list(plan["intrabar_columns"])
    if list(frame.columns) != ["timestamp", *wanted]:
        raise SystemExit("PARQUET_COLUMNS")
    feature_ts = pd.to_datetime(frame["timestamp"], utc=True).astype("int64").to_numpy()
    joined_ts = feature_ts + exp.HOUR
    if len(np.unique(joined_ts)) != len(joined_ts):
        raise SystemExit("DUPLICATE_STAMP")
    lookup = {int(stamp): i for i, stamp in enumerate(joined_ts)}
    values = frame[wanted].to_numpy(np.float64)
    raw = hashlib.sha256(Path(plan["parquet"]).read_bytes()).hexdigest()

    def take_extra(idx: np.ndarray) -> np.ndarray:
        rows = np.empty((len(idx), len(wanted)), np.float64)
        missing = 0
        for pos, origin in enumerate(ts[idx]):
            hit = lookup.get(int(origin))
            if hit is None:
                missing += 1
                continue
            rows[pos] = values[hit]
        if missing or not np.isfinite(rows).all():
            raise SystemExit(f"COVERAGE_GAP missing {missing}")
        return rows

    try:
        extra_fit = take_extra(fit_idx)
        extra_score = take_extra(score_idx)
    except SystemExit as exc:
        payload = {"schema": "retsu_intrabar_probe.result.v1", "passed": False, "reason": str(exc)}
        tmp = out / "probe.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(out / "probe.json")
        (out / "INTRABAR_PROBE_DONE").write_text("coverage stopped the probe before a score\n")
        print(str(exc), flush=True)
        print("INTRABAR_PROBE_DONE", flush=True)
        return

    y_fit = increment[fit_idx]
    y_score = increment[score_idx]
    base_fit = windows[fit_idx].reshape(len(fit_idx), -1)
    base_score = windows[score_idx].reshape(len(score_idx), -1)
    x_base_fit, stats = design(base_fit, None)
    x_base_score, _ = design(base_score, stats)
    x_new_fit, stats_new = design(np.concatenate([base_fit, extra_fit], axis=1), None)
    x_new_score, _ = design(np.concatenate([base_score, extra_score], axis=1), stats_new)
    lam = float(plan["ridge_lambda"])
    beta_base = fit_ridge(x_base_fit, y_fit, lam)
    beta_new = fit_ridge(x_new_fit, y_fit, lam)
    base_mae = mae(x_base_score, y_score, beta_base)
    new_mae = mae(x_new_score, y_score, beta_new)
    naive_mae = float(np.mean(np.abs(y_score)))
    margin = float(plan["keep_margin"])
    beat_base = (base_mae - new_mae) > margin
    beat_naive = (naive_mae - new_mae) > margin
    passed = bool(beat_base and beat_naive)
    payload = {
        "schema": "retsu_intrabar_probe.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "rows_fit": int(len(fit_idx)),
        "rows_score": int(len(score_idx)),
        "joint_fit": int(len(joint_fit)),
        "joint_score": int(len(joint_score)),
        "mae_baseline": base_mae,
        "mae_candidate": new_mae,
        "mae_naive": naive_mae,
        "edge_vs_baseline": base_mae - new_mae,
        "edge_vs_naive": naive_mae - new_mae,
        "keep_margin": margin,
        "passed": passed,
        "parquet_sha256": raw,
        "ridge_lambda": lam,
    }
    tmp = out / "probe.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(out / "probe.json")
    (out / "INTRABAR_PROBE_DONE").write_text("one inner-cut ridge probe\n")
    print(
        f"SCORE rows {len(score_idx)} baseline {base_mae:.8f} candidate {new_mae:.8f} "
        f"naive {naive_mae:.8f} edge_base {base_mae - new_mae:.8f} edge_naive {naive_mae - new_mae:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("INTRABAR_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
