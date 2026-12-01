#!/usr/bin/env python3
"""Paired CPU ridge of the 48-row window on rows where that window is finite.

px.er_2 is not filled. No training and no 2024 score.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```window48-paired\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_window48_paired.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "ridge":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("ridge_lambda") != 1.0 or plan.get("keep_margin") != 1e-5:
        raise SystemExit("PLAN_LAMBDA")
    if plan.get("match_abs_max") != 0.0001 or plan.get("min_count") != 2000:
        raise SystemExit("PLAN_MATCH")
    if plan.get("fill") != "none" or plan.get("hole_column") != "px.er_2":
        raise SystemExit("PLAN_FILL")
    if plan.get("sealed_columns") != 118 or plan.get("parent_columns") != 164:
        raise SystemExit("PLAN_COLUMNS")
    short = plan.get("short_offsets")
    long = plan.get("long_offsets")
    if short != list(range(-24, 1, 2)) or long != list(range(-48, 1, 2)):
        raise SystemExit("PLAN_OFFSETS")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-window48-paired":
        raise SystemExit("PLAN_OUT")
    if plan.get("recipe_identity") != "recipe_c1c386eb49593197":
        raise SystemExit("PLAN_RECIPE")
    if plan["expected_long"] != {"fit": 22526, "score": 1837}:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_lost_joint_fit") != 51 or plan.get("expected_hole_rows") != 27:
        raise SystemExit("PLAN_COUNTS")
    if "/var/tmp/retsu-phase1-window48-probe" not in plan.get("finished_dirs", []):
        raise SystemExit("PLAN_FINISHED")
    return plan


def refuse_finished(plan: dict) -> Path:
    out = Path(plan["out_dir"])
    for finished in plan["finished_dirs"]:
        if out == Path(finished) or str(out).startswith(finished + "/"):
            raise SystemExit(f"REFUSING_FINISHED {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_result(out: Path, payload: dict, note: str) -> None:
    tmp = out / "probe.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(out / "probe.json")
    (out / "WINDOW48_PAIRED_DONE").write_text(note + "\n")


def expanding_z(raw: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    """z[t] uses finite rows strictly before t. A zero std becomes 1. Count below min_count is NaN."""
    finite = np.isfinite(raw)
    values = np.where(finite, raw, 0.0)
    count = np.cumsum(finite, axis=0)
    total = np.cumsum(values, axis=0)
    total2 = np.cumsum(values * values, axis=0)
    count_b = np.vstack([np.zeros((1, raw.shape[1]), float), count[:-1]])
    total_b = np.vstack([np.zeros((1, raw.shape[1]), float), total[:-1]])
    total2_b = np.vstack([np.zeros((1, raw.shape[1]), float), total2[:-1]])
    mean = np.divide(total_b, count_b, out=np.zeros_like(total_b), where=count_b > 0)
    var = np.maximum(total2_b / np.maximum(count_b, 1.0) - mean * mean, 0.0)
    std = np.sqrt(var)
    std = np.where(std > 0.0, std, 1.0)
    z = (raw - mean) / std
    z[count_b < min_count] = np.nan
    z[~finite] = np.nan
    return z, count_b


def labels_for(ts, series, by_avail, bounds, horizon, hour):
    increment = np.full(len(ts), np.nan, np.float64)
    admitted = np.zeros(len(ts), dtype=bool)
    step = horizon * hour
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


def finite_rows(z, pos, idx, offsets, columns) -> np.ndarray:
    keep = []
    for row in idx:
        slots = int(pos[row]) + offsets
        if np.any(slots < 0) or np.any(slots >= len(z)):
            continue
        if np.isfinite(z[slots][:, columns]).all():
            keep.append(int(row))
    return np.asarray(keep, dtype=np.int64)


def gather(z, pos, idx, offsets, columns):
    slots = pos[idx, None] + offsets[None, :]
    if np.any(slots < 0) or np.any(slots >= len(z)):
        raise SystemExit("SLOT_RANGE")
    taken = z[slots][:, :, columns]
    if not np.isfinite(taken).all():
        raise SystemExit("SLOT_NONFINITE")
    return taken


def design(flat, stats):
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


def fit_ridge(x, y, lam) -> np.ndarray:
    penalty = np.eye(x.shape[1], dtype=np.float64) * lam
    penalty[-1, -1] = 0.0
    try:
        beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    except np.linalg.LinAlgError:
        raise SystemExit("RIDGE_SINGULAR")
    return beta


def mae(x, y, beta) -> float:
    err = np.abs(x @ beta - y)
    if not np.isfinite(err).all():
        raise SystemExit("RIDGE_NONFINITE")
    return float(err.mean())


def warmup_only(row_pos, z, count_b, extra, columns, min_count) -> bool:
    slots = row_pos + extra
    saw_block = False
    for slot in slots:
        if slot < 0 or slot >= len(z):
            saw_block = True
            continue
        block = z[slot, columns]
        if np.isfinite(block).all():
            continue
        saw_block = True
        if np.any((~np.isfinite(block)) & (count_b[slot, columns] >= min_count)):
            return False
    return saw_block


def er2_only(row_pos, z, count_b, raw_finite, extra, columns, er_col, min_count) -> bool:
    """True when every past-warmup hole in the extra slots is a raw NaN of px.er_2."""
    slots = row_pos + extra
    saw = False
    for slot in slots:
        if slot < 0 or slot >= len(z):
            return False
        for col in columns:
            if np.isfinite(z[slot, col]):
                continue
            if count_b[slot, col] < min_count:
                continue
            saw = True
            if col != er_col or raw_finite[slot, col]:
                return False
    return saw


def main() -> None:
    global exp
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    plan = load_plan(Path(sys.argv[2]).resolve())
    out = refuse_finished(plan)
    if (out / "probe.json").exists():
        print("ALREADY_SCORED", flush=True)
        print("WINDOW48_PAIRED_DONE", flush=True)
        return
    sys.path.insert(0, "/var/tmp/retsu-phase1")
    import export_dataset as exp

    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
    base = np.load(plan["base_dataset"])
    loaded = np.load(phase / "windows.npz")
    if not np.array_equal(data["ts"], base["ts"]) or not np.array_equal(loaded["ts"], data["ts"]):
        raise SystemExit("WINDOWS_TS")
    saved = loaded["windows"]
    if saved.shape[1] != 13 or saved.shape[2] != 164:
        raise SystemExit(f"WINDOWS_SHAPE {saved.shape}")
    names = json.loads((phase / "MANIFEST.json").read_text())["columns"]
    recipe = json.loads(Path(plan["recipe_path"]).read_text())
    columns = recipe["list"]["columns"]
    if recipe.get("identity") != plan["recipe_identity"] or len(columns) != 118 or len(names) != 164:
        raise SystemExit("RECIPE_COLUMNS")
    if plan["hole_column"] not in columns:
        raise SystemExit("RECIPE_COLUMNS")
    name_at = {name: i for i, name in enumerate(names)}
    take = [name_at[name] for name in columns]
    er_col = name_at[plan["hole_column"]]
    nonzero = np.any(saved != 0, axis=(1, 2))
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
    increment, admitted = labels_for(ts, seasonal, by_avail, bounds, 1, exp.HOUR)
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
    own_fit = np.flatnonzero(mask & (ts < score_from))
    own_score = np.flatnonzero(mask & (ts >= score_from) & (ts < score_until))
    joint_fit = np.flatnonzero(data["ok_short"] & (ts < score_from))
    joint_score = np.flatnonzero(data["ok_short"] & (ts >= score_from) & (ts < score_until))
    if len(joint_fit) != plan["expected_joint"]["fit"] or len(joint_score) != plan["expected_joint"]["score"]:
        raise SystemExit(f"ROW_DRIFT joint {len(joint_fit)} {len(joint_score)}")
    if len(own_fit) != plan["expected_own"]["fit"] or len(own_score) != plan["expected_own"]["score"]:
        raise SystemExit(f"ROW_DRIFT own {len(own_fit)} {len(own_score)}")
    if not contains(own_fit, joint_fit) or not contains(own_score, joint_score):
        raise SystemExit("ROW_DRIFT")
    if int(ts[own_score].max()) >= monitor_from:
        raise SystemExit("SPLIT_OVERLAP")

    frame = pd.read_parquet(plan["parquet"])
    if list(frame.columns) != ["timestamp", *names]:
        raise SystemExit("PARQUET_COLUMNS")
    raw_ts = pd.to_datetime(frame["timestamp"], utc=True).astype("int64").to_numpy()
    if len(np.unique(raw_ts)) != len(raw_ts):
        raise SystemExit("DUPLICATE_STAMP")
    lookup = {int(stamp): i for i, stamp in enumerate(raw_ts)}
    pos = np.array([lookup.get(int(stamp) - exp.HOUR, -1) for stamp in ts], dtype=np.int64)
    if np.any(pos[own_fit] < 0) or np.any(pos[own_score] < 0):
        raise SystemExit("ALIGN_MISSING")
    raw = frame[names].to_numpy(np.float64)
    raw_finite = np.isfinite(raw)
    digest = hashlib.sha256(Path(plan["parquet"]).read_bytes()).hexdigest()
    print("PROBE_Z", flush=True)
    z, count_b = expanding_z(raw, int(plan["min_count"]))
    short = np.asarray(plan["short_offsets"], dtype=np.int64)
    long = np.asarray(plan["long_offsets"], dtype=np.int64)
    if not np.array_equal(long[-len(short) :], short):
        raise SystemExit("PLAN_OFFSETS")
    extra = long[: -len(short)]
    min_count = int(plan["min_count"])
    fit_idx = finite_rows(z, pos, own_fit, long, take)
    score_idx = finite_rows(z, pos, own_score, long, take)
    lost_score = np.setdiff1d(own_score, score_idx)
    lost_joint = np.setdiff1d(joint_fit, fit_idx)
    holes = [int(row) for row in lost_joint if not warmup_only(int(pos[row]), z, count_b, extra, take, min_count)]
    print(
        f"ROWS own_fit {len(own_fit)} own_score {len(own_score)} "
        f"long_fit {len(fit_idx)} long_score {len(score_idx)} "
        f"lost_score {len(lost_score)} lost_joint {len(lost_joint)} holes {len(holes)}",
        flush=True,
    )
    anatomy_ok = (
        len(lost_score) == 0
        and len(fit_idx) == plan["expected_long"]["fit"]
        and len(score_idx) == plan["expected_long"]["score"]
        and len(lost_joint) == plan["expected_lost_joint_fit"]
        and len(holes) == plan["expected_hole_rows"]
    )
    if not anatomy_ok:
        payload = {
            "schema": "retsu_window48_paired.result.v1",
            "passed": False,
            "reason": "COVERAGE_GAP",
            "lost_score_rows": int(len(lost_score)),
            "lost_joint_fit_rows": int(len(lost_joint)),
            "hole_rows": int(len(holes)),
            "rows_fit_paired": int(len(fit_idx)),
            "rows_score": int(len(score_idx)),
            "parquet_sha256": digest,
            "fill": "none",
        }
        write_result(out, payload, "anatomy differed from the locked coverage stop")
        print("COVERAGE_GAP", flush=True)
        print("WINDOW48_PAIRED_DONE", flush=True)
        return

    def classify(row: int) -> str:
        row_pos = int(pos[row])
        if warmup_only(row_pos, z, count_b, extra, take, min_count):
            return "warmup"
        if er2_only(row_pos, z, count_b, raw_finite, extra, take, er_col, min_count):
            return "er2"
        return "other"

    if any(classify(row) != "er2" for row in holes):
        payload = {
            "schema": "retsu_window48_paired.result.v1",
            "passed": False,
            "reason": "ANATOMY",
            "hole_rows": int(len(holes)),
            "parquet_sha256": digest,
            "fill": "none",
        }
        write_result(out, payload, "a joint hole was not a raw px.er_2 gap")
        print("ANATOMY holes", flush=True)
        print("WINDOW48_PAIRED_DONE", flush=True)
        return
    lost_own = np.setdiff1d(own_fit, fit_idx)
    if any(classify(int(row)) == "other" for row in lost_own):
        payload = {
            "schema": "retsu_window48_paired.result.v1",
            "passed": False,
            "reason": "ANATOMY",
            "dropped_own_rows": int(len(lost_own)),
            "parquet_sha256": digest,
            "fill": "none",
        }
        write_result(out, payload, "a dropped fit row was neither warmup nor px.er_2")
        print("ANATOMY dropped", flush=True)
        print("WINDOW48_PAIRED_DONE", flush=True)
        return
    short_fit = finite_rows(z, pos, own_fit, short, take)
    if len(short_fit) != len(own_fit):
        payload = {
            "schema": "retsu_window48_paired.result.v1",
            "passed": False,
            "reason": "ANATOMY",
            "short_fit_rows": int(len(short_fit)),
            "parquet_sha256": digest,
            "fill": "none",
        }
        write_result(out, payload, "an own-mask fit row has a non-finite 13-slot window")
        print("ANATOMY short", flush=True)
        print("WINDOW48_PAIRED_DONE", flush=True)
        return
    print(f"ANATOMY_OK holes {len(holes)} dropped_own {len(lost_own)}", flush=True)

    recon = gather(z, pos, score_idx, short, take).astype(np.float32)
    saved_score = saved[score_idx][:, :, take]
    match = float(np.max(np.abs(recon - saved_score)))
    print(f"REBUILD max_abs {match:.8e}", flush=True)
    if not np.isfinite(match) or match > float(plan["match_abs_max"]):
        raise SystemExit(f"WINDOW_MISMATCH {match}")

    y_paired = increment[fit_idx]
    y_full = increment[own_fit]
    y_score = increment[score_idx]
    if not np.isfinite(y_paired).all() or not np.isfinite(y_full).all() or not np.isfinite(y_score).all():
        raise SystemExit("LABEL_GAP")
    print("PROBE_RIDGE short_full", flush=True)
    x_full_fit, stats_full = design(gather(z, pos, own_fit, short, take).reshape(len(own_fit), -1), None)
    x_full_score, _ = design(gather(z, pos, score_idx, short, take).reshape(len(score_idx), -1), stats_full)
    lam = float(plan["ridge_lambda"])
    beta_full = fit_ridge(x_full_fit, y_full, lam)
    mae_full = mae(x_full_score, y_score, beta_full)
    del x_full_fit, x_full_score, beta_full
    print("PROBE_RIDGE short_paired", flush=True)
    x_short_fit, stats_short = design(gather(z, pos, fit_idx, short, take).reshape(len(fit_idx), -1), None)
    x_short_score, _ = design(gather(z, pos, score_idx, short, take).reshape(len(score_idx), -1), stats_short)
    beta_short = fit_ridge(x_short_fit, y_paired, lam)
    mae_short = mae(x_short_score, y_score, beta_short)
    del x_short_fit, x_short_score, beta_short
    print("PROBE_RIDGE long_paired", flush=True)
    x_long_fit, stats_long = design(gather(z, pos, fit_idx, long, take).reshape(len(fit_idx), -1), None)
    x_long_score, _ = design(gather(z, pos, score_idx, long, take).reshape(len(score_idx), -1), stats_long)
    beta_long = fit_ridge(x_long_fit, y_paired, lam)
    mae_long = mae(x_long_score, y_score, beta_long)
    del x_long_fit, x_long_score, beta_long
    naive_mae = float(np.mean(np.abs(y_score)))
    margin = float(plan["keep_margin"])
    drop = abs(mae_full - mae_short)
    edge_paired = mae_short - mae_long
    edge_naive = naive_mae - mae_long
    reasons = []
    if not (edge_paired > margin and edge_naive > margin):
        reasons.append("NO_MARGIN")
    if drop > margin:
        reasons.append("DROP_MATERIAL")
    passed = not reasons
    payload = {
        "schema": "retsu_window48_paired.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "rows_fit_paired": int(len(fit_idx)),
        "rows_fit_short_full": int(len(own_fit)),
        "rows_score": int(len(score_idx)),
        "joint_fit": int(len(joint_fit)),
        "joint_score": int(len(joint_score)),
        "lost_score_rows": 0,
        "lost_joint_fit_rows": int(len(lost_joint)),
        "hole_rows": int(len(holes)),
        "dropped_own_rows": int(len(lost_own)),
        "mae_short_full": mae_full,
        "mae_short_paired": mae_short,
        "mae_long": mae_long,
        "mae_naive": naive_mae,
        "drop_abs": drop,
        "edge_vs_paired": edge_paired,
        "edge_vs_naive": edge_naive,
        "rebuild_max_abs": match,
        "keep_margin": margin,
        "passed": passed,
        "reason": "PASS" if passed else "+".join(reasons),
        "parquet_sha256": digest,
        "ridge_lambda": lam,
        "fill": "none",
    }
    write_result(out, payload, "one paired inner-cut ridge of the 48-row window")
    print(
        f"SCORE rows {len(score_idx)} short_full {mae_full:.8f} short_paired {mae_short:.8f} "
        f"long {mae_long:.8f} naive {naive_mae:.8f} drop {drop:.8f} "
        f"edge_paired {edge_paired:.8f} edge_naive {edge_naive:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("WINDOW48_PAIRED_DONE", flush=True)


if __name__ == "__main__":
    main()
