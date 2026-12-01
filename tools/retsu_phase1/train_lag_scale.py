#!/usr/bin/env python3
"""One MAE coefficient on the lag-1 seasonal increment. No training and no champion forward."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```lag-scale\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_lag_scale.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "lag_scale":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("keep_margin") != 1e-5 or plan.get("hour_ns") != 3600000000000:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("champion") != "lr3e-06_full_encoder_linear":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_mae_locked") != 0.0008940028938785372:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("naive_mae_locked") != 0.0009230030051098853:
        raise SystemExit("PLAN_NAIVE")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-lag-scale":
        raise SystemExit("PLAN_OUT")
    if plan.get("expected_fit") != 20960 or plan.get("expected_score") != 1707:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_refit") != 22667 or plan.get("expected_identifying") != 20636:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_fit_lag") != 20636 or plan.get("expected_fit_fallback") != 324:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_lag") != 1681 or plan.get("expected_fallback") != 26:
        raise SystemExit("PLAN_COUNTS")
    if "/var/tmp/retsu-phase1-lag-increment" not in plan.get("finished_dirs", []):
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
    (out / "LAG_SCALE_DONE").write_text(note + "\n")


def weighted_median(ratios: np.ndarray, weights: np.ndarray) -> float:
    if len(ratios) == 0 or len(ratios) != len(weights):
        raise SystemExit("MEDIAN_EMPTY")
    if not np.isfinite(ratios).all() or not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise SystemExit("MEDIAN_INPUT")
    order = np.argsort(ratios, kind="mergesort")
    ordered = ratios[order]
    weight = weights[order]
    cumulative = np.cumsum(weight)
    total = float(cumulative[-1])
    half = total / 2.0
    k = int(np.searchsorted(cumulative, half, side="left"))
    if k >= len(ordered):
        raise SystemExit("MEDIAN_INDEX")
    if k + 1 < len(ordered) and float(cumulative[k]) == half:
        coefficient = 0.5 * (float(ordered[k]) + float(ordered[k + 1]))
    else:
        coefficient = float(ordered[k])
    if not np.isfinite(coefficient):
        raise SystemExit("MEDIAN_NONFINITE")
    left = float(weight[ordered < coefficient].sum())
    right = float(weight[ordered > coefficient].sum())
    tolerance = max(1e-9, 1e-8 * total)
    if left > half + tolerance or right > half + tolerance:
        raise SystemExit(f"MEDIAN_CHECK {left} {right} {half}")
    return coefficient


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    plan = load_plan(Path(sys.argv[2]).resolve())
    out = refuse_finished(plan)
    if (out / "probe.json").exists():
        print("ALREADY_SCORED", flush=True)
        print("LAG_SCALE_DONE", flush=True)
        return
    data = np.load(Path(plan["phase2_dir"]) / "dataset.npz")
    ts = data["ts"].astype(np.int64)
    if len(ts) < 2 or not np.all(ts[1:] > ts[:-1]):
        raise SystemExit("TS_ORDER")
    y_all = data["y_short"].astype(np.float64)
    if y_all.ndim != 2 or y_all.shape[1] != 6 or len(y_all) != len(ts):
        raise SystemExit("TARGET_SHAPE")
    ok = np.asarray(data["ok_short"], dtype=bool)
    if len(ok) != len(ts):
        raise SystemExit("TARGET_SHAPE")
    score_from = pd.Timestamp(plan["mask_score_from"]).value
    score_until = pd.Timestamp(plan["mask_score_until"]).value
    monitor_from = pd.Timestamp(plan["monitor_from"]).value
    if not (score_from < score_until <= monitor_from):
        raise SystemExit("PLAN_DATES")
    fit_idx = np.flatnonzero(ok & (ts < score_from))
    score_idx = np.flatnonzero(ok & (ts >= score_from) & (ts < score_until))
    if len(fit_idx) != plan["expected_fit"] or len(score_idx) != plan["expected_score"]:
        raise SystemExit(f"ROW_DRIFT {len(fit_idx)} {len(score_idx)}")
    if len(fit_idx) + len(score_idx) != plan["expected_refit"]:
        raise SystemExit("ROW_DRIFT")
    if len(np.intersect1d(fit_idx, score_idx)):
        raise SystemExit("SPLIT_OVERLAP")
    if int(ts[score_idx].max()) >= monitor_from or int(ts[fit_idx].max()) >= score_from:
        raise SystemExit("SPLIT_OVERLAP")
    y_score = y_all[score_idx, 0]
    if not np.isfinite(y_score).all():
        raise SystemExit("LABEL_GAP")
    naive_mae = float(np.mean(np.abs(y_score)))
    if naive_mae != float(plan["naive_mae_locked"]):
        raise SystemExit(f"NAIVE_DRIFT {naive_mae:.16e}")
    hour = int(plan["hour_ns"])
    pos = {int(stamp): index for index, stamp in enumerate(ts.tolist())}

    def lag_value(index: int) -> float | None:
        prev = pos.get(int(ts[index]) - hour)
        if prev is None or not bool(ok[prev]):
            return None
        if prev >= index:
            raise SystemExit("LAG_ORDER")
        lagged = float(y_all[prev, 0])
        if not np.isfinite(lagged) or not np.isfinite(y_all[index, 0]):
            raise SystemExit("LABEL_GAP")
        if lagged == 0.0:
            raise SystemExit("ANATOMY_ZERO")
        return lagged

    fit_x = []
    fit_y = []
    fit_fallback = 0
    for index in fit_idx.tolist():
        lagged = lag_value(index)
        if lagged is None:
            fit_fallback += 1
            continue
        fit_x.append(lagged)
        fit_y.append(float(y_all[index, 0]))
    fit_lag = len(fit_x)
    score_x = np.zeros(len(score_idx), np.float64)
    score_lag = 0
    for row, index in enumerate(score_idx.tolist()):
        lagged = lag_value(index)
        if lagged is None:
            continue
        score_x[row] = lagged
        score_lag += 1
    score_fallback = int(len(score_idx) - score_lag)
    print(
        f"ROWS fit_lag {fit_lag} fit_fallback {fit_fallback} "
        f"score {len(score_idx)} lag {score_lag} fallback {score_fallback}",
        flush=True,
    )
    if fit_lag != plan["expected_fit_lag"] or fit_fallback != plan["expected_fit_fallback"]:
        raise SystemExit(f"ANATOMY {fit_lag} {fit_fallback}")
    if score_lag != plan["expected_lag"] or score_fallback != plan["expected_fallback"]:
        raise SystemExit(f"ANATOMY {score_lag} {score_fallback}")
    if fit_lag != plan["expected_identifying"]:
        raise SystemExit("ANATOMY")
    xs = np.asarray(fit_x, np.float64)
    ys = np.asarray(fit_y, np.float64)
    coefficient = weighted_median(ys / xs, np.abs(xs))
    print(f"COEF {coefficient:.8f}", flush=True)
    pred = coefficient * score_x
    rule_mae = float(np.mean(np.abs(pred - y_score)))
    champion_mae = float(plan["champion_mae_locked"])
    margin = float(plan["keep_margin"])
    edge_champion = champion_mae - rule_mae
    edge_naive = naive_mae - rule_mae
    passed = bool(edge_champion > margin and edge_naive > margin)
    payload = {
        "schema": "retsu_lag_scale.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "rule": "fitted lag-1 scale, else zero",
        "champion": plan["champion"],
        "coefficient": coefficient,
        "rows_fit": int(len(fit_idx)),
        "rows_fit_lag": int(fit_lag),
        "rows_fit_fallback": int(fit_fallback),
        "rows_score": int(len(score_idx)),
        "rows_lag": int(score_lag),
        "rows_fallback": int(score_fallback),
        "mae_rule": rule_mae,
        "mae_champion": champion_mae,
        "mae_naive": naive_mae,
        "edge_vs_champion": edge_champion,
        "edge_vs_naive": edge_naive,
        "keep_margin": margin,
        "passed": passed,
        "reason": "PASS" if passed else "NO_MARGIN",
    }
    write_result(out, payload, "one inner-cut MAE coefficient on the lag-1 seasonal increment")
    print(
        f"SCORE rows {len(score_idx)} rule {rule_mae:.8f} champion {champion_mae:.8f} "
        f"naive {naive_mae:.8f} edge_champion {edge_champion:.8f} edge_naive {edge_naive:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("LAG_SCALE_DONE", flush=True)


if __name__ == "__main__":
    main()
