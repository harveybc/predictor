#!/usr/bin/env python3
"""Parameter-free lag-1 seasonal increment. No training and no champion forward."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```lag-increment\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_lag_increment.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "lag_increment":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("keep_margin") != 1e-5 or plan.get("hour_ns") != 3600000000000:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("champion") != "lr3e-06_full_encoder_linear":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_mae_locked") != 0.0008940028938785372:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("naive_mae_locked") != 0.0009230030051098853:
        raise SystemExit("PLAN_NAIVE")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-lag-increment":
        raise SystemExit("PLAN_OUT")
    if plan.get("expected_fit") != 20960 or plan.get("expected_score") != 1707:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_refit") != 22667:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_lag") != 1681 or plan.get("expected_fallback") != 26:
        raise SystemExit("PLAN_COUNTS")
    if "/var/tmp/retsu-phase1-hour-median" not in plan.get("finished_dirs", []):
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
    (out / "LAG_INCREMENT_DONE").write_text(note + "\n")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    plan = load_plan(Path(sys.argv[2]).resolve())
    out = refuse_finished(plan)
    if (out / "probe.json").exists():
        print("ALREADY_SCORED", flush=True)
        print("LAG_INCREMENT_DONE", flush=True)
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
    hour = int(plan["hour_ns"])
    pos = {int(stamp): index for index, stamp in enumerate(ts.tolist())}
    pred = np.zeros(len(score_idx), np.float64)
    lag = 0
    for row, index in enumerate(score_idx.tolist()):
        prev = pos.get(int(ts[index]) - hour)
        if prev is None:
            continue
        if prev >= index:
            raise SystemExit("LAG_ORDER")
        if not ok[prev]:
            continue
        lagged = y_all[prev, 0]
        if not np.isfinite(lagged):
            continue
        pred[row] = lagged
        lag += 1
    fallback = int(len(score_idx) - lag)
    print(f"ROWS score {len(score_idx)} lag {lag} fallback {fallback}", flush=True)
    if lag != plan["expected_lag"] or fallback != plan["expected_fallback"]:
        raise SystemExit(f"ANATOMY {lag} {fallback}")
    naive_mae = float(np.mean(np.abs(y_score)))
    if naive_mae != float(plan["naive_mae_locked"]):
        raise SystemExit(f"NAIVE_DRIFT {naive_mae:.16e}")
    rule_mae = float(np.mean(np.abs(pred - y_score)))
    champion_mae = float(plan["champion_mae_locked"])
    margin = float(plan["keep_margin"])
    edge_champion = champion_mae - rule_mae
    edge_naive = naive_mae - rule_mae
    passed = bool(edge_champion > margin and edge_naive > margin)
    payload = {
        "schema": "retsu_lag_increment.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "rule": "lag-1 seasonal increment, else zero",
        "champion": plan["champion"],
        "rows_fit": int(len(fit_idx)),
        "rows_score": int(len(score_idx)),
        "rows_lag": int(lag),
        "rows_fallback": int(fallback),
        "mae_rule": rule_mae,
        "mae_champion": champion_mae,
        "mae_naive": naive_mae,
        "edge_vs_champion": edge_champion,
        "edge_vs_naive": edge_naive,
        "keep_margin": margin,
        "passed": passed,
        "reason": "PASS" if passed else "NO_MARGIN",
    }
    write_result(out, payload, "one inner-cut lag-1 seasonal increment, no fitted parameter")
    print(
        f"SCORE rows {len(score_idx)} rule {rule_mae:.8f} champion {champion_mae:.8f} "
        f"naive {naive_mae:.8f} edge_champion {edge_champion:.8f} edge_naive {edge_naive:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("LAG_INCREMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
