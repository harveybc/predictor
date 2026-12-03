#!/usr/bin/env python3
"""One MAE coefficient on the lag-1 residual of the short champion. No training."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```resid-scale\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_resid_scale.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "resid_scale":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("keep_margin") != 1e-5 or plan.get("min_identifying") != 30:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("champion_mae_tol") != 1e-6 or plan.get("hour_ns") != 3600000000000:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("champion") != "lr3e-06_full_encoder_linear":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_best_epoch") != 123 or plan.get("champion_unfrozen") != 48642:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_head") != "linear" or plan.get("champion_scope") != "full_encoder":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_declared_encoder_lr") != 3e-6:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_mae_locked") != 0.0008940028938785372:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("naive_mae_locked") != 0.0009230030051098853:
        raise SystemExit("PLAN_NAIVE")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-resid-scale":
        raise SystemExit("PLAN_OUT")
    if plan.get("recipe_identity") != "recipe_c1c386eb49593197" or plan.get("batch") != 256:
        raise SystemExit("PLAN_RECIPE")
    if plan.get("expected_fit") != 20960 or plan.get("expected_score") != 1707:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_refit") != 22667:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_fit_lag") != 20636 or plan.get("expected_fit_fallback") != 324:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_lag") != 1681 or plan.get("expected_fallback") != 26:
        raise SystemExit("PLAN_COUNTS")
    if "/var/tmp/retsu-phase1-lag-scale" not in plan.get("finished_dirs", []):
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
    (out / "RESID_SCALE_DONE").write_text(note + "\n")


def gpu_free() -> bool:
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return text.strip() == ""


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


def price(pred_z: np.ndarray, mean: float, std: float) -> np.ndarray:
    return pred_z[:, 0].astype(np.float64) * std + mean


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    plan = load_plan(Path(sys.argv[2]).resolve())
    out = refuse_finished(plan)
    if (out / "probe.json").exists():
        print("ALREADY_SCORED", flush=True)
        print("RESID_SCALE_DONE", flush=True)
        return
    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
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
    if not np.isfinite(y_all[fit_idx, 0]).all() or not np.isfinite(y_all[score_idx, 0]).all():
        raise SystemExit("LABEL_GAP")
    naive_mae = float(np.mean(np.abs(y_all[score_idx, 0])))
    if naive_mae != float(plan["naive_mae_locked"]):
        raise SystemExit(f"NAIVE_DRIFT {naive_mae:.16e}")
    hour = int(plan["hour_ns"])
    pos = {int(stamp): index for index, stamp in enumerate(ts.tolist())}

    def prior(index: int) -> int | None:
        prev = pos.get(int(ts[index]) - hour)
        if prev is None or not bool(ok[prev]):
            return None
        if prev >= index:
            raise SystemExit("LAG_ORDER")
        if not np.isfinite(y_all[prev, 0]) or y_all[prev, 0] == 0.0:
            raise SystemExit("ANATOMY_ZERO")
        return prev

    def count_lags(idx: np.ndarray) -> tuple[int, int]:
        lag = 0
        for index in idx.tolist():
            if prior(index) is None:
                continue
            lag += 1
        return lag, int(len(idx) - lag)

    fit_lag, fit_fallback = count_lags(fit_idx)
    score_lag, score_fallback = count_lags(score_idx)
    print(
        f"ROWS fit_lag {fit_lag} fit_fallback {fit_fallback} "
        f"score {len(score_idx)} lag {score_lag} fallback {score_fallback}",
        flush=True,
    )
    if fit_lag != plan["expected_fit_lag"] or fit_fallback != plan["expected_fit_fallback"]:
        raise SystemExit(f"ANATOMY {fit_lag} {fit_fallback}")
    if score_lag != plan["expected_lag"] or score_fallback != plan["expected_fallback"]:
        raise SystemExit(f"ANATOMY {score_lag} {score_fallback}")

    sys.path.insert(0, str(out))
    import train_phase2_step3 as step3
    import train_phase2_step4 as step4

    if not gpu_free() or not torch.cuda.is_available():
        raise SystemExit("GPU_BUSY")
    loaded = np.load(phase / "windows.npz")
    if not np.array_equal(loaded["ts"], ts):
        raise SystemExit("WINDOWS_TS")
    saved = loaded["windows"]
    if saved.shape[1] != 13 or saved.shape[2] != 164:
        raise SystemExit(f"WINDOWS_SHAPE {saved.shape}")
    names = json.loads((phase / "MANIFEST.json").read_text())["columns"]
    recipe = json.loads(Path(plan["recipe_path"]).read_text())
    columns = recipe["list"]["columns"]
    if recipe.get("identity") != plan["recipe_identity"] or len(columns) != 118 or len(names) != 164:
        raise SystemExit("RECIPE_COLUMNS")
    status = json.loads(Path(plan["champion_path"]).with_name("STATUS.json").read_text())
    bundle = torch.load(plan["champion_path"], map_location="cpu", weights_only=False)
    record = bundle["record"]
    if status.get("state") != "job_done" or record.get("state") != "job_done":
        raise SystemExit("CHAMPION_RECORD")
    if int(status["best_epoch"]) != plan["champion_best_epoch"] or int(record["best_epoch"]) != plan["champion_best_epoch"]:
        raise SystemExit("CHAMPION_RECORD")
    if int(status["unfrozen_parameters"]) != plan["champion_unfrozen"]:
        raise SystemExit("CHAMPION_RECORD")
    if status.get("head_kind") != "linear" or status.get("scope") != "full_encoder":
        raise SystemExit("CHAMPION_RECORD")
    if float(status.get("declared_encoder_lr")) != float(plan["champion_declared_encoder_lr"]):
        raise SystemExit("CHAMPION_RECORD")
    mean = np.asarray(record["target_mean"], dtype=np.float64)
    std = np.asarray(record["target_std"], dtype=np.float64)
    if len(mean) != 6 or len(std) != 6 or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise SystemExit("CHAMPION_RECORD")
    if float(std[0]) <= 0.0:
        raise SystemExit("CHAMPION_RECORD")
    effective = json.loads(Path(plan["model_config"]).read_text())
    model = step3.fresh_model(recipe, effective)
    if int(model.actor_net.encoder.features_dim) != 208:
        raise SystemExit("FEATURES_DIM")
    head = step4.make_head("linear", 208, [1, 2, 3, 4, 5, 6], 1.0)
    head.load_state_dict(bundle["head"])
    bank = dict(bundle["encoder"])
    restored = int(sum(tensor.numel() for tensor in bank.values()))
    if restored != plan["champion_unfrozen"]:
        raise SystemExit(f"ENCODER_RESTORE {restored}")
    step4.restore_encoder(model, bank)
    windows = step3.slice_windows(saved, names, columns)
    if windows.shape[1:] != (13, 118):
        raise SystemExit(f"WINDOWS_SHAPE {windows.shape}")
    print("PROBE_FORWARD", flush=True)
    params = model.loss.actor_network_params
    scale = float(record["embedding_scale"])
    batch = int(plan["batch"])
    level = float(mean[0])
    width = float(std[0])
    hat_fit = price(step3.predict(model, params, head, scale, windows, fit_idx, batch), level, width)
    hat_score = price(step3.predict(model, params, head, scale, windows, score_idx, batch), level, width)
    if not np.isfinite(hat_fit).all() or not np.isfinite(hat_score).all():
        raise SystemExit("PRED_NONFINITE")
    y_score = y_all[score_idx, 0]
    champion_mae = float(np.mean(np.abs(hat_score - y_score)))
    champion_gap = abs(champion_mae - float(plan["champion_mae_locked"]))
    if champion_gap > float(plan["champion_mae_tol"]):
        raise SystemExit(f"CHAMPION_DRIFT {champion_mae:.16e}")
    residual_at = {}
    for index, residual in zip(fit_idx.tolist(), (y_all[fit_idx, 0] - hat_fit).tolist()):
        residual_at[index] = float(residual)
    for index, residual in zip(score_idx.tolist(), (y_score - hat_score).tolist()):
        residual_at[index] = float(residual)
    ratios = []
    weights = []
    fit_zero = 0
    for index in fit_idx.tolist():
        prev = prior(index)
        if prev is None:
            continue
        lagged = residual_at.get(prev)
        if lagged is None or not np.isfinite(lagged):
            raise SystemExit("LAG_RESIDUAL")
        if lagged == 0.0:
            fit_zero += 1
            continue
        current = residual_at[index]
        if not np.isfinite(current):
            raise SystemExit("LAG_RESIDUAL")
        ratios.append(current / lagged)
        weights.append(abs(lagged))
    identifying = len(ratios)
    print(f"IDENTIFYING {identifying} fit_zero {fit_zero}", flush=True)
    if identifying < int(plan["min_identifying"]):
        payload = {
            "schema": "retsu_resid_scale.result.v1",
            "passed": False,
            "reason": "COVERAGE",
            "rows_fit_lag": fit_lag,
            "identifying": identifying,
            "min_identifying": int(plan["min_identifying"]),
        }
        write_result(out, payload, "fewer than 30 nonzero fit residuals")
        print("COVERAGE", flush=True)
        print("RESID_SCALE_DONE", flush=True)
        return
    coefficient = weighted_median(np.asarray(ratios, np.float64), np.asarray(weights, np.float64))
    print(f"COEF {coefficient:.8f}", flush=True)
    correction = np.zeros(len(score_idx), np.float64)
    score_zero = 0
    for row, index in enumerate(score_idx.tolist()):
        prev = prior(index)
        if prev is None:
            continue
        lagged = residual_at.get(prev)
        if lagged is None or not np.isfinite(lagged):
            raise SystemExit("LAG_RESIDUAL")
        if lagged == 0.0:
            score_zero += 1
            continue
        correction[row] = coefficient * lagged
    corrected = hat_score + correction
    corrected_mae = float(np.mean(np.abs(corrected - y_score)))
    margin = float(plan["keep_margin"])
    edge_champion = champion_mae - corrected_mae
    edge_naive = naive_mae - corrected_mae
    passed = bool(edge_champion > margin and edge_naive > margin)
    payload = {
        "schema": "retsu_resid_scale.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "rule": "champion plus fitted lag-1 residual, else champion",
        "champion": plan["champion"],
        "coefficient": coefficient,
        "rows_fit": int(len(fit_idx)),
        "rows_fit_lag": int(fit_lag),
        "rows_fit_fallback": int(fit_fallback),
        "rows_fit_zero_residual": int(fit_zero),
        "identifying": int(identifying),
        "rows_score": int(len(score_idx)),
        "rows_lag": int(score_lag),
        "rows_fallback": int(score_fallback),
        "rows_score_zero_residual": int(score_zero),
        "mae_corrected": corrected_mae,
        "mae_champion": champion_mae,
        "mae_champion_locked": float(plan["champion_mae_locked"]),
        "champion_reproduction": champion_gap,
        "mae_naive": naive_mae,
        "edge_vs_champion": edge_champion,
        "edge_vs_naive": edge_naive,
        "keep_margin": margin,
        "passed": passed,
        "reason": "PASS" if passed else "NO_MARGIN",
        "embedding_scale": scale,
        "target_mean_h1": level,
        "target_std_h1": width,
    }
    write_result(out, payload, "one inner-cut MAE coefficient on the champion residual")
    print(
        f"SCORE rows {len(score_idx)} corrected {corrected_mae:.8f} champion {champion_mae:.8f} "
        f"naive {naive_mae:.8f} edge_champion {edge_champion:.8f} edge_naive {edge_naive:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("RESID_SCALE_DONE", flush=True)


if __name__ == "__main__":
    main()
