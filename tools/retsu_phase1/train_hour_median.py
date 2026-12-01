#!/usr/bin/env python3
"""One forward of the short champion plus an additive UTC-hour median. No training."""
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
    marker = "```hour-median\n"
    start = text.find(marker)
    end = text.find("\n```", start + len(marker))
    if start < 0 or end < 0:
        raise SystemExit("PLAN_FENCE")
    plan = json.loads(text[start + len(marker) : end])
    if plan.get("schema") != "retsu_hour_median.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("horizon") != 1 or plan.get("budget_trainings_max") != 0:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("budget_probes_max") != 1 or plan.get("model") != "hour_median":
        raise SystemExit("PLAN_BUDGET")
    if plan.get("keep_margin") != 1e-5 or plan.get("min_hour_rows") != 30:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("champion") != "lr3e-06_full_encoder_linear":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_best_epoch") != 123 or plan.get("champion_unfrozen") != 48642:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_head") != "linear" or plan.get("champion_scope") != "full_encoder":
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("champion_declared_encoder_lr") != 3e-6:
        raise SystemExit("PLAN_CHAMPION")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-hour-median":
        raise SystemExit("PLAN_OUT")
    if plan.get("recipe_identity") != "recipe_c1c386eb49593197":
        raise SystemExit("PLAN_RECIPE")
    if plan.get("expected_fit") != 20960 or plan.get("expected_score") != 1707:
        raise SystemExit("PLAN_COUNTS")
    if plan.get("expected_refit") != 22667 or plan.get("batch") != 256:
        raise SystemExit("PLAN_COUNTS")
    if "/var/tmp/retsu-phase1-window48-paired" not in plan.get("finished_dirs", []):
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
    (out / "HOUR_MEDIAN_DONE").write_text(note + "\n")


def gpu_free() -> bool:
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return text.strip() == ""


def hour_table(hours: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    table = np.full(24, np.nan, np.float64)
    counts = np.zeros(24, dtype=np.int64)
    for hour in range(24):
        take = residual[hours == hour]
        counts[hour] = int(len(take))
        if len(take):
            table[hour] = float(np.median(take))
    return table, counts


def price(pred_z: np.ndarray, mean: float, std: float) -> np.ndarray:
    return pred_z[:, 0].astype(np.float64) * std + mean


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--plan":
        raise SystemExit("PLAN_ARG")
    plan = load_plan(Path(sys.argv[2]).resolve())
    out = refuse_finished(plan)
    if (out / "probe.json").exists():
        print("ALREADY_SCORED", flush=True)
        print("HOUR_MEDIAN_DONE", flush=True)
        return
    sys.path.insert(0, "/var/tmp/retsu-phase1")
    import train_phase2_step3 as step3
    import train_phase2_step4 as step4

    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
    loaded = np.load(phase / "windows.npz")
    ts = data["ts"].astype(np.int64)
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
    y_all = data["y_short"].astype(np.float64)
    if y_all.ndim != 2 or y_all.shape[1] != 6:
        raise SystemExit("TARGET_SHAPE")
    score_from = pd.Timestamp(plan["mask_score_from"]).value
    score_until = pd.Timestamp(plan["mask_score_until"]).value
    monitor_from = pd.Timestamp(plan["monitor_from"]).value
    if not (score_from < score_until <= monitor_from):
        raise SystemExit("PLAN_DATES")
    ok = data["ok_short"]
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
    hours = pd.to_datetime(ts, utc=True).hour.to_numpy()
    fit_hours = hours[fit_idx]
    score_hours = hours[score_idx]
    min_rows = int(plan["min_hour_rows"])
    support = {int(hour): int(np.sum(fit_hours == hour)) for hour in np.unique(score_hours)}
    print(
        f"ROWS fit {len(fit_idx)} score {len(score_idx)} hours {len(support)}",
        flush=True,
    )
    if any(count < min_rows for count in support.values()):
        payload = {
            "schema": "retsu_hour_median.result.v1",
            "passed": False,
            "reason": "COVERAGE",
            "hour_support": support,
            "min_hour_rows": min_rows,
        }
        write_result(out, payload, "a score hour has fewer than 30 fit rows")
        print("COVERAGE", flush=True)
        print("HOUR_MEDIAN_DONE", flush=True)
        return
    print("HOUR_SUPPORT_OK", flush=True)
    if not gpu_free() or not torch.cuda.is_available():
        raise SystemExit("GPU_BUSY")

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
    hat_fit = price(step3.predict(model, params, head, scale, windows, fit_idx, batch), float(mean[0]), float(std[0]))
    hat_score = price(step3.predict(model, params, head, scale, windows, score_idx, batch), float(mean[0]), float(std[0]))
    if not np.isfinite(hat_fit).all() or not np.isfinite(hat_score).all():
        raise SystemExit("PRED_NONFINITE")
    table, counts = hour_table(fit_hours, y_all[fit_idx, 0] - hat_fit)
    correction = table[score_hours]
    if not np.isfinite(correction).all():
        raise SystemExit("COVERAGE")
    y_score = y_all[score_idx, 0]
    champion_mae = float(np.mean(np.abs(hat_score - y_score)))
    corrected_mae = float(np.mean(np.abs(hat_score + correction - y_score)))
    naive_mae = float(np.mean(np.abs(y_score)))
    margin = float(plan["keep_margin"])
    edge_champion = champion_mae - corrected_mae
    edge_naive = naive_mae - corrected_mae
    passed = bool(edge_champion > margin and edge_naive > margin)
    payload = {
        "schema": "retsu_hour_median.result.v1",
        "split": "inner train [2023-01-01, 2023-07-01)",
        "horizon": 1,
        "target": "seasonal increment",
        "naive": "zero increment",
        "champion": plan["champion"],
        "rows_fit": int(len(fit_idx)),
        "rows_score": int(len(score_idx)),
        "mae_champion": champion_mae,
        "mae_corrected": corrected_mae,
        "mae_naive": naive_mae,
        "edge_vs_champion": edge_champion,
        "edge_vs_naive": edge_naive,
        "keep_margin": margin,
        "passed": passed,
        "reason": "PASS" if passed else "NO_MARGIN",
        "hour_fit_rows": counts.tolist(),
        "hour_median_residual": [None if not np.isfinite(value) else float(value) for value in table],
        "embedding_scale": scale,
        "target_mean_h1": float(mean[0]),
        "target_std_h1": float(std[0]),
    }
    write_result(out, payload, "one inner-cut hour-median residual of the short champion")
    print(
        f"SCORE rows {len(score_idx)} champion {champion_mae:.8f} corrected {corrected_mae:.8f} "
        f"naive {naive_mae:.8f} edge_champion {edge_champion:.8f} edge_naive {edge_naive:.8f}",
        flush=True,
    )
    print("PROBE_PASS" if passed else "PROBE_STOP", flush=True)
    print("HOUR_MEDIAN_DONE", flush=True)


if __name__ == "__main__":
    main()
