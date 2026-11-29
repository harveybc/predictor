#!/usr/bin/env python3
"""EURUSD trend increment added to the predicted seasonal increment.

Reads OPTION4_PLAN.md. Four declared jobs, no search. The saved causal STL
series is read and not refit. 2024 is predicted once, after all four trend
champions exist. The seasonal champions are restored for that sum and are
not trained again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/var/tmp/retsu-phase1")
import train_phase2_step4 as step4  # noqa: E402
import export_dataset as exp  # noqa: E402

step3 = step4.step3

EXPECTED = {
    "short": {"horizons": [1, 2, 3, 4, 5, 6], "encoder_lr": 3e-6, "columns": 118, "windows": "sealed", "mask": "ok_short"},
    "long": {"horizons": [24, 48], "encoder_lr": 3e-5, "columns": 112, "windows": "sealed", "mask": "ok_long"},
    "h12": {"horizons": [12], "encoder_lr": 3e-6, "columns": 164, "windows": "parent", "mask": "same_segment"},
    "h36": {"horizons": [36], "encoder_lr": 3e-5, "columns": 164, "windows": "parent", "mask": "same_segment"},
}
SPLIT_NAME = {"monitor": "Validation H2 2023", "hold": "Test 2024"}


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```option4\n"
    start = text.index(marker) + len(marker)
    plan = json.loads(text[start : text.index("\n```", start)])
    if plan.get("schema") != "retsu_option4.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("asset") != "eurusd" or plan.get("target") != "trend_increment":
        raise SystemExit("PLAN_TARGET")
    if int(plan.get("budget_trainings", 0)) != 4:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("scope") != "full_encoder" or plan.get("head") != "linear":
        raise SystemExit("PLAN_MODEL")
    if abs(float(plan["head_lr"]) - 3e-4) > 1e-15:
        raise SystemExit("PLAN_HEAD_LR")
    if abs(float(plan["seasonal_drift_abs"]) - 1e-5) > 1e-18:
        raise SystemExit("PLAN_DRIFT")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-option4":
        raise SystemExit("PLAN_OUT")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or [job["name"] for job in jobs] != list(EXPECTED):
        raise SystemExit("PLAN_JOBS")
    for job in jobs:
        spec = EXPECTED[job["name"]]
        if list(job["horizons"]) != spec["horizons"]:
            raise SystemExit(f"PLAN_HORIZONS {job['name']}")
        if abs(float(job["encoder_lr"]) - spec["encoder_lr"]) > 1e-15:
            raise SystemExit(f"PLAN_ENCODER_LR {job['name']}")
        if int(job["columns"]) != spec["columns"] or job["windows"] != spec["windows"] or job["mask"] != spec["mask"]:
            raise SystemExit(f"PLAN_COLUMNS {job['name']}")
        rows = job["rows"]
        if int(rows["fit"]) < int(plan["min_pool"]) or int(rows["monitor"]) < int(plan["min_monitor"]):
            raise SystemExit(f"PLAN_ROWS {job['name']}")
        if int(rows["hold"]) < int(plan["min_monitor"]):
            raise SystemExit(f"PLAN_ROWS {job['name']} hold")
    return plan


def labels_for(ts: np.ndarray, series: np.ndarray, by_avail: dict, bounds: dict, horizon: int) -> tuple[np.ndarray, np.ndarray]:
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
    return increment.astype(np.float32), admitted


def stack_labels(ts, series, by_avail, bounds, horizons: list[int]) -> tuple[np.ndarray, list[np.ndarray]]:
    columns = []
    masks = []
    for horizon in horizons:
        increment, admitted = labels_for(ts, series, by_avail, bounds, horizon)
        columns.append(increment)
        masks.append(admitted)
    return np.column_stack(columns), masks


def close_enough(got: float, expected: float, tol: float) -> bool:
    return abs(float(got) - float(expected)) <= tol


def stored_per_horizon(payload: dict, horizons: list[int], key: str) -> dict[str, float]:
    per = payload.get(key)
    if not isinstance(per, dict):
        if len(horizons) == 1 and "mae" in payload:
            return {str(horizons[0]): float(payload["mae"])}
        raise SystemExit("PLAN_ARTIFACT")
    return {str(horizon): float(per[str(horizon)]) for horizon in horizons}


def assert_stored_mae(path: Path, horizons: list[int], expected: dict, tol: float, label: str) -> None:
    payload = json.loads(path.read_text())
    if not close_enough(payload["mae"], expected["mae"], tol):
        raise SystemExit(f"PLAN_ARTIFACT {label} mae {payload['mae']} {expected['mae']}")
    per = stored_per_horizon(payload, horizons, "mae_per_horizon" if "mae_per_horizon" in payload else "champion_val_mae_per_horizon")
    for horizon in horizons:
        key = str(horizon)
        if key not in per or not close_enough(per[key], expected["per_horizon"][key], tol):
            raise SystemExit(f"PLAN_ARTIFACT {label} {key}")


def assert_status_mae(path: Path, horizons: list[int], expected: dict, tol: float, label: str) -> None:
    payload = json.loads(path.read_text())
    if payload.get("state") != "job_done":
        raise SystemExit(f"PLAN_ARTIFACT {label} state")
    if not close_enough(payload["champion_val_mae"], expected["mae"], tol):
        raise SystemExit(f"PLAN_ARTIFACT {label} mae")
    per = payload["champion_val_mae_per_horizon"]
    for horizon in horizons:
        key = str(horizon)
        if not close_enough(per[key], expected["per_horizon"][key], tol):
            raise SystemExit(f"PLAN_ARTIFACT {label} {key}")


def disjoint(parts: dict, name: str) -> None:
    ids = {key: set(value.tolist()) for key, value in parts.items()}
    for left, right in (("fit", "monitor"), ("fit", "hold"), ("monitor", "hold")):
        if ids[left] & ids[right]:
            raise SystemExit(f"SPLIT_OVERLAP {name} {left} {right}")


def require_rows(name: str, parts: dict, declared: dict) -> None:
    for key in ("fit", "monitor", "hold"):
        got = int(len(parts[key]))
        if got != int(declared[key]):
            raise SystemExit(f"ROW_DRIFT {name} {key} {got} {declared[key]}")


def require_finite(name: str, values: np.ndarray, idx: np.ndarray, label: str) -> None:
    if idx.size == 0 or not np.isfinite(values[idx]).all():
        raise SystemExit(f"{label} {name}")


def load_recipe(job: dict) -> dict:
    recipe = json.loads(Path(job["recipe_path"]).read_text())
    if recipe.get("identity") != job["recipe_identity"]:
        raise SystemExit(f"RECIPE_IDENTITY {job['name']}")
    columns = recipe["list"]["columns"]
    if int(recipe["list"]["n"]) != len(columns) or len(columns) != int(job["columns"]):
        raise SystemExit(f"RECIPE_COLUMNS {job['name']} {len(columns)}")
    return recipe


def windows_for(job: dict, full_windows: np.ndarray, names: list[str], recipe: dict) -> np.ndarray:
    if job["windows"] == "parent":
        if full_windows.shape[2] != int(job["columns"]):
            raise SystemExit(f"WINDOWS_SHAPE {job['name']} {full_windows.shape}")
        return full_windows
    if job["windows"] != "sealed":
        raise SystemExit(f"PLAN_COLUMNS {job['name']}")
    sliced = step3.slice_windows(full_windows, names, recipe["list"]["columns"])
    if sliced.shape[2] != int(job["columns"]):
        raise SystemExit(f"WINDOWS_SHAPE {job['name']} {sliced.shape}")
    return sliced


def prepare(plan: dict) -> dict:
    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
    base = np.load(plan["base_dataset"])
    loaded = np.load(phase / "windows.npz")
    if not np.array_equal(data["ts"], base["ts"]) or not np.array_equal(loaded["ts"], data["ts"]):
        raise SystemExit("WINDOWS_TS")
    full_windows = loaded["windows"]
    if full_windows.ndim != 3 or full_windows.shape[1] != 13 or full_windows.shape[2] != 164:
        raise SystemExit(f"WINDOWS_SHAPE {full_windows.shape}")
    nonzero = np.any(full_windows != 0, axis=(1, 2))
    if not np.all(nonzero[data["ok_short"]]):
        raise SystemExit("ZERO_WINDOW_ON_SHORT")
    names = json.loads((phase / "MANIFEST.json").read_text())["columns"]
    if len(names) != 164:
        raise SystemExit(f"RECIPE_COLUMNS manifest {len(names)}")
    series = np.load(plan["stl_series"])
    for key in ("avail_ns", "close", "seasonal", "trend", "resid"):
        if key not in series.files:
            raise SystemExit(f"SERIES_MISMATCH missing {key}")
    avail = series["avail_ns"].astype(np.int64)
    seasonal = series["seasonal"].astype(np.float64)
    trend = series["trend"].astype(np.float64)
    if not (len(avail) == len(seasonal) == len(trend) == len(series["resid"]) == len(series["close"])):
        raise SystemExit("SERIES_MISMATCH length")
    by_avail = {int(stamp): i for i, stamp in enumerate(avail)}
    ts = data["ts"].astype(np.int64)
    plain = np.full(len(ts), np.nan, np.float64)
    for i, origin in enumerate(ts):
        left_i = by_avail.get(int(origin))
        right_i = by_avail.get(int(origin) + exp.HOUR)
        if left_i is None or right_i is None:
            continue
        left = seasonal[left_i]
        right = seasonal[right_i]
        if np.isfinite(left) and np.isfinite(right):
            plain[i] = right - left
    ok = data["ok_short"]
    gap = float(np.nanmax(np.abs(plain[ok] - data["y_short"][ok, 0].astype(np.float64))))
    if not np.isfinite(gap) or gap > 1e-6:
        raise SystemExit(f"SERIES_MISMATCH {gap}")
    print("OPTION4_SERIES", flush=True)
    bundle_dir = exp.ROOT / "model/61/bundle"
    joined, real = exp.assemble(exp.PARENT, bundle_dir, exp.ROOT / "history397-61-r2")
    risk = json.loads((exp.PARENT / "RISK.json").read_text())
    bounds = {
        **exp.segment_bounds(joined, risk, "2016-01-01", "2024-01-01"),
        **exp.segment_bounds(real, risk, "2024-01-01", "2025-01-01"),
    }
    print("OPTION4_BOUNDS", flush=True)
    prepared = {}
    for job in plan["jobs"]:
        name = job["name"]
        horizons = [int(h) for h in job["horizons"]]
        recipe = load_recipe(job)
        windows = windows_for(job, full_windows, names, recipe)
        y_seasonal, seasonal_masks = stack_labels(ts, seasonal, by_avail, bounds, horizons)
        y_trend, _trend_masks = stack_labels(ts, trend, by_avail, bounds, horizons)
        if job["mask"] == "same_segment":
            admitted = np.logical_and.reduce(seasonal_masks)
            mask = admitted & nonzero
            parts = {
                "fit": np.flatnonzero(data["pool"] & mask),
                "monitor": np.flatnonzero(data["monitor"] & mask),
                "hold": np.flatnonzero(data["holdout"] & mask),
            }
        else:
            parts = step3.cuts(ts, data, data[job["mask"]], plan)
            parts = {key: parts[key] for key in ("refit", "monitor", "hold")}
            parts["fit"] = parts.pop("refit")
            stored = data[job["y_key"]]
            if stored.shape[1] != len(horizons):
                raise SystemExit(f"LABEL_GAP {name} y_width {stored.shape[1]}")
            idx = np.concatenate([parts["fit"], parts["monitor"], parts["hold"]])
            gap = float(np.nanmax(np.abs(y_seasonal[idx].astype(np.float64) - stored[idx].astype(np.float64))))
            if not np.isfinite(gap) or gap > 1e-6:
                raise SystemExit(f"LABEL_GAP {name} {gap}")
            y_seasonal = stored.astype(np.float32)
        disjoint(parts, name)
        require_rows(name, parts, job["rows"])
        for key, idx in parts.items():
            require_finite(f"{name} {key}", y_trend, idx, "TREND_GAP")
            require_finite(f"{name} {key}", y_seasonal, idx, "LABEL_GAP")
        counts = {key: int(len(value)) for key, value in parts.items()}
        print(
            f"ROWS {name} fit {counts['fit']} monitor {counts['monitor']} hold {counts['hold']}",
            flush=True,
        )
        assert_status_mae(Path(job["seasonal_status"]), horizons, job["seasonal_h2_2023"], 1e-12, f"{name} h2")
        assert_stored_mae(Path(job["seasonal_holdout"]), horizons, job["seasonal_2024"], 1e-12, f"{name} 2024")
        if not Path(job["seasonal_champion"]).is_file():
            raise SystemExit(f"PLAN_ARTIFACT {name} champion")
        prepared[name] = {
            "job": job,
            "recipe": recipe,
            "windows": windows,
            "y_trend": y_trend,
            "y_seasonal": y_seasonal.astype(np.float32),
            "parts": parts,
            "counts": counts,
            "horizons": horizons,
        }
    return prepared


def score_split(model_trend, trend_bundle, model_seasonal, seasonal_bundle, windows, idx, y_trend, y_seasonal, horizons, batch: int) -> dict:
    trend_record = trend_bundle["record"]
    seasonal_record = seasonal_bundle["record"]
    trend_mean = np.asarray(trend_record["target_mean"], dtype=np.float64)
    trend_std = np.asarray(trend_record["target_std"], dtype=np.float64)
    seasonal_mean = np.asarray(seasonal_record["target_mean"], dtype=np.float64)
    seasonal_std = np.asarray(seasonal_record["target_std"], dtype=np.float64)
    trend_z = step3.predict(
        model_trend, model_trend.loss.actor_network_params, trend_bundle["head_module"],
        float(trend_record["embedding_scale"]), windows, idx, batch,
    )
    seasonal_z = step3.predict(
        model_seasonal, model_seasonal.loss.actor_network_params, seasonal_bundle["head_module"],
        float(seasonal_record["embedding_scale"]), windows, idx, batch,
    )
    y_t = y_trend[idx]
    y_s = y_seasonal[idx]
    trend_mae, trend_per = step3.price_mae(trend_z, y_t, trend_mean, trend_std)
    seasonal_mae, seasonal_per = step3.price_mae(seasonal_z, y_s, seasonal_mean, seasonal_std)
    trend_hat = np.column_stack([trend_z[:, i] * trend_std[i] + trend_mean[i] for i in range(len(horizons))])
    seasonal_hat = np.column_stack([seasonal_z[:, i] * seasonal_std[i] + seasonal_mean[i] for i in range(len(horizons))])
    denoised = y_t.astype(np.float64) + y_s.astype(np.float64)
    summed = trend_hat + seasonal_hat
    sum_per = [float(np.mean(np.abs(summed[:, i] - denoised[:, i]))) for i in range(len(horizons))]
    sum_naive = [float(np.mean(np.abs(denoised[:, i]))) for i in range(len(horizons))]
    trend_naive = [float(np.mean(np.abs(y_t[:, i].astype(np.float64)))) for i in range(len(horizons))]
    return {
        "rows": int(len(idx)),
        "trend_mae": trend_mae,
        "trend_per": trend_per,
        "trend_naive": trend_naive,
        "seasonal_mae": seasonal_mae,
        "seasonal_per": seasonal_per,
        "sum_mae": float(np.mean(sum_per)),
        "sum_per": sum_per,
        "sum_naive": sum_naive,
    }


def restore_pair(item: dict, effective: dict, kind: str, bundle_path: Path):
    job = item["job"]
    horizons = item["horizons"]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    model = step3.fresh_model(item["recipe"], effective)
    head = step4.make_head("linear", model.actor_net.encoder.features_dim, horizons, float(job["h_ref"]))
    head.load_state_dict(bundle["head"])
    step4.restore_encoder(model, bundle["encoder"])
    bundle["head_module"] = head
    if bundle["record"].get("state") != "job_done":
        raise SystemExit(f"NO_CHAMPION {kind} {job['name']}")
    return model, head, bundle


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def emit_score(name: str, split: str, horizons: list[int], measured: dict) -> None:
    for i, horizon in enumerate(horizons):
        print(
            f"SCORE split={split} job={name} horizon={horizon} rows={measured['rows']} "
            f"trend_mae={measured['trend_per'][i]:.8f} trend_naive={measured['trend_naive'][i]:.8f} "
            f"sum_mae={measured['sum_per'][i]:.8f} sum_naive={measured['sum_naive'][i]:.8f}",
            flush=True,
        )


def check_drift(name: str, split: str, horizons: list[int], measured: dict, expected: dict, tol: float) -> None:
    if not close_enough(measured["seasonal_mae"], expected["mae"], tol):
        raise SystemExit(f"SEASONAL_DRIFT {name} {split} mean {measured['seasonal_mae']} {expected['mae']}")
    for i, horizon in enumerate(horizons):
        key = str(horizon)
        if not close_enough(measured["seasonal_per"][i], expected["per_horizon"][key], tol):
            raise SystemExit(
                f"SEASONAL_DRIFT {name} {split} {key} {measured['seasonal_per'][i]} {expected['per_horizon'][key]}"
            )


def main() -> None:
    preflight = "--preflight" in sys.argv
    plan = load_plan(Path(sys.argv[sys.argv.index("--plan") + 1]))
    out = Path(plan["out_dir"]).resolve()
    for finished in plan["finished_dirs"]:
        finished_path = Path(finished).resolve()
        if out == finished_path or str(out).startswith(str(finished_path) + "/"):
            raise SystemExit("REFUSING_FINISHED")
    print("OPTION4_START", flush=True)
    if (out / "OPTION4_DONE").exists():
        print("OPTION4_DONE", flush=True)
        return
    prepared = prepare(plan)
    if preflight:
        print("PREFLIGHT_OK", flush=True)
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA_REQUIRED")
    effective = json.loads(step3.MODEL_CONFIG.read_text())
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "DECLARED.json", {
        "schema": plan["schema"],
        "budget_trainings": 4,
        "target": "trend increment",
        "holdout_2024": "not predicted until all four trend champions exist",
        "rows": {name: item["counts"] for name, item in prepared.items()},
    })
    print("OPTION4_DECLARED", flush=True)
    for name, item in prepared.items():
        job_dir = out / name
        if step3.job_done(job_dir):
            print(f"JOB_DONE {name} already trained", flush=True)
            continue
        job = item["job"]
        model = step3.fresh_model(item["recipe"], effective)
        trainable = step4.encoder_trainable(model, "full_encoder")
        head = step4.make_head("linear", model.actor_net.encoder.features_dim, item["horizons"], float(job["h_ref"]))
        step4.train_cell(
            model, head, trainable, item["windows"], item["y_trend"],
            item["parts"]["fit"], item["parts"]["monitor"], plan, job_dir, name,
            item["horizons"], float(job["encoder_lr"]), "H2 2023 monitor", "trend increment",
        )
        del model, head
        torch.cuda.empty_cache()
    if any(not step3.job_done(out / name) for name in prepared):
        raise SystemExit("NO_CHAMPION")
    tol = float(plan["seasonal_drift_abs"])
    batch = int(plan["batch"])
    for name, item in prepared.items():
        job = item["job"]
        horizons = item["horizons"]
        trend_model, trend_head, trend_bundle = restore_pair(item, effective, "trend", out / name / "champion.pt")
        seasonal_model, seasonal_head, seasonal_bundle = restore_pair(
            item, effective, "seasonal", Path(job["seasonal_champion"]),
        )
        for split, idx in (("monitor", item["parts"]["monitor"]), ("hold", item["parts"]["hold"])):
            score_path = out / name / f"sum_{split}.json"
            if score_path.exists():
                print(f"SCORE split={split} job={name} already written", flush=True)
                continue
            measured = score_split(
                trend_model, trend_bundle, seasonal_model, seasonal_bundle,
                item["windows"], idx, item["y_trend"], item["y_seasonal"], horizons, batch,
            )
            expected = job["seasonal_h2_2023"] if split == "monitor" else job["seasonal_2024"]
            check_drift(name, split, horizons, measured, expected, tol)
            payload = {
                "job": name,
                "split": SPLIT_NAME[split],
                "rows": measured["rows"],
                "horizons": horizons,
                "definition": (
                    "MAE in EURUSD price units. The trend target is trend(t+h)-trend(t). "
                    "The sum is the predicted trend increment plus the predicted seasonal increment. "
                    "The naive is a zero increment of that same series."
                ),
                "trend_mae": measured["trend_mae"],
                "trend_mae_per_horizon": {str(h): measured["trend_per"][i] for i, h in enumerate(horizons)},
                "trend_naive_per_horizon": {str(h): measured["trend_naive"][i] for i, h in enumerate(horizons)},
                "sum_mae": measured["sum_mae"],
                "sum_mae_per_horizon": {str(h): measured["sum_per"][i] for i, h in enumerate(horizons)},
                "sum_naive_per_horizon": {str(h): measured["sum_naive"][i] for i, h in enumerate(horizons)},
                "seasonal_component_mae": measured["seasonal_mae"],
                "seasonal_component_per_horizon": {str(h): measured["seasonal_per"][i] for i, h in enumerate(horizons)},
                "trend_champion_epoch": trend_bundle["record"]["best_epoch"],
                "trend_validation_rows": trend_bundle["record"]["validation_rows"],
                "trend_train_rows": trend_bundle["record"]["train_rows"],
            }
            write_json(score_path, payload)
            emit_score(name, split, horizons, measured)
        del trend_model, trend_head, seasonal_model, seasonal_head
        torch.cuda.empty_cache()
    (out / "OPTION4_DONE").write_text("four trend champions, one sum on H2 2023 and one sum on 2024\n")
    print("OPTION4_DONE", flush=True)


if __name__ == "__main__":
    main()
