#!/usr/bin/env python3
"""Own-mask seasonal increment for horizon 1, then horizon 2 only if the gate passes.

Reads IMPROVE_OWNMASK_PLAN.md. The saved causal STL is not refit. The joint
short champion is not retrained. 2024 is predicted once per trained horizon,
after that horizon's champion exists.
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


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```improve-ownmask\n"
    start = text.index(marker) + len(marker)
    plan = json.loads(text[start : text.index("\n```", start)])
    if plan.get("schema") != "retsu_improve_ownmask.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("asset") != "eurusd" or plan.get("target") != "seasonal_increment":
        raise SystemExit("PLAN_TARGET")
    if plan.get("horizons_in_order") != [1, 2] or int(plan.get("budget_trainings_max", 0)) != 2:
        raise SystemExit("PLAN_BUDGET")
    if plan.get("scope") != "full_encoder" or plan.get("head") != "linear":
        raise SystemExit("PLAN_MODEL")
    if abs(float(plan["encoder_lr"]) - 3e-6) > 1e-15 or abs(float(plan["head_lr"]) - 3e-4) > 1e-15:
        raise SystemExit("PLAN_ENCODER_LR")
    if abs(float(plan["keep_margin"]) - 1e-5) > 1e-18:
        raise SystemExit("PLAN_MARGIN")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-improve-ownmask":
        raise SystemExit("PLAN_OUT")
    if plan.get("recipe_identity") != "recipe_c1c386eb49593197" or int(plan["columns"]) != 118:
        raise SystemExit("PLAN_COLUMNS")
    joint = plan["joint_rows"]
    if [int(joint[key]) for key in ("fit", "monitor", "hold")] != [22667, 1506, 3303]:
        raise SystemExit("PLAN_ROWS")
    return plan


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
    return increment.astype(np.float32), admitted


def require_superset(name: str, key: str, alone: np.ndarray, joint: np.ndarray, declared: int) -> np.ndarray:
    common = np.intersect1d(alone, joint)
    if len(joint) != declared or len(common) != declared:
        raise SystemExit(f"ROW_DRIFT {name} {key} {len(alone)} {len(common)} {declared}")
    if len(alone) < declared:
        raise SystemExit(f"ROW_DRIFT {name} {key} less {len(alone)} {declared}")
    return common


def disjoint(name: str, parts: dict) -> None:
    ids = {key: set(np.asarray(value).tolist()) for key, value in parts.items()}
    for left, right in (("fit", "monitor"), ("fit", "hold"), ("monitor", "hold")):
        if ids[left] & ids[right]:
            raise SystemExit(f"SPLIT_OVERLAP {name} {left} {right}")


def prepare(plan: dict) -> dict:
    phase = Path(plan["phase2_dir"])
    data = np.load(phase / "dataset.npz")
    base = np.load(plan["base_dataset"])
    loaded = np.load(phase / "windows.npz")
    if not np.array_equal(data["ts"], base["ts"]) or not np.array_equal(loaded["ts"], data["ts"]):
        raise SystemExit("WINDOWS_TS")
    full = loaded["windows"]
    if full.ndim != 3 or full.shape[1] != 13 or full.shape[2] != 164:
        raise SystemExit(f"WINDOWS_SHAPE {full.shape}")
    nonzero = np.any(full != 0, axis=(1, 2))
    if not np.all(nonzero[data["ok_short"]]):
        raise SystemExit("ZERO_WINDOW_ON_SHORT")
    names = json.loads((phase / "MANIFEST.json").read_text())["columns"]
    recipe = json.loads(Path(plan["recipe_path"]).read_text())
    if recipe.get("identity") != plan["recipe_identity"]:
        raise SystemExit("RECIPE_IDENTITY")
    columns = recipe["list"]["columns"]
    if int(recipe["list"]["n"]) != len(columns) or len(columns) != 118 or len(names) != 164:
        raise SystemExit(f"RECIPE_COLUMNS {len(columns)}")
    windows = step3.slice_windows(full, names, columns)
    if windows.shape[2] != 118:
        raise SystemExit(f"WINDOWS_SHAPE {windows.shape}")
    series = np.load(plan["stl_series"])
    for key in ("avail_ns", "close", "seasonal", "trend", "resid"):
        if key not in series.files:
            raise SystemExit(f"SERIES_MISMATCH missing {key}")
    avail = series["avail_ns"].astype(np.int64)
    seasonal = series["seasonal"].astype(np.float64)
    if not (len(avail) == len(seasonal) == len(series["trend"]) == len(series["resid"]) == len(series["close"])):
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
    gap = float(np.nanmax(np.abs(plain[data["ok_short"]] - data["y_short"][data["ok_short"], 0].astype(np.float64))))
    if not np.isfinite(gap) or gap > 1e-6:
        raise SystemExit(f"SERIES_MISMATCH {gap}")
    print("IMPROVE_SERIES", flush=True)
    bundle_dir = exp.ROOT / "model/61/bundle"
    joined, real = exp.assemble(exp.PARENT, bundle_dir, exp.ROOT / "history397-61-r2")
    risk = json.loads((exp.PARENT / "RISK.json").read_text())
    bounds = {
        **exp.segment_bounds(joined, risk, "2016-01-01", "2024-01-01"),
        **exp.segment_bounds(real, risk, "2024-01-01", "2025-01-01"),
    }
    print("IMPROVE_BOUNDS", flush=True)
    joint = step3.cuts(ts, data, data["ok_short"], plan)
    joint_parts = {"fit": joint["refit"], "monitor": joint["monitor"], "hold": joint["hold"]}
    prepared = {"windows": windows, "recipe": recipe, "jobs": {}}
    for horizon in plan["horizons_in_order"]:
        name = f"h{horizon}"
        increment, admitted = labels_for(ts, seasonal, by_avail, bounds, horizon)
        mask = admitted & nonzero
        parts = {
            "fit": np.flatnonzero(data["pool"] & mask),
            "monitor": np.flatnonzero(data["monitor"] & mask),
            "hold": np.flatnonzero(data["holdout"] & mask),
        }
        disjoint(name, parts)
        common = {}
        for key in ("fit", "monitor", "hold"):
            common[key] = require_superset(name, key, parts[key], joint_parts[key], int(plan["joint_rows"][key]))
        column = horizon - 1
        stored = data["y_short"][:, column]
        for key in ("fit", "monitor", "hold"):
            idx = common[key]
            gap = float(np.nanmax(np.abs(increment[idx].astype(np.float64) - stored[idx].astype(np.float64))))
            if not np.isfinite(gap) or gap > 1e-6:
                raise SystemExit(f"LABEL_GAP {name} {key} {gap}")
        y = increment.reshape(-1, 1)
        for key in ("fit", "monitor", "hold"):
            if not np.isfinite(y[parts[key]]).all():
                raise SystemExit(f"LABEL_GAP {name} {key} nonfinite")
        print(
            f"ROWS {name} fit {len(parts['fit'])} monitor {len(parts['monitor'])} hold {len(parts['hold'])} "
            f"common_fit {len(common['fit'])} common_monitor {len(common['monitor'])} common_hold {len(common['hold'])}",
            flush=True,
        )
        prepared["jobs"][name] = {
            "horizon": horizon,
            "y": y,
            "parts": parts,
            "common": common,
        }
    return prepared


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def score_index(model, head, record, windows, idx, y, batch: int) -> dict:
    mean = np.asarray(record["target_mean"], dtype=np.float64)
    std = np.asarray(record["target_std"], dtype=np.float64)
    pred = step3.predict(model, model.loss.actor_network_params, head, float(record["embedding_scale"]), windows, idx, batch)
    mae, per = step3.price_mae(pred, y[idx], mean, std)
    naive = float(np.mean(np.abs(y[idx, 0].astype(np.float64))))
    return {"rows": int(len(idx)), "mae": mae, "per": per[0], "naive": naive}


def beats(baseline: float, mae: float, margin: float) -> bool:
    return float(baseline) - float(mae) > float(margin)


def load_champion(recipe, effective, horizon: int, path: Path):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = step3.fresh_model(recipe, effective)
    head = step4.make_head("linear", model.actor_net.encoder.features_dim, [horizon], float(horizon))
    head.load_state_dict(bundle["head"])
    step4.restore_encoder(model, bundle["encoder"])
    if bundle["record"].get("state") != "job_done":
        raise SystemExit(f"NO_CHAMPION h{horizon}")
    return model, head, bundle["record"]


def main() -> None:
    preflight = "--preflight" in sys.argv
    plan = load_plan(Path(sys.argv[sys.argv.index("--plan") + 1]))
    out = Path(plan["out_dir"]).resolve()
    for finished in plan["finished_dirs"]:
        finished_path = Path(finished).resolve()
        if out == finished_path or str(out).startswith(str(finished_path) + "/"):
            raise SystemExit("REFUSING_FINISHED")
    print("IMPROVE_START", flush=True)
    if (out / "IMPROVE_OWNMASK_DONE").exists():
        print("IMPROVE_OWNMASK_DONE", flush=True)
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
        "budget_trainings_max": 2,
        "keep_margin": plan["keep_margin"],
        "holdout_2024": "one predict per trained horizon after its champion exists",
        "rows": {
            name: {key: int(len(item["parts"][key])) for key in ("fit", "monitor", "hold")}
            for name, item in prepared["jobs"].items()
        },
    })
    print("IMPROVE_DECLARED", flush=True)
    margin = float(plan["keep_margin"])
    batch = int(plan["batch"])
    continue_next = True
    for horizon in plan["horizons_in_order"]:
        name = f"h{horizon}"
        if not continue_next:
            print(f"GATE_STOP {name} not opened", flush=True)
            break
        item = prepared["jobs"][name]
        job_dir = out / name
        if not step3.job_done(job_dir):
            model = step3.fresh_model(prepared["recipe"], effective)
            trainable = step4.encoder_trainable(model, "full_encoder")
            head = step4.make_head("linear", model.actor_net.encoder.features_dim, [horizon], float(horizon))
            step4.train_cell(
                model, head, trainable, prepared["windows"], item["y"],
                item["parts"]["fit"], item["parts"]["monitor"], plan, job_dir, name,
                [horizon], float(plan["encoder_lr"]), "H2 2023 monitor", "seasonal increment",
            )
            del model, head
            torch.cuda.empty_cache()
        model, head, record = load_champion(prepared["recipe"], effective, horizon, job_dir / "champion.pt")
        result_path = job_dir / "gate.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            common_h2 = score_index(model, head, record, prepared["windows"], item["common"]["monitor"], item["y"], batch)
            common_2024 = score_index(model, head, record, prepared["windows"], item["common"]["hold"], item["y"], batch)
            baseline = plan["baselines"][str(horizon)]
            result = {
                "horizon": horizon,
                "definition": "MAE of the seasonal increment in EURUSD price units. The naive is a zero increment.",
                "fit_rows": int(len(item["parts"]["fit"])),
                "own_mask_validation_rows": int(record["validation_rows"]),
                "own_mask_validation_mae": record["champion_val_mae"],
                "champion_epoch": record["best_epoch"],
                "stopped_epoch": record["epoch"],
                "train_mae": record["champion_train_mae"],
                "train_rows": record["train_rows"],
                "common_h2_2023": {
                    "split": "Validation H2 2023",
                    "rows": common_h2["rows"],
                    "mae": common_h2["mae"],
                    "naive": common_h2["naive"],
                    "baseline_mae": baseline["h2_2023"],
                },
                "common_2024": {
                    "split": "Test 2024",
                    "rows": common_2024["rows"],
                    "mae": common_2024["mae"],
                    "naive": common_2024["naive"],
                    "baseline_mae": baseline["test_2024"],
                },
            }
            result["passed_h2"] = beats(baseline["h2_2023"], common_h2["mae"], margin)
            result["passed_2024"] = beats(baseline["test_2024"], common_2024["mae"], margin)
            write_json(result_path, result)
        print(
            f"GATE {name} h2_rows {result['common_h2_2023']['rows']} "
            f"mae {result['common_h2_2023']['mae']:.8f} naive {result['common_h2_2023']['naive']:.8f} "
            f"baseline {result['common_h2_2023']['baseline_mae']:.8f} passed {result['passed_h2']}",
            flush=True,
        )
        print(
            f"SCORE split=test_2024 job={name} horizon={horizon} rows={result['common_2024']['rows']} "
            f"mae={result['common_2024']['mae']:.8f} naive={result['common_2024']['naive']:.8f} "
            f"baseline={result['common_2024']['baseline_mae']:.8f}",
            flush=True,
        )
        continue_next = bool(result["passed_h2"] and result["passed_2024"])
        if continue_next:
            print(f"GATE_CONTINUE {name}", flush=True)
        else:
            print(f"GATE_STOP {name}", flush=True)
        del model, head
        torch.cuda.empty_cache()
    (out / "IMPROVE_OWNMASK_DONE").write_text("own-mask sequence finished under the written stop rule\n")
    print("IMPROVE_OWNMASK_DONE", flush=True)


if __name__ == "__main__":
    main()
