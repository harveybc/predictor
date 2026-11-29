#!/usr/bin/env python3
"""Feature selection and horizon-6 training for the three admitted pairs.

Reads OPTION3_SELECT_PLAN.md. EURUSD is not loaded. 2024 is predicted once
per pair, and only after the three refits exist. The preparatory encoder
stays at seed 7. two_pass_greedy zeros family blocks on that frozen model.
The refit unfreezes the full actor encoder.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUNTIME = Path("/var/tmp/sac399-series/runtime")
sys.path.insert(0, str(RUNTIME))
from app.rl_subset import seal_recipe, subset_recipe  # noqa: E402

MODEL_CONFIG = Path("/var/tmp/sac399-series/model/61/bundle/MODEL_CONFIG.json")
FORBIDDEN = {
    "recipe_b8fa85625fe025a7",
    "recipe_b5fb7bcdfa1dbec8",
    "recipe_cb69e8f60044af7f",
    "recipe_c1c386eb49593197",
    "recipe_b26b8532fd6e03c3",
}
INNER = "inner train [2022-07-01, 2023-01-01)"
MONITOR = "H2 2023 monitor"
HORIZON = [6]


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```option3-select\n"
    start = text.index(marker) + len(marker)
    plan = json.loads(text[start : text.index("\n```", start)])
    if plan.get("schema") != "retsu_option3_select.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("assets") != ["usdchf", "usdjpy", "nzdusd"]:
        raise SystemExit("PLAN_ASSETS")
    if plan.get("families") != ["technical", "statistical", "wavelet", "emd", "fracdiff", "hilbert", "multitaper"]:
        raise SystemExit("PLAN_FAMILIES")
    if plan.get("horizon") != 6:
        raise SystemExit("PLAN_HORIZON")
    stl = plan.get("stl") or {}
    if [stl.get(key) for key in ("period", "seasonal", "robust", "history")] != [48, 13, False, 384]:
        raise SystemExit("PLAN_STL")
    if not plan.get("remove_on_tie_deletion_only"):
        raise SystemExit("PLAN_TIE")
    if float(plan.get("tolerance", -1)) != 0.0 or int(plan.get("min_features", 0)) != 1:
        raise SystemExit("PLAN_SELECT")
    if abs(float(plan["head_lr"]) - 3e-4) > 1e-18 or abs(float(plan["refit_encoder_lr"]) - 3e-6) > 1e-18:
        raise SystemExit("PLAN_LR")
    if int(plan["seed"]) != 7 or int(plan["window_observations"]) != 13 or int(plan["window_stride"]) != 2:
        raise SystemExit("PLAN_WINDOW")
    if int(plan["min_pool"]) != 1575 or int(plan["min_monitor"]) != 200:
        raise SystemExit("PLAN_ROWS")
    if plan.get("out_dir") != "/var/tmp/retsu-phase1-option3":
        raise SystemExit("PLAN_OUT")
    cuts = (
        plan["prep_fit_before"] == plan["prep_es_from"] == "2022-07-01T00:00:00Z"
        and plan["prep_es_until"] == plan["score_from"] == "2023-01-01T00:00:00Z"
        and plan["score_until"] == plan["monitor_from"] == "2023-07-01T00:00:00Z"
        and plan["monitor_until"] == plan["holdout_from"] == "2024-01-01T00:00:00Z"
    )
    if not cuts:
        raise SystemExit("PLAN_CUTS")
    return plan


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def ns(text: str) -> int:
    return int(np.datetime64(text.replace("Z", ""), "ns").astype(np.int64))


def column_groups(names: list[str], families: list[str], plan: dict) -> list[dict]:
    if len(names) != len(set(names)) or len(names) != len(families):
        raise SystemExit("FAMILY_COLUMNS")
    groups = []
    cursor = 0
    for family in plan["families"]:
        start = cursor
        while cursor < len(families) and families[cursor] == family:
            cursor += 1
        if cursor == start:
            raise SystemExit(f"FAMILY_EMPTY {family}")
        groups.append({"name": family, "columns": names[start:cursor], "kind": "conv"})
    if cursor != len(names):
        raise SystemExit("FAMILY_ORDER")
    for name in names:
        if name.startswith("learned") or name.startswith("sota") or name.split(".", 1)[0] not in plan["families"]:
            raise SystemExit("FAMILY_FORBIDDEN")
    return groups


def make_recipe(asset: str, groups: list[dict], plan: dict) -> dict:
    names = [name for group in groups for name in group["columns"]]
    cursor = 0
    indices = []
    for group in groups:
        count = len(group["columns"])
        indices.append(list(range(cursor, cursor + count)))
        cursor += count
    columns = []
    for name in names:
        columns.append({
            "store_column": name,
            "tensor_name": name,
            "consumer_ops": [],
            "then": "identity scaler; the trainer applies expanding z",
            "upstream": {"applied_in_store": False, "decision": "NONE", "store_column": name, "suffix": None},
        })
    observations = int(plan["window_observations"])
    stride = int(plan["window_stride"])
    recipe = {
        "schema": "expert_guided_consumer_recipe.v2",
        "scientific_release": False,
        "scope": "Synthetic seven-family recipe for one admitted pair. The trainer applies expanding z and does not use this scaler.",
        "store": {
            "file": f"{asset}_1h_seven_families",
            "sha256": digest(names),
            "manifest_sha256": digest({"asset": asset, "families": [group["name"] for group in groups]}),
        },
        "list": {"columns": names, "n": len(names), "sha256": digest(names), "file": "columns-from-npz"},
        "tensor": {
            "columns": columns,
            "window": {
                "observations": observations,
                "stride_rows": stride,
                "includes_current_completed_bar": True,
                "slot_offsets_rows": list(range(-(observations - 1) * stride, 1, stride)),
            },
        },
        "scaler": {
            "policy": "fixed_train",
            "features": names,
            "mean": [0.0] * len(names),
            "std": [1.0] * len(names),
            "ddof": 0,
            "constant_columns": [],
            "fit_period": ["2016-01-01", "2023-07-01"],
        },
        "representation": {
            "resolved": {
                "names": [group["name"] for group in groups],
                "indices": indices,
                "units": [2 for _ in groups],
                "kinds": ["conv" for _ in groups],
            },
            "groups": {
                "name": "option3_seven_families",
                "groups": {group["name"]: list(group["columns"]) for group in groups},
                "units": {group["name"]: 2 for group in groups},
                "kinds": {group["name"]: "conv" for group in groups},
            },
        },
        "regularization": {"dropout": 0.0, "wd": float(plan["weight_decay"]), "source": "option3 actor dropout 0"},
        "split": {
            "periods": {
                "TRAIN": ["2016-01-01", "2023-07-01"],
                "VALIDATION": ["2023-07-01", "2024-01-01"],
            },
            "test_closed_from": "2025-01-01",
            "status": "option3_inner_cuts",
            "support_status": "seven_shared_families",
        },
        "business": {"agent_state": "none: no agent feedback in the observation"},
        "labels": {"expert_used": False, "inherited_metadata_not_consumed": True, "mode": "none"},
        "provenance": {"derivation": "option3_synthetic_seven_shared_families", "asset": asset},
    }
    sealed = seal_recipe(recipe)
    if sealed["identity"] in FORBIDDEN:
        raise SystemExit("RECIPE_FORBIDDEN")
    return sealed


def load_asset(path: Path, plan: dict) -> dict:
    data = np.load(path, allow_pickle=False)
    names = [str(value) for value in data["names"].tolist()]
    families = [str(value) for value in data["families"].tolist()]
    groups = column_groups(names, families, plan)
    windows = data["windows"]
    if windows.ndim != 3 or windows.shape[1] != int(plan["window_observations"]) or windows.shape[2] != len(names):
        raise SystemExit("FAMILY_COLUMNS")
    valid = data["valid"].astype(bool)
    ts = data["ts"].astype(np.int64)
    y = data["y"].astype(np.float32).reshape(-1, 1)
    if not (len(ts) == len(valid) == len(y) == len(windows)):
        raise SystemExit("ROW_DRIFT length")
    return {"names": names, "groups": groups, "windows": windows, "valid": valid, "ts": ts, "y": y}


def cut_indices(asset: dict, plan: dict) -> tuple[dict, int]:
    ts = asset["ts"]
    valid = asset["valid"]
    bounds = {key: ns(plan[key]) for key in (
        "prep_fit_before", "prep_es_from", "prep_es_until", "score_from", "score_until",
        "monitor_from", "monitor_until", "holdout_from",
    )}
    parts = {
        "fit": np.flatnonzero(valid & (ts < bounds["prep_fit_before"])),
        "es": np.flatnonzero(valid & (ts >= bounds["prep_es_from"]) & (ts < bounds["prep_es_until"])),
        "score": np.flatnonzero(valid & (ts >= bounds["score_from"]) & (ts < bounds["score_until"])),
        "refit": np.flatnonzero(valid & (ts < bounds["monitor_from"])),
        "monitor": np.flatnonzero(valid & (ts >= bounds["monitor_from"]) & (ts < bounds["monitor_until"])),
    }
    hold = valid & (ts >= bounds["holdout_from"])
    ids = {key: set(value.tolist()) for key, value in parts.items()}
    for left, right in (
        ("fit", "es"), ("fit", "score"), ("fit", "monitor"),
        ("es", "score"), ("es", "monitor"), ("score", "monitor"),
        ("refit", "monitor"),
    ):
        if ids[left] & ids[right]:
            raise SystemExit(f"SPLIT_OVERLAP {left} {right}")
    if (ids["fit"] | ids["es"] | ids["score"]) - ids["refit"]:
        raise SystemExit("SPLIT_OVERLAP refit")
    if np.any(hold & ((ts < bounds["holdout_from"]) | (ts < bounds["monitor_until"]))):
        raise SystemExit("SPLIT_OVERLAP hold")
    hold_ids = set(np.flatnonzero(hold).tolist())
    for key in ("fit", "es", "score", "refit", "monitor"):
        if ids[key] & hold_ids:
            raise SystemExit(f"SPLIT_OVERLAP {key} hold")
    pool = int(plan["min_pool"])
    monitor = int(plan["min_monitor"])
    if len(parts["fit"]) < pool or len(parts["refit"]) < pool:
        raise SystemExit(f"ROW_DRIFT pool fit {len(parts['fit'])} refit {len(parts['refit'])}")
    for key in ("es", "score", "monitor"):
        if len(parts[key]) < monitor:
            raise SystemExit(f"ROW_DRIFT {key} {len(parts[key])}")
    hold_count = len(hold_ids)
    if hold_count < monitor:
        raise SystemExit(f"ROW_DRIFT hold {hold_count}")
    y = asset["y"][:, 0]
    for key, idx in parts.items():
        rows = asset["windows"][idx]
        if len(idx) == 0 or not np.isfinite(y[idx]).all() or not np.isfinite(rows).all():
            raise SystemExit("Y6_NONFINITE")
        if np.any(~np.any(rows != 0, axis=(1, 2))):
            raise SystemExit("ZERO_WINDOW")
    return parts, hold_count


def effective_config() -> dict:
    effective = json.loads(MODEL_CONFIG.read_text())
    effective["critic_regularization"] = {"kind": "none"}
    effective["architecture"] = dict(effective["architecture"])
    effective["architecture"]["core_dropout"] = 0
    return effective


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def prep_fit(model, head, windows, y_all, fit_idx, es_idx, plan: dict, out: Path, job: str, step3) -> dict:
    import torch

    batch = int(plan["batch"])
    lr0 = float(plan["head_lr"])
    wd = float(plan["weight_decay"])
    min_delta = float(plan["min_delta"])
    es_patience = int(plan["es_patience"])
    es_start = int(plan["es_start_epoch"])
    lr_grace = int(plan["reduce_lr_grace"])
    lr_patience = int(plan["reduce_lr_patience"])
    lr_factor = float(plan["reduce_lr_factor"])
    lr_floor = float(plan["lr_floor"])
    max_epochs = int(plan["max_epochs"])
    y_fit = y_all[fit_idx]
    mean = y_fit.mean(axis=0).astype(np.float64)
    std = np.where(y_fit.std(axis=0) < 1e-8, 1.0, y_fit.std(axis=0)).astype(np.float64)
    y_fit_z = ((y_fit - mean) / std).astype(np.float32)
    params = model.loss.actor_network_params
    scale = step3.pool_scale(model, params, windows, fit_idx)
    for _, param in model.loss.named_parameters():
        param.requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=lr0, weight_decay=wd)
    if len(opt.param_groups) != 1:
        raise SystemExit("OPT_GROUPS")
    log_path = out / "epochs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()
    best = np.inf
    best_epoch = 0
    wait = 0
    lr_wait = 0
    reductions = 0
    best_head = None
    best_train = None
    best_val_per = None
    lr = lr0
    rng = np.random.default_rng(20261123)
    y_es = y_all[es_idx]
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        head.train()
        total = 0.0
        seen = 0
        order = rng.permutation(len(fit_idx))
        for start in range(0, len(fit_idx), batch):
            take = order[start : start + batch]
            x = torch.from_numpy(windows[fit_idx[take]]).to("cuda")
            target = torch.from_numpy(y_fit_z[take]).to("cuda")
            opt.zero_grad(set_to_none=True)
            pred = head(step3.embed(model, params, x) / scale)
            loss = torch.mean(torch.abs(pred - target))
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(take)
            seen += len(take)
        train_price = float((total / seen) * float(np.mean(std)))
        pred_m = step3.predict(model, params, head, scale, windows, es_idx, batch)
        val_price, val_per = step3.price_mae(pred_m, y_es, mean, std)
        if val_price < best - min_delta:
            best = val_price
            best_epoch = epoch
            wait = 0
            lr_wait = 0
            best_train = train_price
            best_val_per = list(val_per)
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        else:
            if epoch >= es_start:
                wait += 1
            if epoch >= lr_grace:
                lr_wait += 1
            if epoch >= lr_grace and lr_wait >= lr_patience and lr * lr_factor >= lr_floor - 1e-15:
                lr = max(lr * lr_factor, lr_floor)
                reductions += 1
                lr_wait = 0
                for group in opt.param_groups:
                    group["lr"] = lr
        for group in opt.param_groups:
            group["lr"] = lr
        record = {
            "epoch": epoch,
            "train_mae": train_price,
            "train_mae_definition": "pooled z-space L1 times mean train-target std; not per horizon",
            "val_mae": val_price,
            "val_mae_definition": f"MAE of the 6h seasonal increment on {INNER}",
            "val_mae_per_horizon": {"6": val_per[0]},
            "lr": lr,
            "encoder_lr": 0.0,
            "early_stopping": {"wait": wait, "patience": es_patience, "started": epoch >= es_start, "best_epoch": best_epoch, "min_delta": min_delta},
            "reduce_lr": {"wait": lr_wait, "patience": lr_patience, "grace": lr_grace, "reductions": reductions, "factor": lr_factor, "floor": lr_floor},
            "job": job,
            "rows": {"train": int(len(fit_idx)), "validation": int(len(es_idx))},
            "validation_split": INNER,
            "unfrozen_parameters": 0,
            "holdout_2024": "not predicted",
        }
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        step3.write_status(out, record | {"state": "running"})
        print(
            f"{job} epoch {epoch} train {train_price:.6f} val {val_price:.6f} lr {lr:.3e} enc_lr 0.000e+00 es {wait}/{es_patience} split {INNER}",
            flush=True,
        )
        if epoch >= es_start and wait >= es_patience:
            break
    if best_head is None or best_val_per is None:
        raise RuntimeError("NO_CHAMPION")
    done = {
        "state": "job_done",
        "job": job,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "champion_train_mae": best_train,
        "champion_train_mae_definition": "pooled z-space L1 times mean train-target std at the champion epoch; not per horizon",
        "champion_val_mae": best,
        "champion_val_mae_per_horizon": {"6": best_val_per[0]},
        "val_mae_split": INNER,
        "lr": lr,
        "encoder_lr": 0.0,
        "early_stopping": {"wait": wait, "patience": es_patience, "best_epoch": best_epoch},
        "reduce_lr": {"reductions": reductions, "wait": lr_wait, "patience": lr_patience},
        "target_mean": mean.tolist(),
        "target_std": std.tolist(),
        "embedding_scale": scale,
        "train_rows": int(len(fit_idx)),
        "validation_rows": int(len(es_idx)),
        "unfrozen_parameters": 0,
        "holdout_2024": "not predicted",
        "encoder": "seed-7 fresh build, not updated; empty encoder bank",
    }
    torch.save({"head": best_head, "encoder": [], "lr": lr, "record": done}, out / "champion.pt")
    step3.write_status(out, done)
    print(f"JOB_DONE {job} champion_epoch {best_epoch} val {best:.6f}", flush=True)
    return done


def select_families(model, head, asset: dict, score_idx, bundle: dict, plan: dict, step3) -> dict:
    from feature_selector.search import TwoPassGreedy

    params = model.loss.actor_network_params
    scale = float(bundle["record"]["embedding_scale"])
    mean = np.asarray(bundle["record"]["target_mean"], dtype=np.float64)
    std = np.asarray(bundle["record"]["target_std"], dtype=np.float64)
    y = asset["y"][score_idx]
    naive = float(np.mean(np.abs(y[:, 0])))
    names = asset["names"]
    index = {name: i for i, name in enumerate(names)}
    base = asset["windows"][score_idx]

    def evaluate(columns):
        keep = set(columns)
        dropped = [index[name] for name in names if name not in keep]
        view = np.array(base, copy=True)
        if dropped:
            view[:, :, dropped] = 0.0
        pred_z = step3.predict_local(model, params, head, scale, view, int(plan["batch"]))
        if not np.isfinite(pred_z).all():
            return {"eligible": False, "score": None, "gap": None}
        mae = float(np.mean(np.abs(pred_z[:, 0] * std[0] + mean[0] - y[:, 0])))
        score = float(naive - mae)
        return {"eligible": True, "score": score, "gap": score, "mae": mae, "naive": naive}

    blocks = [list(group["columns"]) for group in asset["groups"]]
    dataset = {
        "schema": "feature_selector.dataset.v1",
        "scope": "development",
        "features": list(names),
        "groups": [{"name": group["name"], "columns": list(group["columns"]), "extractor": "conv"} for group in asset["groups"]],
        "blocks": blocks,
        "support_hash": digest(names),
        "scaler_hash": digest("option3-expanding-z-identity"),
        "representation": {"encoder": "DoubleTCNExtractor", "frozen": True},
        "splits": {
            "train": ["2016-01-01", "2023-01-01"],
            "selection": ["2023-01-01", "2023-07-01"],
            "test_start": "2023-07-01",
        },
        "constraints": {
            "agent_state": "none",
            "scaling": "fixed_train",
            "clipping": False,
            "fit_scope": "train_only",
            "test_access": False,
        },
    }
    result = TwoPassGreedy().select(
        dataset,
        evaluate,
        {"min_features": int(plan["min_features"]), "tolerance": float(plan["tolerance"]), "remove_on_tie": True},
    )
    if result.get("termination") != "TWO_PASSES_COMPLETE" or not result.get("selected"):
        raise SystemExit(f"SELECT_FAIL {result.get('termination')}")
    if int(result.get("evaluations", 99)) > 1 + 2 * len(blocks) or int(result.get("evaluation_bound", 0)) != 1 + 2 * len(blocks):
        raise SystemExit("SELECT_FAIL bound")
    return result


def whole_families(names: list[str], groups: list[dict], selected: list[str]) -> list[str]:
    chosen = set(selected)
    ordered = [name for name in names if name in chosen]
    if len(ordered) != len(chosen):
        raise SystemExit("SELECT_FAIL unknown")
    for group in groups:
        kept = [name for name in group["columns"] if name in chosen]
        if kept and kept != group["columns"]:
            raise SystemExit("SELECT_FAIL partial")
    if not ordered:
        raise SystemExit("SELECT_FAIL empty")
    return ordered


def slice_windows(windows: np.ndarray, names: list[str], selected: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(names)}
    return np.ascontiguousarray(windows[:, :, [index[name] for name in selected]])


def load_head(model, state):
    import torch
    from torch import nn

    head = nn.Linear(model.actor_net.encoder.features_dim, 1).to("cuda")
    head.load_state_dict(state)
    return head


def main() -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_phase2_step4 as step4
    step3 = step4.step3
    if not torch.cuda.is_available():
        raise SystemExit("CUDA_REQUIRED")
    plan = load_plan(Path(sys.argv[sys.argv.index("--plan") + 1]))
    out = Path(plan["out_dir"]).resolve()
    for finished in plan["finished_dirs"]:
        finished_path = Path(finished).resolve()
        if out == finished_path or str(out).startswith(str(finished_path) + "/"):
            raise SystemExit("REFUSING_FINISHED_DIR")
    if (out / "OPTION3_SELECT_DONE").exists():
        print("OPTION3_SELECT_DONE", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "DECLARED.json", {
        "state": "declared",
        "assets": plan["assets"],
        "horizon": 6,
        "holdout_2024": "one predict per asset after all three refits",
        "eurusd": "not retrained",
        "option4": "not opened",
    })
    effective = effective_config()
    sealed = {}
    for asset_name in plan["assets"]:
        folder = out / asset_name
        loaded = load_asset(out / f"{asset_name}.npz", plan)
        parts, hold_count = cut_indices(loaded, plan)
        print(
            f"ROWS {asset_name} fit {len(parts['fit'])} es {len(parts['es'])} score {len(parts['score'])} "
            f"refit {len(parts['refit'])} monitor {len(parts['monitor'])} hold {hold_count} columns {len(loaded['names'])}",
            flush=True,
        )
        recipe = make_recipe(asset_name, loaded["groups"], plan)
        recipe_path = folder / "recipe_full.json"
        if recipe_path.exists() and json.loads(recipe_path.read_text())["identity"] != recipe["identity"]:
            raise SystemExit("RECIPE_DRIFT")
        write_json(recipe_path, recipe)
        sealed[asset_name] = recipe
        prep_dir = folder / "prep"
        if not step3.job_done(prep_dir):
            model = step3.fresh_model(recipe, effective)
            head = step4.make_head("linear", model.actor_net.encoder.features_dim, HORIZON, 6.0)
            prep_fit(model, head, loaded["windows"], loaded["y"], parts["fit"], parts["es"], plan, prep_dir, f"{asset_name}_prep", step3)
            del model, head
            torch.cuda.empty_cache()
        bundle = torch.load(prep_dir / "champion.pt", map_location="cpu", weights_only=False)
        if bundle.get("encoder"):
            raise SystemExit("ENCODER_RESTORE prep")
        mask_path = folder / "mask.json"
        if mask_path.exists():
            result = json.loads(mask_path.read_text())
            if result.get("termination") != "TWO_PASSES_COMPLETE" or not result.get("selected"):
                raise SystemExit("SELECT_FAIL stored")
        else:
            model = step3.fresh_model(recipe, effective)
            head = load_head(model, bundle["head"])
            result = select_families(model, head, loaded, parts["score"], bundle, plan, step3)
            write_json(mask_path, result)
            print(
                f"SELECT {asset_name} TWO_PASSES_COMPLETE kept {len(result['selected'])} of {len(loaded['names'])} evals {result['evaluations']}",
                flush=True,
            )
            del model, head
            torch.cuda.empty_cache()
        ordered = whole_families(loaded["names"], loaded["groups"], result["selected"])
        selected_recipe = subset_recipe(recipe, ordered)
        if selected_recipe["identity"] in FORBIDDEN:
            raise SystemExit("RECIPE_FORBIDDEN")
        selected_path = folder / "recipe_selected.json"
        if selected_path.exists() and json.loads(selected_path.read_text())["identity"] != selected_recipe["identity"]:
            raise SystemExit("RECIPE_DRIFT")
        write_json(selected_path, selected_recipe)
        refit_dir = folder / "refit"
        if not step3.job_done(refit_dir):
            model = step3.fresh_model(selected_recipe, effective)
            trainable = step4.encoder_trainable(model, "full_encoder")
            head = step4.make_head("linear", model.actor_net.encoder.features_dim, HORIZON, 6.0)
            windows = slice_windows(loaded["windows"], loaded["names"], ordered)
            done = step4.train_cell(
                model, head, trainable, windows, loaded["y"], parts["refit"], parts["monitor"],
                plan, refit_dir, f"{asset_name}_refit", HORIZON, float(plan["refit_encoder_lr"]), MONITOR,
            )
            done["declared_encoder_lr"] = float(plan["refit_encoder_lr"])
            done["declared_head_lr"] = float(plan["head_lr"])
            step3.write_status(refit_dir, done)
            del model, head
            torch.cuda.empty_cache()
        del loaded
    for asset_name in plan["assets"]:
        if not step3.job_done(out / asset_name / "refit"):
            raise SystemExit("NO_CHAMPION")
    for asset_name in plan["assets"]:
        folder = out / asset_name
        hold_path = folder / "holdout_2024.json"
        if hold_path.exists():
            print(f"HOLDOUT_2024 {asset_name} already written", flush=True)
            continue
        loaded = load_asset(folder.parent / f"{asset_name}.npz", plan)
        hold_idx = np.flatnonzero(loaded["valid"] & (loaded["ts"] >= ns(plan["holdout_from"])))
        rows = loaded["windows"][hold_idx]
        if len(hold_idx) < int(plan["min_monitor"]) or not np.isfinite(loaded["y"][hold_idx]).all() or not np.isfinite(rows).all():
            raise SystemExit("Y6_NONFINITE")
        if np.any(~np.any(rows != 0, axis=(1, 2))):
            raise SystemExit("ZERO_WINDOW")
        recipe = json.loads((folder / "recipe_selected.json").read_text())
        ordered = recipe["list"]["columns"]
        bundle = torch.load(folder / "refit" / "champion.pt", map_location="cpu", weights_only=False)
        model = step3.fresh_model(recipe, effective)
        head = load_head(model, bundle["head"])
        step4.restore_encoder(model, bundle["encoder"])
        record = bundle["record"]
        windows = slice_windows(loaded["windows"], loaded["names"], ordered)
        measured = step4.predict_holdout(
            model, model.loss.actor_network_params, head, float(record["embedding_scale"]),
            windows, hold_idx, loaded["y"][hold_idx],
            np.asarray(record["target_mean"], dtype=np.float64),
            np.asarray(record["target_std"], dtype=np.float64),
            int(plan["batch"]),
        )
        if not np.isfinite(measured["mae"]) or not np.isfinite(measured["naive"]).all():
            raise SystemExit("Y6_NONFINITE")
        write_json(hold_path, {
            "asset": asset_name,
            "horizon": 6,
            "definition": "MAE of the seasonal increment in price units. The naive is a zero increment, seasonal-level persistence.",
            "split": "2024 holdout, one predict after the three refits",
            "rows": measured["rows"],
            "mae": measured["mae"],
            "naive": measured["naive"][0],
            "champion_epoch": record["best_epoch"],
            "validation_split": record.get("val_mae_split", MONITOR),
            "validation_mae": record["champion_val_mae"],
            "validation_rows": record["validation_rows"],
            "train_rows": record["train_rows"],
            "train_mae": record["champion_train_mae"],
            "declared_encoder_lr": float(plan["refit_encoder_lr"]),
            "declared_head_lr": float(plan["head_lr"]),
            "encoder_lr_final": record["encoder_lr"],
            "head_lr_final": record["lr"],
            "unfrozen_parameters": record["unfrozen_parameters"],
        })
        print(f"HOLDOUT_2024 {asset_name} mae {measured['mae']:.8f} naive {measured['naive'][0]:.8f} rows {measured['rows']}", flush=True)
        del model, head, loaded
        torch.cuda.empty_cache()
    (out / "OPTION3_SELECT_DONE").write_text("one 2024 predict per admitted pair\n")
    print("OPTION3_SELECT_DONE", flush=True)


if __name__ == "__main__":
    main()
