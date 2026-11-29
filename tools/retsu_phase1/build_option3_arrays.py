#!/usr/bin/env python3
"""Build session windows and the 6h seasonal increment. Does not train."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/var/tmp/sac399-series/runtime")
from app.causal_stl_inputs import endpoint_series  # noqa: E402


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
    return plan


def in_session(available: np.ndarray) -> np.ndarray:
    days = available.astype("datetime64[D]").astype(np.int64)
    weekday = (days + 3) % 7
    hour = ((available - available.astype("datetime64[D]")) / np.timedelta64(1, "h")).astype(np.int64)
    tuesday = (weekday == 1) & (hour >= 9) & (hour <= 23)
    wednesday = (weekday == 2)
    thursday = (weekday == 3)
    friday = (weekday == 4) & (hour <= 9)
    return tuesday | wednesday | thursday | friday


def expanding_z(values: np.ndarray, min_count: int) -> np.ndarray:
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    count = np.cumsum(finite, axis=0)
    total = np.cumsum(filled, axis=0)
    squares = np.cumsum(filled * filled, axis=0)
    past_n = np.vstack([np.zeros((1, values.shape[1])), count[:-1]])
    past_sum = np.vstack([np.zeros((1, values.shape[1])), total[:-1]])
    past_sq = np.vstack([np.zeros((1, values.shape[1])), squares[:-1]])
    mean = np.divide(past_sum, past_n, out=np.zeros_like(past_sum), where=past_n > 0)
    var = np.divide(past_sq, past_n, out=np.zeros_like(past_sq), where=past_n > 0) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(std < 1e-12, 1.0, std)
    z = np.full(values.shape, np.nan, np.float32)
    ok = finite & (past_n >= min_count)
    z[ok] = ((values[ok] - mean[ok]) / std[ok]).astype(np.float32)
    return z


def hours_of(stamps: np.ndarray) -> np.ndarray:
    return stamps.astype("datetime64[h]").astype(np.int64)


def build_asset(plan: dict, asset: str, out: Path) -> None:
    root = Path(plan["lake_root"])
    start = np.datetime64(plan["series_start"].replace("Z", ""))
    end = np.datetime64(plan["series_end"].replace("Z", ""))
    close_frame = pq.read_table(root / "market_data/forex/g10" / asset / "1h.parquet", columns=["datetime", "close"]).to_pandas()
    bar = close_frame["datetime"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    close = close_frame["close"].to_numpy(np.float64)
    order = np.argsort(bar)
    bar = bar[order]
    close = close[order]
    columns = []
    names = []
    families = []
    for family in plan["families"]:
        frame = pq.read_table(root / "features/trading_asset_features" / asset / "1h" / f"{family}.parquet").to_pandas()
        stamp = frame["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        if len(stamp) != len(bar) or not np.array_equal(stamp, bar):
            raise SystemExit(f"TIME_ALIGN {asset} {family}")
        for column in frame.columns:
            if column == "timestamp":
                continue
            columns.append(frame[column].to_numpy(np.float64)[order])
            names.append(f"{family}.{column}")
            families.append(family)
    raw = np.column_stack(columns)
    available = bar + np.timedelta64(1, "h")
    keep = in_session(available) & (available >= start) & (available < end) & np.isfinite(close) & (close > 0)
    available = available[keep]
    close = close[keep]
    raw = raw[keep]
    if len(available) < 2 or np.any(available[1:] <= available[:-1]):
        raise SystemExit(f"TIME_ORDER {asset}")
    seasonal = endpoint_series(close, dict(plan["stl"]))
    clock = hours_of(available)
    horizon = int(plan["horizon"])
    y = np.full(len(close), np.nan, np.float32)
    gap = clock[horizon:] - clock[:-horizon]
    increment = seasonal[horizon:] - seasonal[:-horizon]
    good = (gap == horizon) & np.isfinite(increment)
    y[np.flatnonzero(good)] = increment[good].astype(np.float32)
    z = expanding_z(raw, int(plan["expanding_z_min_count"]))
    observations = int(plan["window_observations"])
    stride = int(plan["window_stride"])
    slots = np.arange(len(z))[:, None] - stride * np.arange(observations - 1, -1, -1)
    inside = slots[:, 0] >= 0
    safe = np.clip(slots, 0, len(z) - 1)
    slot_hours = clock[safe]
    clock_ok = inside & np.all(np.diff(slot_hours, axis=1) == stride, axis=1)
    windows = z[safe].astype(np.float32)
    finite = np.isfinite(windows).all(axis=(1, 2))
    nonzero = np.any(windows != 0, axis=(1, 2))
    valid = clock_ok & finite & nonzero & np.isfinite(y)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"{asset}.npz",
        ts=available.astype("datetime64[ns]").astype(np.int64),
        windows=windows,
        y=y,
        valid=valid,
        names=np.array(names),
        families=np.array(families),
    )
    counts = {}
    stamps = available
    cuts = {
        "prep_fit": stamps < np.datetime64(plan["prep_fit_before"].replace("Z", "")),
        "prep_es": (stamps >= np.datetime64(plan["prep_es_from"].replace("Z", ""))) & (stamps < np.datetime64(plan["prep_es_until"].replace("Z", ""))),
        "score": (stamps >= np.datetime64(plan["score_from"].replace("Z", ""))) & (stamps < np.datetime64(plan["score_until"].replace("Z", ""))),
        "refit": stamps < np.datetime64(plan["monitor_from"].replace("Z", "")),
        "monitor": (stamps >= np.datetime64(plan["monitor_from"].replace("Z", ""))) & (stamps < np.datetime64(plan["monitor_until"].replace("Z", ""))),
        "hold": stamps >= np.datetime64(plan["holdout_from"].replace("Z", "")),
    }
    for key, mask in cuts.items():
        counts[key] = int(np.count_nonzero(mask & valid))
    print(f"ROWS {asset} " + " ".join(f"{key} {counts[key]}" for key in counts) + f" columns {len(names)}", flush=True)


def main() -> None:
    plan = load_plan(Path(sys.argv[sys.argv.index("--plan") + 1]))
    tuesday = int(np.datetime64("2016-01-05", "D").astype(np.int64))
    if (tuesday + 3) % 7 != 1:
        raise SystemExit("WEEKDAY")
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    for asset in plan["assets"]:
        if (out / f"{asset}.npz").exists():
            print(f"ROWS {asset} already built", flush=True)
            continue
        build_asset(plan, asset, out)
    print("ARRAYS_DONE", flush=True)


if __name__ == "__main__":
    main()
