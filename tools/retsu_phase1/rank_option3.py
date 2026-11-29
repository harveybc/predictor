#!/usr/bin/env python3
"""Rank the G10 hourly closes. Reads OPTION3_PLAN.md. Does not train."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/var/tmp/sac399-series/runtime")
from app.causal_stl_inputs import fit_history  # noqa: E402


def load_plan(path: Path) -> dict:
    text = path.read_text()
    marker = "```option3\n"
    start = text.index(marker) + len(marker)
    plan = json.loads(text[start : text.index("\n```", start)])
    if plan.get("schema") != "retsu_option3.v1":
        raise SystemExit("PLAN_SCHEMA")
    if plan.get("reference") != "eurusd":
        raise SystemExit("PLAN_REFERENCE")
    if plan.get("assets") != [
        "audusd", "eurgbp", "eurjpy", "eurusd", "gbpjpy", "gbpusd", "nzdusd", "usdcad", "usdchf", "usdjpy"
    ]:
        raise SystemExit("PLAN_ASSETS")
    stl = plan.get("stl") or {}
    if stl.get("period") != 48 or stl.get("seasonal") != 13 or stl.get("robust") is not False or stl.get("history") != 384:
        raise SystemExit("PLAN_STL")
    if plan.get("origins") != 16 or plan.get("train_end") != "2023-07-01T00:00:00Z":
        raise SystemExit("PLAN_TRAIN")
    return plan


def in_session(available: np.ndarray) -> np.ndarray:
    days = available.astype("datetime64[D]").astype(np.int64)
    weekday = (days + 3) % 7
    hour = ((available - available.astype("datetime64[D]")) / np.timedelta64(1, "h")).astype(np.int64)
    tuesday = (weekday == 1) & (hour >= 9) & (hour <= 23)
    wednesday = (weekday == 2) & (hour >= 0) & (hour <= 23)
    thursday = (weekday == 3) & (hour >= 0) & (hour <= 23)
    friday = (weekday == 4) & (hour >= 0) & (hour <= 9)
    return tuesday | wednesday | thursday | friday


def session_close(path: Path, start: np.datetime64, end: np.datetime64) -> np.ndarray:
    frame = pq.read_table(path, columns=["datetime", "close"]).to_pandas()
    bar = frame["datetime"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    available = bar + np.timedelta64(1, "h")
    close = frame["close"].to_numpy(np.float64)
    order = np.argsort(available)
    available = available[order]
    close = close[order]
    keep = in_session(available) & (available >= start) & (available < end) & np.isfinite(close) & (close > 0)
    available = available[keep]
    close = close[keep]
    if len(available) and np.any(available[1:] <= available[:-1]):
        raise SystemExit(f"TIME_ORDER {path.parent.name}")
    return close


def score_series(close: np.ndarray, plan: dict) -> dict:
    config = dict(plan["stl"])
    history = int(config["history"])
    horizon = int(plan["forecast_horizon_bars"])
    origins_n = int(plan["origins"])
    finite = np.isfinite(close)
    invalid = np.r_[0, np.cumsum(~finite)]
    eligible = [
        t
        for t in range(history - 1, len(close) - horizon)
        if invalid[t + horizon + 1] == invalid[t - history + 1]
    ]
    if len(eligible) < origins_n:
        raise SystemExit(f"RANK_SHORT {len(close)} {len(eligible)}")
    origins = np.array(eligible)[np.linspace(0, len(eligible) - 1, origins_n, dtype=int)]
    seasonal_values = []
    trend_values = []
    noise_values = []
    for origin in origins:
        window = close[origin - history + 1 : origin + 1]
        fit = fit_history(window, config)
        seasonal = np.asarray(fit.seasonal, dtype=np.float64)
        trend = np.asarray(fit.trend, dtype=np.float64)
        resid = np.asarray(fit.resid, dtype=np.float64)

        def strength(component: np.ndarray) -> float:
            den = float(np.var(component + resid))
            if den <= 0:
                return 0.0
            return max(0.0, 1.0 - float(np.var(resid)) / den)

        den = float(np.var(seasonal + trend + resid))
        noise = float(np.var(resid)) / den if den > 0 else 1.0
        seasonal_values.append(strength(seasonal))
        trend_values.append(strength(trend))
        noise_values.append(noise)
    return {
        "train_rows": int(len(close)),
        "origins": int(len(origins)),
        "seasonal_strength": float(np.mean(seasonal_values)),
        "trend_strength": float(np.mean(trend_values)),
        "noise_share": float(np.mean(noise_values)),
    }


def main() -> None:
    plan = load_plan(Path(sys.argv[sys.argv.index("--plan") + 1]))
    tuesday = np.datetime64("2016-01-05", "D").astype(np.int64)
    if (int(tuesday) + 3) % 7 != 1:
        raise SystemExit("WEEKDAY")
    start = np.datetime64(plan["train_start"].replace("Z", ""))
    end = np.datetime64(plan["train_end"].replace("Z", ""))
    lake = Path(plan["lake"])
    rows = []
    for name in plan["assets"]:
        close = session_close(lake / name / f"{plan['timeframe']}.parquet", start, end)
        item = score_series(close, plan)
        item["asset"] = name
        rows.append(item)
        print(
            f"RANK {name} rows {item['train_rows']} seasonal {item['seasonal_strength']:.6f} "
            f"trend {item['trend_strength']:.6f} noise {item['noise_share']:.6f}",
            flush=True,
        )
    reference = next(item for item in rows if item["asset"] == plan["reference"])
    delta = float(plan["min_delta"])
    for item in rows:
        item["admitted"] = item["asset"] != plan["reference"] and (
            item["seasonal_strength"] + delta >= reference["seasonal_strength"]
            and item["noise_share"] <= reference["noise_share"] + delta
        )
    rows.sort(key=lambda item: (-item["seasonal_strength"], item["noise_share"], -item["trend_strength"], item["asset"]))
    admitted = [item["asset"] for item in rows if item["admitted"]]
    print("ADMITTED " + (" ".join(admitted) if admitted else "NONE"), flush=True)
    print("OPTION3_RANK_DONE", flush=True)
    out = {
        "schema": plan["schema"],
        "reference": reference,
        "admitted": admitted,
        "ranked": rows,
        "holdout_2024": "not used",
    }
    destination = Path(sys.argv[sys.argv.index("--out") + 1])
    destination.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
