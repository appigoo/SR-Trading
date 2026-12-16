import numpy as np
import pandas as pd

REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]

def prepare_bars(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"date": "timestamp", "datetime": "timestamp", "time": "timestamp", "vol": "volume"}
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("缺少欄位：" + ", ".join(missing))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("timestamp 有無法解析的日期時間。")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise ValueError("OHLCV 欄位包含空值或非數字。")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("價格必須大於零。")
    if (df["volume"] < 0).any():
        raise ValueError("成交量不可為負數。")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("high 不可低於 open/close/low。")
    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("low 不可高於 open/close/high。")
    df = df.sort_values("timestamp")
    duplicate_count = int(df["timestamp"].duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(f"timestamp 有 {duplicate_count} 筆重複紀錄；拒絕靜默刪除。")
    df = df.set_index("timestamp")
    if len(df) < 2:
        raise ValueError("至少需要兩根 K 線。")
    return df[["open", "high", "low", "close", "volume"]].astype(float)

def add_levels(frame, lookback):
    x = frame.copy()
    x["support"] = x["low"].rolling(lookback, min_periods=lookback).min().shift(1)
    x["resistance"] = x["high"].rolling(lookback, min_periods=lookback).max().shift(1)
    return x

def build_timeframe_view(bars, timeframe, lookback):
    # The Yahoo version passes native Yahoo interval bars, so no resampling is needed.
    return add_levels(bars, lookback)

def atr(frame, period):
    prev_close = frame["close"].shift(1)
    tr = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - prev_close).abs(),
        (frame["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()

def make_signals(bars, lookback, tolerance, atr_period, rr, strategy):
    x = add_levels(bars, lookback)
    x["atr"] = atr(x, atr_period)
    x["prev_close"] = x["close"].shift(1)
    valid = x[["support", "resistance", "atr"]].notna().all(axis=1)
    near_support = x["low"] <= x["support"] * (1 + tolerance)
    support_holds = x["close"] > x["support"]
    bullish = x["close"] > x["open"]
    near_resistance = x["high"] >= x["resistance"] * (1 - tolerance)
    resistance_holds = x["close"] < x["resistance"]
    bearish = x["close"] < x["open"]
    bounce_long = valid & near_support & support_holds & bullish
    reject_short = valid & near_resistance & resistance_holds & bearish
    breakout_long = valid & (x["close"] > x["resistance"]) & (x["prev_close"] <= x["resistance"])
    breakout_short = valid & (x["close"] < x["support"]) & (x["prev_close"] >= x["support"])
    if strategy == "bounce":
        long_sig, short_sig = bounce_long, reject_short
    elif strategy == "breakout":
        long_sig, short_sig = breakout_long, breakout_short
    else:
        long_sig, short_sig = bounce_long | breakout_long, reject_short | breakout_short
    x["signal"] = np.select([long_sig, short_sig], [1, -1], default=0)
    x["setup"] = np.select(
        [bounce_long, reject_short, breakout_long, breakout_short],
        ["support_bounce", "resistance_rejection", "upside_breakout", "downside_breakout"],
        default=""
    )
    return x

def backtest(bars, lookback, tolerance, atr_period, rr, strategy, initial_capital,
             risk_fraction, fee_bps, slippage_bps, max_notional_fraction):
    x = make_signals(bars, lookback, tolerance, atr_period, rr, strategy)
    cash = float(initial_capital)
    equity_points, trades = [], []
    position = None
    fee_rate, slip = fee_bps / 10000.0, slippage_bps / 10000.0

    for i in range(len(x)):
        row, ts = x.iloc[i], x.index[i]
        if position is not None:
            d = position["direction"]
            stop_hit = row["low"] <= position["stop"] if d == 1 else row["high"] >= position["stop"]
            target_hit = row["high"] >= position["target"] if d == 1 else row["low"] <= position["target"]
            exit_price, reason = None, None
            if stop_hit:
                # Model adverse stop gaps at the bar open, not at the unavailable stop price.
                if d == 1 and float(row["open"]) < position["stop"]:
                    exit_price = float(row["open"])
                elif d == -1 and float(row["open"]) > position["stop"]:
                    exit_price = float(row["open"])
                else:
                    exit_price = position["stop"]
                reason = "stop"
            elif target_hit:
                # A favourable gap can receive the opening price; otherwise use the limit target.
                if d == 1 and float(row["open"]) > position["target"]:
                    exit_price = float(row["open"])
                elif d == -1 and float(row["open"]) < position["target"]:
                    exit_price = float(row["open"])
                else:
                    exit_price = position["target"]
                reason = "target"
            elif i == len(x) - 1:
                exit_price, reason = row["close"], "end_of_data"
            if exit_price is not None:
                fill_exit = exit_price * (1 - slip if d == 1 else 1 + slip)
                gross = d * (fill_exit - position["entry_fill"]) * position["qty"]
                exit_fee = abs(fill_exit * position["qty"]) * fee_rate
                net = gross - position["entry_fee"] - exit_fee
                cash += gross - exit_fee
                trades.append({
                    "entry_time": position["entry_time"], "exit_time": ts,
                    "side": "LONG" if d == 1 else "SHORT", "setup": position["setup"],
                    "entry_price": round(position["entry_fill"], 4), "exit_price": round(fill_exit, 4),
                    "stop": round(position["stop"], 4), "target": round(position["target"], 4),
                    "shares": position["qty"], "gross_pnl": round(gross, 2),
                    "fees": round(position["entry_fee"] + exit_fee, 2),
                    "net_pnl": round(net, 2), "exit_reason": reason
                })
                position = None

        # Avoid opening a position on the final bar: there is no next bar to execute it.
        if position is None and i < len(x) - 1 and i > 0:
            sig = int(x["signal"].iloc[i - 1]) if pd.notna(x["signal"].iloc[i - 1]) else 0
            if sig:
                srow = x.iloc[i - 1]
                d, entry_raw = sig, float(row["open"])
                entry_fill = entry_raw * (1 + slip if d == 1 else 1 - slip)
                a, sup, res = float(srow["atr"]), float(srow["support"]), float(srow["resistance"])
                if d == 1:
                    stop = min(sup - .25*a, entry_raw - .25*a) if srow["setup"] == "support_bounce" else entry_raw - a
                    target = res if srow["setup"] == "support_bounce" and res > entry_raw else entry_raw + rr*(entry_raw-stop)
                else:
                    stop = max(res + .25*a, entry_raw + .25*a) if srow["setup"] == "resistance_rejection" else entry_raw + a
                    target = sup if srow["setup"] == "resistance_rejection" and sup < entry_raw else entry_raw - rr*(stop-entry_raw)
                risk_per_share = abs(entry_raw - stop)
                if risk_per_share <= 0 or not np.isfinite(risk_per_share):
                    continue
                risk_dollars = max(cash, 0) * risk_fraction
                qty_risk = int(risk_dollars / risk_per_share)
                qty_cap = int(max(cash, 0) * max_notional_fraction / entry_raw)
                qty = max(0, min(qty_risk, qty_cap))
                if qty:
                    entry_fee = abs(entry_fill * qty) * fee_rate
                    cash -= entry_fee
                    position = {"direction": d, "entry_time": x.index[i], "entry_fill": entry_fill,
                                "stop": float(stop), "target": float(target), "qty": qty,
                                "entry_fee": entry_fee, "setup": str(srow["setup"])}
        unrealized = 0.0
        if position is not None:
            unrealized = position["direction"] * (float(row["close"]) - position["entry_fill"]) * position["qty"]
        equity_points.append({"time": ts, "equity": cash + unrealized})

    td, eq = pd.DataFrame(trades), pd.DataFrame(equity_points)
    if len(td):
        wins = td.loc[td.net_pnl > 0, "net_pnl"].sum()
        losses = -td.loc[td.net_pnl < 0, "net_pnl"].sum()
        pf = wins / losses if losses > 0 else np.inf
        wr, net = (td.net_pnl > 0).mean()*100, td.net_pnl.sum()
    else:
        pf, wr, net = np.nan, 0.0, 0.0
    peak = eq["equity"].cummax()
    dd = (eq["equity"] / peak - 1)*100
    max_dd = abs(float(dd.min())) if len(dd) else 0.0
    return {"trades": td, "equity": eq, "win_rate": wr, "net_pnl": net,
            "profit_factor": pf, "max_drawdown": max_dd}
