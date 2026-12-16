import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import yfinance as yf

from engine import prepare_bars, build_timeframe_view, backtest

st.set_page_config(page_title="SR Trading Intelligence — Yahoo", page_icon="📈", layout="wide")
st.title("SR Trading Intelligence V1.2 QA")
st.caption("Yahoo Finance data | 1m · 5m · 15m · 30m | Research & Paper Backtesting")

with st.sidebar:
    st.header("市場設定")
    symbol = st.text_input("股票代號", "TSLA").upper().strip()
    history_choice = st.selectbox("5m / 15m / 30m 歷史範圍", ["5d", "1mo", "60 calendar days"], index=1)
    prepost = st.checkbox("包含盤前及盤後數據", value=False)
    st.caption("1m 會獨立下載最近 5 個交易日左右；Yahoo 對 1m 歷史有更嚴格限制。")
    st.divider()
    st.header("策略設定")
    lookback = st.slider("支撐阻力回看 K 線數", 5, 100, 20)
    tolerance = st.slider("接近支撐／阻力容許距離 (%)", 0.05, 1.00, 0.20, 0.05) / 100
    atr_period = st.slider("ATR 週期", 5, 30, 14)
    rr = st.slider("突破交易目標風險回報", 1.0, 4.0, 2.0, 0.25)
    strategy_label = st.selectbox("策略", ["反彈／回落 + 突破", "只做反彈／回落", "只做突破"])
    st.divider()
    st.header("回測風險設定")
    capital = st.number_input("初始資金（USD）", min_value=100.0, value=10000.0, step=500.0)
    risk_pct = st.number_input("每筆風險（% 資金）", min_value=0.05, max_value=2.0, value=0.5, step=0.05) / 100
    fee_bps = st.number_input("每邊佣金／費用（bps）", min_value=0.0, value=0.5, step=0.1)
    slippage_bps = st.number_input("每邊滑點（bps）", min_value=0.0, value=2.0, step=0.5)
    max_notional_pct = st.number_input("最大持倉名義價值（資金百分比）", min_value=10, max_value=1000, value=100, step=10) / 100

@st.cache_data(ttl=300, show_spinner=False)
def fetch_yahoo(ticker: str, interval: str, period_choice: str, include_prepost: bool):
    if interval == "1m":
        # Yahoo's 1-minute history is much more restricted than other intraday intervals.
        period = "5d"
    else:
        if period_choice == "5d":
            period = "5d"
        elif period_choice == "1mo":
            period = "1mo"
        else:
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=59)
            df = yf.download(
                ticker, start=start, end=end, interval=interval,
                prepost=include_prepost, auto_adjust=False,
                actions=False, progress=False, threads=False,
                multi_level_index=False, timeout=20
            )
            return df
    return yf.download(
        ticker, period=period, interval=interval,
        prepost=include_prepost, auto_adjust=False,
        actions=False, progress=False, threads=False,
        multi_level_index=False, timeout=20
    )

def normalize_yahoo(df, interval):
    if df is None or df.empty:
        raise ValueError("Yahoo Finance 沒有返回資料。請縮短日期範圍、檢查股票代號或稍後重試。")
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    out.index.name = "timestamp"
    out = out.reset_index()
    if "datetime" in out.columns and "timestamp" not in out.columns:
        out = out.rename(columns={"datetime": "timestamp"})
    if "date" in out.columns and "timestamp" not in out.columns:
        out = out.rename(columns={"date": "timestamp"})

    parsed = pd.to_datetime(out["timestamp"], errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{interval} timestamp 有無法解析的值。")
    if getattr(parsed.dt, "tz", None) is None:
        raise ValueError(f"{interval} Yahoo timestamp 沒有時區資訊；拒絕自行假設為美東時間。")

    delta_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30}[interval]
    aligned = (parsed.dt.second.eq(0) & parsed.dt.microsecond.eq(0) &
               parsed.dt.nanosecond.eq(0) & (parsed.dt.minute % delta_minutes).eq(0))
    misaligned = int((~aligned).sum())
    misaligned_examples = parsed.loc[~aligned].astype(str).head(3).tolist()
    # Drop only malformed rows; retain valid bars and expose the exclusion count.
    out = out.loc[aligned].copy()
    if len(out) < 2:
        raise ValueError(f"{interval} 可用 timestamp 少於兩根；無法安全分析。異常例子：{misaligned_examples}")

    bars = prepare_bars(out)
    idx = bars.index
    interval_delta = pd.Timedelta(minutes=delta_minutes)
    now_utc = pd.Timestamp.now(tz="UTC")
    # Yahoo intraday timestamps are treated as bar-start labels; retain a publication buffer.
    cutoff = now_utc - pd.Timedelta(seconds=60)
    complete_mask = (idx.tz_convert("UTC") + interval_delta) <= cutoff
    removed_incomplete = int((~complete_mask).sum())
    bars = bars.loc[complete_mask]
    if len(bars) < 2:
        raise ValueError(f"{interval} 完成 K 線不足；可能是盤中尚未形成足夠資料。")

    gaps = bars.index.to_series().diff().dropna()
    gap_count = int((gaps > interval_delta * 1.5).sum())
    quality = {
        "週期": interval, "有效 K 線": len(bars), "時區": str(bars.index.tz),
        "首根時間": str(bars.index.min()), "最後完成 K 線起點": str(bars.index.max()),
        "排除未完成／緩衝 K 線": removed_incomplete,
        "排除未對齊 timestamp": misaligned,
        "大於單一週期的時間間隔": gap_count,
        "時間戳檢查": "有異常列已排除" if misaligned else "通過（有時區、週期對齊）",
    }
    return bars, removed_incomplete, quality

with st.spinner(f"正在從 Yahoo Finance 下載 {symbol} 數據…"):
    try:
        data, incomplete_removed, quality_rows = {}, {}, []
        for interval in ["1m", "5m", "15m", "30m"]:
            raw = fetch_yahoo(symbol, interval, history_choice, prepost)
            data[interval], incomplete_removed[interval], quality = normalize_yahoo(raw, interval)
            quality_rows.append(quality)
    except Exception as exc:
        st.error(f"下載或整理 Yahoo Finance 數據失敗：{exc}")
        st.info("可稍後重試；Yahoo Finance 是非保證可用的免費數據來源，亦可能限流。")
        st.stop()

one_min = data["1m"]
st.subheader(f"{symbol}｜Yahoo Finance 數據狀態")
cols = st.columns(4)
for col, tf in zip(cols, ["1m", "5m", "15m", "30m"]):
    df = data[tf]
    with col:
        st.metric(f"{tf} K 線數", f"{len(df):,}")
        st.caption(f"{df.index.min()} 至")
        st.caption(f"最後完成 K 線：{df.index.max()}")
        st.caption(f"排除未完成 K 線：{incomplete_removed[tf]} 根")

st.warning("Yahoo Finance 免費數據可能延遲、缺漏或受限流影響。請勿將本頁顯示視為可成交報價；本版本只作研究及模擬，不會自動下單。")

st.subheader("資料品質報告")
st.dataframe(pd.DataFrame(quality_rows), use_container_width=True, hide_index=True)
st.caption("程式按 Yahoo intraday timestamp 為 K 線起點處理；若回傳時間戳無時區或未按週期對齊，會停止該批數據，而不是猜測修正。")

st.subheader("四個週期支撐／阻力")
tf_cols = st.columns(4)
tf_map = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min"}
for col, tf in zip(tf_cols, ["1m", "5m", "15m", "30m"]):
    view = build_timeframe_view(data[tf], "1min", lookback)
    valid = view.dropna(subset=["support", "resistance"])
    with col:
        st.markdown(f"**{tf}**")
        if valid.empty:
            st.write("資料不足")
        else:
            last = valid.iloc[-1]
            st.metric("最新收市價", f"${last.close:,.2f}")
            st.write(f"支撐：**${last.support:,.2f}**")
            st.write(f"阻力：**${last.resistance:,.2f}**")
            st.caption(str(last.name))

st.divider()
st.subheader("1分鐘歷史模擬回測")
st.caption("訊號在 1m K 線收市後確認，最早於下一根 1m K 線開市價模擬入場。")
strategy_map = {
    "反彈／回落 + 突破": "both",
    "只做反彈／回落": "bounce",
    "只做突破": "breakout"
}
result = backtest(
    bars=one_min, lookback=lookback, tolerance=tolerance, atr_period=atr_period,
    rr=rr, strategy=strategy_map[strategy_label], initial_capital=capital,
    risk_fraction=risk_pct, fee_bps=fee_bps, slippage_bps=slippage_bps,
    max_notional_fraction=max_notional_pct
)
trades, equity = result["trades"], result["equity"]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("交易筆數", f"{len(trades)}")
m2.metric("勝率", f"{result['win_rate']:.1f}%" if len(trades) else "—")
m3.metric("淨損益", f"${result['net_pnl']:,.2f}")
m4.metric("Profit Factor", f"{result['profit_factor']:.2f}" if np.isfinite(result["profit_factor"]) else "∞" if len(trades) else "—")
m5.metric("最大回撤", f"{result['max_drawdown']:.2f}%")

if len(trades):
    st.line_chart(equity.set_index("time")["equity"])
    st.dataframe(trades, use_container_width=True, hide_index=True)
    st.download_button("下載交易紀錄 CSV", trades.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{symbol}_yahoo_sr_trades.csv", mime="text/csv")
else:
    st.info("目前參數及 Yahoo 1m 數據下沒有符合條件的交易。不要為增加交易數量而任意放寬規則。")

st.divider()
st.subheader("數據及方法限制")
st.markdown("""
- 數據來源：Yahoo Finance，透過 yfinance 下載。
- 1m、5m、15m、30m 分別從 Yahoo 下載，不把 1m 缺失歷史偽裝成較長週期歷史。
- Yahoo/yfinance 文件指出日內數據受最近 60 日限制；1m 實際通常更短，約最近 7 日。30m 由 Yahoo 端以 15m 資料重採樣。 
- 支撐／阻力使用之前已完成的 K 線計算，當前 K 線不參與自身水平計算。
- 按 Yahoo/yfinance intraday timestamp 為 K 線起點處理，完成時間 = timestamp + interval，再以 UTC 現在時間減 60 秒作緩衝。
- 不會把無時區 timestamp 自動假設為美東時間；不符合週期起點對齊的 timestamp 會拒絕進入訊號計算。
- 資料品質報告列出有效 K 線、時區、最後完成 K 線、排除數量及異常時間間隔。
- 本回測只使用 1m 數據，故回測期間受 1m 可用範圍限制。
- 目前 5m/15m/30m 用於可視化支撐阻力，尚未把它們強制加入入場條件；是否有幫助必須做對照測試。
- Yahoo 免費數據並非交易所直接行情，可能延遲、修訂、缺漏或限流；回測結果不等於實際成交結果。
- 本版本不連接 IBKR，不自動下單。
""")
