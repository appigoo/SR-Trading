# SR Trading Intelligence V1.1 — Yahoo Finance

## 數據來源
Yahoo Finance via `yfinance`.

## 歷史範圍限制
- Yahoo/yfinance 文件說明日內數據不能延伸超過最近 60 日。
- 1-minute 歷史實際上通常只可取得約最近 7 日；本程式使用 5d 請求以降低拒絕風險。
- 5m、15m、30m 可選 5d、1mo 或約 59 個日曆日。
- 30m 資料在 Yahoo/yfinance 端會以 15m 資料重採樣以避開 API 問題。
- Yahoo 可能限流、延遲、修訂或返回不完整資料；下載成功不代表可作交易所級成交依據。

## 安裝
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 功能
- 輸入股票代號，例如 TSLA、NVDA、AAPL。
- 從 Yahoo 分別下載 1m、5m、15m、30m K 線。
- 顯示各週期的滾動支撐阻力。
- 以 1m 歷史資料回測支撐反彈、阻力回落、突破。
- 加入估算佣金與滑點，輸出交易紀錄及淨損益。

## 重要
- 不會生成虛構行情或補造不存在的歷史 K 線。
- 1m 回測樣本很短，不能據此宣稱策略長期有效。
- 本版本不連接券商，不自動下單。
- 需要更長的分鐘級樣本外驗證時，應另找授權的歷史盤中數據供應商。
