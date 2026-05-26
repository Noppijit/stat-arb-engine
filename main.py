# main.py
import os
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import DataLoader
from src.pairs_trading import PairsTradingEngine
from src.screener import PairsScreener
from src.notifier import LineNotifier

def calculate_pairs_backtest(df, asset_y, asset_x, signals, hedge_ratio, tc_per_trade=0.001):
    """ฟังก์ชันทำ Backtest หักค่าธรรมเนียมสำหรับ Pairs Trading"""
    ret_y = df[asset_y].pct_change()
    ret_x = df[asset_x].pct_change()
    
    raw_strategy_returns = signals.shift(1) * (ret_y - (hedge_ratio * ret_x))
    
    turnover = signals.diff().abs()
    turnover.iloc[0] = abs(signals.iloc[0])
    transaction_costs = turnover * (tc_per_trade * 2) 
    
    net_returns = (raw_strategy_returns - transaction_costs).fillna(0)
    cum_returns = (1 + net_returns).cumprod()
    return cum_returns

def main():
    print("==================================================")
    print(" 🚀 STATISTICAL ARBITRAGE ENGINE: SYSTEM RUNNING")
    print("==================================================\n")

    # 1. โหลดข้อมูล
    loader = DataLoader()
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'META', 'NFLX']
    raw_df = loader.fetch_data(tickers, start_date='2021-01-01', end_date='2024-01-01')
    clean_df = loader.align_and_clean(raw_df)

    # 2. สแกนหาคู่ที่ความสัมพันธ์ดีที่สุด
    engine = PairsTradingEngine(window=20)
    screener = PairsScreener(engine)
    top_pairs = screener.scan_markets(clean_df, significance_level=0.05, max_pairs=1)

    if top_pairs.empty:
        print("\n😴 วันนี้ไม่มีคู่ไหนผ่านเกณฑ์สถิติ (พักการเทรด)")
        return

    best_pair = top_pairs.iloc[0]
    asset_y, asset_x = best_pair['Asset_Y'], best_pair['Asset_X']
    print(f"\n🎯 เลือกเทรดคู่ที่ดีที่สุด: {asset_y} vs {asset_x} [P-Value: {best_pair['P_Value']:.4f}]")

    # 3. คำนวณสัญญาณ
    price_y = clean_df[asset_y]
    price_x = clean_df[asset_x]
    
    spread, hedge_ratio = engine.calculate_spread(price_y, price_x)
    zscore, signals = engine.generate_zscore_signals(spread, z_threshold=2.0)

    # 4. ทดสอบประสิทธิภาพย้อนหลัง (Backtest)
    cum_returns = calculate_pairs_backtest(clean_df, asset_y, asset_x, signals, hedge_ratio, tc_per_trade=0.001)
    
    # 5. ระบบแจ้งเตือนสำหรับวันนี้
    latest_z = zscore.iloc[-1]
    latest_signal = signals.iloc[-1]
    latest_date = zscore.index[-1].strftime('%Y-%m-%d')

    alert_msg = f"\n🤖 [StatArb Alert: {latest_date}]\n"
    alert_msg += f"คู่แนะนำ: {asset_y} vs {asset_x}\n"
    alert_msg += f"Z-Score ปัจจุบัน: {latest_z:.2f}\n"
    alert_msg += "-"*20 + "\n"

    if latest_signal == 1.0 and zscore.iloc[-2] != 1.0:
        alert_msg += f"🟢 ACTION: LONG SPREAD\n-> ซื้อ {asset_y}\n-> ขายชอร์ต {asset_x}"
    elif latest_signal == -1.0 and zscore.iloc[-2] != -1.0:
        alert_msg += f"🔴 ACTION: SHORT SPREAD\n-> ขายชอร์ต {asset_y}\n-> ซื้อ {asset_x}"
    elif latest_signal != 0.0:
        alert_msg += "🟡 ACTION: HOLD (รอ Z-score กลับสู่ค่าเฉลี่ย)"
    else:
        alert_msg += "⚪ ACTION: NONE (ยังไม่มีจุดเข้า)"
    
    print(alert_msg)
    
    # 6. ส่งแจ้งเตือนผ่าน LINE
    # แนะนำให้ตั้งค่าตัวแปรระบบ (Environment Variable) แทนการพิมพ์ Token ลงในโค้ด
    LINE_TOKEN = os.getenv('LINE_TOKEN', 'YOUR_TOKEN_HERE') 
    
    if LINE_TOKEN != 'YOUR_TOKEN_HERE':
        notifier = LineNotifier(token=LINE_TOKEN)
        notifier.send_message(alert_msg)
    else:
        print("\n⚠️ ไม่พบ LINE_TOKEN ในระบบ: ข้ามการส่งข้อความ")

if __name__ == "__main__":
    main()