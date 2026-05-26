# run_full_system.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import DataLoader
from src.pairs_trading import PairsTradingEngine
from src.screener import PairsScreener
from src.notifier import LineNotifier

def calculate_pairs_backtest(df, asset_y, asset_x, signals, hedge_ratio, tc_per_trade=0.001):
    """ฟังก์ชันทำ Backtest หักค่าธรรมเนียม เฉพาะสำหรับ Pairs Trading"""
    # คำนวณผลตอบแทนรายวันของหุ้นแต่ละตัว
    ret_y = df[asset_y].pct_change()
    ret_x = df[asset_x].pct_change()
    
    # ผลตอบแทนของคู่ = (สัญญาณเมื่อวาน) * (ผลตอบแทน Y - [Beta * ผลตอบแทน X])
    # ใช้ shift(1) เพราะเราเข้าเทรดด้วยสัญญาณของเมื่อวาน เพื่อรับผลตอบแทนของวันนี้
    raw_strategy_returns = signals.shift(1) * (ret_y - (hedge_ratio * ret_x))
    
    # หักต้นทุนธุรกรรมเมื่อมีการเปลี่ยนฝั่ง (เสียค่าฟี 2 ขา: ทั้ง Y และ X)
    turnover = signals.diff().abs()
    turnover.iloc[0] = abs(signals.iloc[0])
    transaction_costs = turnover * (tc_per_trade * 2) 
    
    # ผลตอบแทนสุทธิ
    net_returns = raw_strategy_returns - transaction_costs
    net_returns = net_returns.fillna(0)
    
    # คำนวณพอร์ตโฟลิโอสะสม
    cum_returns = (1 + net_returns).cumprod()
    return cum_returns, net_returns

def main():
    print("==================================================")
    print(" 🚀 STATISTICAL ARBITRAGE ENGINE: DAILY RUNNER")
    print("==================================================\n")

    # 1. โหลดข้อมูล (ดึงข้อมูลจนถึงวันปัจจุบัน)
    loader = DataLoader()
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'META', 'NFLX']
    raw_df = loader.fetch_data(tickers, start_date='2021-01-01', end_date='2024-01-01') # หากรันจริงเปลี่ยน end_date เป็นวันนี้ได้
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
    print(f"\n🎯 เลือกเทรดคู่ที่ดีที่สุด: {asset_y} (Y) vs {asset_x} (X) [P-Value: {best_pair['P_Value']:.4f}]")

    # 3. คำนวณ Spread, Z-Score และ สัญญาณ
    price_y = clean_df[asset_y]
    price_x = clean_df[asset_x]
    
    spread, hedge_ratio = engine.calculate_spread(price_y, price_x)
    print(f"⚖️ อัตราส่วนป้องกันความเสี่ยง (Hedge Ratio): {hedge_ratio:.4f}")
    
    zscore, signals = engine.generate_zscore_signals(spread, z_threshold=2.0)

    # 4. ทดสอบประสิทธิภาพย้อนหลัง (Backtest)
    cum_returns, _ = calculate_pairs_backtest(clean_df, asset_y, asset_x, signals, hedge_ratio, tc_per_trade=0.001)
    
    # พลอตกราฟผลการทดสอบ
    plt.figure(figsize=(10, 5))
    plt.plot(cum_returns, label=f'Pairs Strategy Net Returns ({asset_y}/{asset_x})', color='purple', linewidth=2)
    plt.title(f'Pairs Trading Strategy Backtest: {asset_y} vs {asset_x}')
    plt.ylabel('Cumulative Wealth')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # 5. ระบบแจ้งเตือนสำหรับวันนี้ (Trade Alert System)
    latest_z = zscore.iloc[-1]
    latest_signal = signals.iloc[-1]
    latest_date = zscore.index[-1].strftime('%Y-%m-%d')

    print("\n==================================================")
    print(f" 🚨 แจ้งเตือนการเทรดประจำวันที่ {latest_date}")
    print("==================================================")
    print(f"สถานะ Z-Score ปัจจุบัน: {latest_z:.2f}")

    if latest_signal == 1.0 and zscore.iloc[-2] != 1.0:
        print(f"🟢 [ACTION: LONG SPREAD] Z-Score ติดลบมากผิดปกติ!")
        print(f"   -> ซื้อ (Long) {asset_y}")
        print(f"   -> ขายชอร์ต (Short) {asset_x}")
    elif latest_signal == -1.0 and zscore.iloc[-2] != -1.0:
        print(f"🔴 [ACTION: SHORT SPREAD] Z-Score บวกมากผิดปกติ!")
        print(f"   -> ขายชอร์ต (Short) {asset_y}")
        print(f"   -> ซื้อ (Long) {asset_x}")
    elif latest_signal != 0.0:
        print("🟡 [ACTION: HOLD] ถือสถานะเดิมต่อไป รอ Z-Score กลับเข้าสู่ 0")
    else:
        print("⚪ [ACTION: NONE] ราคาอยู่ในค่าเฉลี่ยปกติ ไม่มีสัญญาณเข้าเทรด")
    print("==================================================\n")

# 5. ระบบแจ้งเตือนสำหรับวันนี้ (Trade Alert System)
    latest_z = zscore.iloc[-1]
    latest_signal = signals.iloc[-1]
    latest_date = zscore.index[-1].strftime('%Y-%m-%d')

    # สร้างข้อความสำหรับส่งเข้า LINE
    alert_msg = f"\n🤖 [StatArb Alert: {latest_date}]\n"
    alert_msg += f"คู่แนะนำ: {asset_y} vs {asset_x}\n"
    alert_msg += f"Z-Score ปัจจุบัน: {latest_z:.2f}\n"
    alert_msg += "-"*20 + "\n"

    if latest_signal == 1.0 and zscore.iloc[-2] != 1.0:
        print(f"🟢 [ACTION: LONG SPREAD] Z-Score ติดลบมากผิดปกติ!")
        alert_msg += f"🟢 ACTION: LONG SPREAD\n-> ซื้อ {asset_y}\n-> ขายชอร์ต {asset_x}"
    elif latest_signal == -1.0 and zscore.iloc[-2] != -1.0:
        print(f"🔴 [ACTION: SHORT SPREAD] Z-Score บวกมากผิดปกติ!")
        alert_msg += f"🔴 ACTION: SHORT SPREAD\n-> ขายชอร์ต {asset_y}\n-> ซื้อ {asset_x}"
    elif latest_signal != 0.0:
        print("🟡 [ACTION: HOLD] ถือสถานะเดิมต่อไป รอ Z-Score กลับเข้าสู่ 0")
        alert_msg += "🟡 ACTION: HOLD (รอ Z-score เข้าใกล้ 0)"
    else:
        print("⚪ [ACTION: NONE] ราคาอยู่ในค่าเฉลี่ยปกติ ไม่มีสัญญาณเข้าเทรด")
        alert_msg += "⚪ ACTION: NONE (ยังไม่มีจุดเข้า)"
    
    # --- ส่งเข้า LINE ---
    # ให้เอา Token ที่ได้จากสเตปที่ 1 มาใส่แทนคำว่า 'YOUR_LINE_TOKEN_HERE' 
    LINE_TOKEN = 'YOUR_LINE_TOKEN_HERE' 
    
    if LINE_TOKEN != 'YOUR_LINE_TOKEN_HERE':
        notifier = LineNotifier(token=LINE_TOKEN)
        notifier.send_message(alert_msg)
    else:
        print("\n⚠️ ยังไม่ได้ใส่ LINE Token: ข้ามการส่งแจ้งเตือน")

if __name__ == "__main__":
    main()