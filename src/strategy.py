# src/strategy.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class StatArbStrategy:
    def __init__(self, return_threshold: float = 0.0005, tc_per_trade: float = 0.001):
        """
        return_threshold: เกณฑ์ผลตอบแทนขั้นต่ำที่จะยอมเข้าเทรด
        tc_per_trade: ต้นทุนธุรกรรมแฝงต่อการเทรด 1 ครั้ง (Commissions + Spread + Slippage)
                      เช่น 0.001 หมายถึง 0.1% ของมูลค่าสินทรัพย์ (ค่ามาตรฐานสำหรับหุ้น/Forex)
        """
        self.return_threshold = return_threshold
        self.tc_per_trade = tc_per_trade

    def generate_signals(self, df: pd.DataFrame, regime_col: str, return_pred_col: str) -> pd.Series:
        """สร้างสัญญาณเทรด: 1 (Long), -1 (Short), 0 (Hold/Cash)"""
        signals = pd.Series(index=df.index, data=0.0)
        
        long_condition = (df[return_pred_col] > self.return_threshold) & (df[regime_col] == 0)
        short_condition = (df[return_pred_col] < -self.return_threshold) & (df[regime_col] == 0)
        
        signals.loc[long_condition] = 1.0
        signals.loc[short_condition] = -1.0
        return signals

    def run_backtest(self, df: pd.DataFrame, signal_col: str, actual_return_col: str):
        """
        จำลองการเทรดแบบสมจริง: หักค่าธรรมเนียม และคำนวณสถิติความเสี่ยงระดับลึก
        """
        # 1. ผลตอบแทนดิบก่อนหักค่าธรรมเนียม
        raw_strategy_returns = df[signal_col] * df[actual_return_col]
        
        # 2. คำนวณปริมาณการซื้อขาย (Turnover) เพื่อหักค่าธรรมเนียมแบบสมจริง
        # ใช้ .diff().abs() เพื่อดูว่าสัญญามีการเปลี่ยนขนาดไหน 
        # เช่น จาก Long (1) เปลี่ยนเป็น Short (-1) ต่างกันอยู่ 2 เท่า ระบบจะหักค่าฟีสมจริงเป็น 2 เท่า!
        trade_turnover = df[signal_col].diff().abs()
        trade_turnover.iloc[0] = abs(df[signal_col].iloc[0]) # วันแรกถ้ามีการเปิดสถานะก็นับด้วย
        
        transaction_costs = trade_turnover * self.tc_per_trade
        
        # ผลตอบแทนสุทธิ (Net Returns) หลังจากหักค่าใช้จ่ายทั้งหมดแล้ว
        strategy_returns = raw_strategy_returns - transaction_costs
        
        # 3. คำนวณการเติบโตสะสมของเงินทุน (Cumulative Returns)
        cum_strategy = (1 + strategy_returns).cumprod()
        cum_market = (1 + df[actual_return_col]).cumprod()

        # 4. คำนวณมาตรวัดความเสี่ยงทางสถิติ (Risk Analytics)
        # 4.1 Maximum Drawdown (จุดขาดทุนต่อเนื่องลึกที่สุด)
        running_max = cum_strategy.cummax()
        drawdown = (cum_strategy - running_max) / running_max
        max_dd = drawdown.min() * 100 # แปลงเป็น %

        # 4.2 Annualized Sharpe Ratio (วัดความคุ้มค่าของกำไรเทียบความผันผวน สมมติปีละ 252 วันทำการ)
        daily_mean = strategy_returns.mean()
        daily_std = strategy_returns.std()
        sharpe_ratio = (daily_mean / daily_std) * np.sqrt(252) if daily_std != 0 else 0

        # 4.3 Win Rate ของเฉพาะวันที่เรามีการเข้าถือสถานะ (ไม่นับวันนอนเฉยๆ)
        active_trades = strategy_returns[df[signal_col] != 0]
        win_rate = (active_trades > 0).sum() / len(active_trades) * 100 if len(active_trades) > 0 else 0

        # 5. พลอตกราฟผลตอบแทน และ กราฟความเสี่ยง (Drawdown Underbelly)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        
        # กราฟบน: การเติบโตของพอร์ต
        ax1.plot(cum_market, label='Market (Buy & Hold)', color='gray', alpha=0.5, linestyle='--')
        ax1.plot(cum_strategy, label='StatArb Strategy (NET After Fees)', color='emerald' if 'emerald' in plt.colormaps else 'darkgreen', linewidth=2)
        ax1.set_title('Realistic Backtest Analysis: Net Wealth Curve', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Cumulative Return (Scale 1 = 100%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # กราฟล่าง: พื้นที่ขาดทุนสะสม (Drawdown)
        ax2.fill_between(drawdown.index, drawdown * 100, 0, color='red', alpha=0.25, label='Drawdown')
        ax2.plot(drawdown * 100, color='crimson', linewidth=1)
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Date')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

        # 6. รายงานสถิติสรุปความจริงเชิงลึก
        total_strat_return = (cum_strategy.iloc[-1] - 1) * 100
        total_market_return = (cum_market.iloc[-1] - 1) * 100
        
        print("\n=======================================================")
        print("    📊 รายงานผลระบบเทรดจำลองแบบสมจริง (Realistic Backtest) ")
        print("=======================================================")
        print(f" 🟩 ผลตอบแทนสะสมของตลาด (Buy & Hold)    : {total_market_return:.2f}%")
        print(f" 🟦 ผลตอบแทนสะสมของระบบ StatArb (สุทธิ)   : {total_strat_return:.2f}%")
        print(f" 🎯 อัตราการชนะ (Active Win Rate)       : {win_rate:.2f}%")
        print(f" 🟥 จุดขาดทุนสะสมสูงสุด (Max Drawdown)    : {max_dd:.2f}%")
        print(f" 📈 อัตราส่วนชาร์ป (Annualized Sharpe Ratio): {sharpe_ratio:.2f}")
        print("=======================================================")
        
        return strategy_returns