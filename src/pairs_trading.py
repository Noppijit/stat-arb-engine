# src/pairs_trading.py
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import matplotlib.pyplot as plt

class PairsTradingEngine:
    def __init__(self, window: int = 20):
        self.window = window

    def check_cointegration(self, series_y: pd.Series, series_x: pd.Series, significance_level: float = 0.05):
        """
        ทดสอบว่าสินทรัพย์ 2 ตัวเคลื่อนที่ไปในทิศทางเดียวกันในระยะยาวหรือไม่
        ถ้าน้อยกว่า 0.05 (5%) ถือว่าผ่านเกณฑ์
        """
        score, p_value, _ = coint(series_y, series_x)
        is_cointegrated = p_value < significance_level
        return is_cointegrated, p_value

    def calculate_spread(self, series_y: pd.Series, series_x: pd.Series):
        """
        คำนวณอัตราส่วนการป้องกันความเสี่ยง (Hedge Ratio) ด้วย Ordinary Least Squares (OLS)
        และสร้าง Spread (ส่วนต่างราคา)
        """
        # เพิ่มค่าคงที่ (Constant) เข้าไปในสมการ
        x_with_constant = sm.add_constant(series_x)
        
        # รัน Linear Regression (Y = beta*X + alpha)
        model = sm.OLS(series_y, x_with_constant).fit()
        hedge_ratio = model.params.iloc[1] # ค่า beta
        
        # คำนวณ Spread
        spread = series_y - (hedge_ratio * series_x)
        return spread, hedge_ratio

    def generate_zscore_signals(self, spread: pd.Series, z_threshold: float = 2.0):
        """
        แปลง Spread เป็น Z-Score เพื่อหาจุดเข้า-ออกที่ผิดปกติทางสถิติ
        """
        rolling_mean = spread.rolling(window=self.window).mean()
        rolling_std = spread.rolling(window=self.window).std()
        
        # Z = (X - Mean) / Std
        zscore = (spread - rolling_mean) / rolling_std
        
        signals = pd.Series(index=spread.index, data=0.0)
        
        # ถ้า Z-score > 2 แปลว่า Y แพงกว่า X ผิดปกติ -> Short Y, Long X (สัญญาณ -1)
        signals[zscore > z_threshold] = -1.0
        
        # ถ้า Z-score < -2 แปลว่า Y ถูกกว่า X ผิดปกติ -> Long Y, Short X (สัญญาณ 1)
        signals[zscore < -z_threshold] = 1.0
        
        # ล้างสถานะ (Exit) เมื่อราคากลับเข้าสู่ค่าเฉลี่ย (Z-score ใกล้ 0)
        # ในที่นี้จะตั้งให้เคลียร์เมื่อตัดผ่านเส้น 0.5 หรือ -0.5
        signals[(zscore < 0.5) & (zscore > -0.5)] = 0.0
        
        # Forward fill สัญญาณเพื่อให้ถือสถานะต่อเนื่องจนกว่าจะโดนล้าง (0)
        signals = signals.replace(to_replace=0.0, method='ffill')
        # บังคับให้จุดที่เป็น 0 ของจริงกลับมาเป็น 0
        signals[(zscore < 0.5) & (zscore > -0.5)] = 0.0
        
        return zscore, signals