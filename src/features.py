# src/features.py
import numpy as np
import pandas as pd

class FeatureEngine:
    def __init__(self, window: int = 20):
        self.window = window

    def compute_log_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        คำนวณ Log Returns สำหรับทุกสินทรัพย์ใน DataFrame
        สูตร: R_t = ln(P_t / P_{t-1})
        """
        log_returns = pd.DataFrame(index=df.index)
        for col in df.columns:
            log_returns[f'{col}_Return'] = np.log(df[col] / df[col].shift(1))
        return log_returns

    def add_rolling_features(self, df_prices: pd.DataFrame, df_returns: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        สร้าง Features ทางสถิติสำหรับสินทรัพย์เป้าหมาย (target_col)
        - Rolling Volatility (สถิติความผันผวน)
        - Price Z-Score (วัดความเบี่ยงเบนจากค่าเฉลี่ยย้อนหลัง)
        """
        features = pd.DataFrame(index=df_prices.index)
        
        # คัดลอกค่า Return หลักมาใส่
        features['Asset_Return'] = df_returns[f'{target_col}_Return']
        
        # 1. Rolling Volatility (หาค่า Standard Deviation แบบเลื่อนเวลา)
        features['Rolling_Vol'] = df_returns[f'{target_col}_Return'].rolling(window=self.window).std()
        
        # 2. คำนวณ Z-Score ของราคาปิดปัจจุบันเทียบกับอดีต
        rolling_mean_price = df_prices[target_col].rolling(window=self.window).mean()
        rolling_std_price = df_prices[target_col].rolling(window=self.window).std()
        
        # สูตร Z-score = (X - mean) / std
        features['Price_Z_Score'] = (df_prices[target_col] - rolling_mean_price) / rolling_std_price
        
        # หากมีสินทรัพย์อื่นๆ ในระบบ สามารถหาค่า Correlation แบบ Rolling ร่วมด้วยได้
        for col in df_returns.columns:
            if col != f'{target_col}_Return':
                features[f'Corr_{col}'] = df_returns[f'{target_col}_Return'].rolling(window=self.window).corr(df_returns[col])
                features[f'Return_{col}'] = df_returns[col] # นำ Return ของปัจจัยภายนอกมาใช้ร่วมด้วย

        return features

    def create_market_regime_label(self, df_returns: pd.DataFrame, target_col: str, lookahead_period: int = 5) -> pd.Series:
        """
        สร้าง Target Variable สำหรับ Market Regime Classification
        - วัดความผันผวนล่วงหน้าในอนาคต (Lookahead Period) 
        - ถ้าความผันผวนในอนาคต > ค่ามัธยฐาน (Median) ให้เป็น High Volatility (1)
        - ถ้าต่ำกว่าหรือเท่ากับ ให้เป็น Low Volatility (0)
        """
        # หาความผันผวนในอีก 'lookahead_period' วันข้างหน้า โดยขยับข้อมูลย้อนกลับมา (shift ลบ)
        future_vol = df_returns[f'{target_col}_Return'].rolling(window=lookahead_period).std().shift(-lookahead_period)
        
        median_vol = future_vol.median()
        # แปลงเป็น Binary Label (0 หรือ 1)
        regime_label = np.where(future_vol > median_vol, 1, 0)
        
        return pd.Series(regime_label, index=df_returns.index, name='Regime_Target')