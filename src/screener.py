# src/screener.py
import pandas as pd
from itertools import combinations
from src.pairs_trading import PairsTradingEngine

class PairsScreener:
    def __init__(self, engine: PairsTradingEngine):
        self.engine = engine

    def scan_markets(self, df_prices: pd.DataFrame, significance_level: float = 0.05, max_pairs: int = 5) -> pd.DataFrame:
        """
        สแกนหาคู่สินทรัพย์ทั้งหมดใน DataFrame และจัดอันดับตามค่า P-Value
        """
        tickers = df_prices.columns
        results = []
        
        print(f"🔍 กำลังสแกนหาคู่เทรดจากสินทรัพย์ {len(tickers)} ตัว (รวมทั้งหมด {len(list(combinations(tickers, 2)))} คู่)...")

        # ใช้ itertools.combinations เพื่อจับคู่หุ้นทุกความเป็นไปได้แบบไม่ซ้ำกัน
        for asset_y, asset_x in combinations(tickers, 2):
            # ข้ามคู่ที่มีข้อมูลสูญหาย (NaN) มากเกินไป
            if df_prices[asset_y].isnull().sum() > 10 or df_prices[asset_x].isnull().sum() > 10:
                continue

            # ทดสอบ Cointegration
            is_coint, p_val = self.engine.check_cointegration(
                df_prices[asset_y], 
                df_prices[asset_x], 
                significance_level=significance_level
            )
            
            if is_coint:
                results.append({
                    'Pair': f"{asset_y} vs {asset_x}",
                    'Asset_Y': asset_y,
                    'Asset_X': asset_x,
                    'P_Value': p_val
                })

        if not results:
            print("⚠️ ไม่พบคู่สินทรัพย์ที่มีความสัมพันธ์ทางสถิติ (Cointegrated) ในกลุ่มนี้")
            return pd.DataFrame()

        # แปลงเป็น DataFrame และเรียงลำดับจาก P-Value น้อยไปมาก (ยิ่งน้อยยิ่งสัมพันธ์กันแน่น)
        df_results = pd.DataFrame(results).sort_values(by='P_Value', ascending=True).reset_index(drop=True)
        
        print(f"✅ พบ {len(df_results)} คู่ที่ผ่านเกณฑ์! (แสดง Top {max_pairs})")
        return df_results.head(max_pairs)