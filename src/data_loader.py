# src/data_loader.py
import os
import pandas as pd
import yfinance as yf
from typing import List

class DataLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        # สร้างโฟลเดอร์สำหรับเก็บข้อมูลหากยังไม่มี
        os.makedirs(os.path.join(data_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "processed"), exist_ok=True)

    def fetch_data(self, tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """
        ดาวน์โหลดข้อมูลราคาปิด (Close Price) จาก Yahoo Finance
        """
        print(f"กำลังดาวน์โหลดข้อมูลสำหรับ {tickers} ตั้งแต่ {start_date} ถึง {end_date}...")
        try:
            # ดึงข้อมูลเฉพาะราคา Close
            data = yf.download(tickers, start=start_date, end=end_date)['Close']
            
            # หากดึงตัวเดียว pandas จะคืนค่าเป็น Series ให้แปลงเป็น DataFrame
            if isinstance(data, pd.Series):
                data = data.to_frame(name=tickers[0])
                
            return data
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการดาวน์โหลดข้อมูล: {e}")
            return pd.DataFrame()

    def align_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        จัดการข้อมูลที่เหลื่อมเวลากันระหว่าง Forex และ หุ้น
        - ใช้ Forward Fill เพื่อแทนที่วันหยุดของหุ้นด้วยราคาล่าสุด
        - ลบแถวที่ยังมีค่า NaN หลงเหลือออก
        """
        print("กำลังทำความสะอาดและจัดศูนย์ข้อมูล (Data Alignment)...")
        # Forward fill เพื่อเคลียร์ช่องว่างเนื่องจากวันหยุดตลาดเปิดไม่ตรงกัน
        df_cleaned = df.ffill()
        # หากมีค่าว่างในช่วงเริ่มต้นข้อมูลให้ตัดออก
        df_cleaned = df_cleaned.dropna()
        return df_cleaned

    def save_data(self, df: pd.DataFrame, filename: str, stage: str = "raw"):
        """บันทึกข้อมูลลงสู่อุปกรณ์จัดเก็บ"""
        path = os.path.join(self.data_dir, stage, filename)
        df.to_csv(path)
        print(f"บันทึกข้อมูลเรียบร้อยแล้วที่: {path}")

    def load_local_data(self, filename: str, stage: str = "raw") -> pd.DataFrame:
        """โหลดข้อมูลจากเครื่องคอมพิวเตอร์ของคุณ"""
        path = os.path.join(self.data_dir, stage, filename)
        if os.path.exists(path):
            return pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลที่: {path}")