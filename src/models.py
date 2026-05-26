# src/models.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

class RegimeClassifier:
    """โมเดลจำแนกสภาวะตลาด (Market Regime Classification)"""
    def __init__(self, n_estimators=100, max_depth=5):
        # ใช้ Random Forest เนื่องจากรับมือกับข้อมูล Non-linear ได้ดี
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=42,
            class_weight='balanced' # ช่วยปรับสมดุลหากวันที่มี High Volatility มีน้อยกว่า
        )

    def train(self, X: pd.DataFrame, y: pd.Series):
        print("กำลังเทรนโมเดล Market Regime Classifier...")
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def get_feature_importance(self, feature_names):
        """ดูว่าตัวแปรไหนมีผลต่อสภาวะตลาดมากที่สุด"""
        importance = self.model.feature_importances_
        return pd.Series(importance, index=feature_names).sort_values(ascending=False)


class ArbitrageRegressor:
    """โมเดลทำนายผลตอบแทน (Multiple Linear Regression)"""
    def __init__(self):
        # ใช้ Pipeline ทำ Standard Normalization (Z-Score Scaling) ก่อนเข้า Linear Regression
        # ซึ่งสำคัญมากสำหรับโมเดลทางสถิติที่ตัวแปรมีสเกลต่างกัน (เช่น ราคา vs อัตราผลตอบแทน)
        self.model = make_pipeline(StandardScaler(), LinearRegression())

    def train(self, X: pd.DataFrame, y: pd.Series):
        print("กำลังเทรนโมเดล Regression ทำนายทิศทาง...")
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)