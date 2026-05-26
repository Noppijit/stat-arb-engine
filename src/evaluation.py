# src/evaluation.py
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    @staticmethod
    def evaluate_classification(y_true, y_pred, labels=['Low Vol', 'High Vol']):
        """ประเมินผลโมเดลแบ่งสภาวะตลาด"""
        print("\n=== รายงานผล Classification (F1-Score, Precision, Recall) ===")
        print(classification_report(y_true, y_pred, target_names=labels))
        
        # วาด Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels)
        plt.ylabel('สภาวะตลาดจริง (Actual)')
        plt.xlabel('สภาวะตลาดที่ทำนาย (Predicted)')
        plt.title('Confusion Matrix: Market Regime')
        plt.show()

    @staticmethod
    def evaluate_regression(y_true, y_pred):
        """ประเมินผลโมเดลทำนายราคา/ผลตอบแทน"""
        mse = mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        print("\n=== รายงานผล Regression ===")
        print(f"Mean Squared Error (MSE): {mse:.6f}")
        print(f"R-squared (R^2): {r2:.4f}")
        
        if r2 < 0:
            print("⚠️ คำเตือน: R-squared ติดลบ หมายความว่าโมเดลทำนายได้แย่กว่าการเดาด้วยค่าเฉลี่ย")
        return mse, r2