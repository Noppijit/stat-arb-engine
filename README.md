# 📈 Statistical Arbitrage & Forecasting Engine

โปรเจกต์ **Statistical Arbitrage & Forecasting Engine** เป็นระบบเทรดเชิงปริมาณ (Quantitative Trading) ที่พัฒนาด้วย Python โดยเน้นการใช้คณิตศาสตร์ สถิติ และ Machine Learning ในการวิเคราะห์พฤติกรรมของสินทรัพย์ ค้นหาคู่เทรดที่มีความสัมพันธ์กันทางสถิติ (Pairs Trading) และแจ้งเตือนอัตโนมัติ

## 🌟 ฟีเจอร์หลัก (Key Features)

1. **Market Regime Classification:** ใช้ Machine Learning (Random Forest) เพื่อจำแนกสภาวะตลาด (ความผันผวนสูง/ต่ำ) จากข้อมูล Log Returns และคุณลักษณะทางสถิติ
2. **Automated Pairs Screener:** ระบบสแกนหาคู่สินทรัพย์ที่มีความสัมพันธ์กันระยะยาว (Cointegration) โดยอัตโนมัติผ่าน Engle-Granger Test
3. **Statistical Arbitrage Logic:** คำนวณอัตราส่วนการป้องกันความเสี่ยง (Hedge Ratio) ด้วย Ordinary Least Squares (OLS) และสร้าง Spread (ส่วนต่างราคา) 
4. **Z-Score Mean Reversion:** แปลง Spread เป็นค่า Z-Score เพื่อหาจุดเข้าเทรดเมื่อราคาเบี่ยงเบนจากค่าเฉลี่ยทางสถิติ
5. **Realistic Backtesting:** ระบบทดสอบย้อนหลังที่คำนวณต้นทุนการทำธุรกรรม (Transaction Costs) ทั้ง 2 ขา (Long/Short) พร้อมแสดงกราฟผลตอบแทนสะสม
6. **Trade Alerts (LINE Notify):** ส่งสัญญาณการเทรด (Buy/Sell/Hold) ประจำวันเข้าสมาร์ทโฟนอัตโนมัติ

## 🧮 ทฤษฎีทางสถิติที่ใช้ (Mathematical Core)

* **Log Returns:** แปลงราคาเป็นผลตอบแทนเพื่อให้ข้อมูลเข้าใกล้การแจกแจงปกติ (Normal Distribution)
* **Cointegration & Spread:** หาสมการความสัมพันธ์เชิงเส้น $\text{Spread} = Y - \beta X$ (โดยที่ $\beta$ คือ Hedge Ratio)
* **Z-Score Normalization:** วัดความเบี่ยงเบนของ Spread จากค่าเฉลี่ย เพื่อกำหนดจุดเข้าซื้อ/ขายชอร์ต:
    $Z = \frac{\text{Spread} - \mu}{\sigma}$

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
stat_arb_engine/
│
├── data/                  # โฟลเดอร์เก็บข้อมูลดิบและข้อมูลที่ผ่านการทำความสะอาดแล้ว
├── src/                   # Source code หลักของระบบ
│   ├── __init__.py
│   ├── data_loader.py     # ดึงข้อมูลจาก Yahoo Finance และจัดศูนย์ข้อมูลเวลา
│   ├── features.py        # คำนวณ Log Returns, Volatility และ Feature Engineering
│   ├── models.py          # โมเดล Machine Learning (Classification / Regression)
│   ├── pairs_trading.py   # เอนจินคำนวณ Cointegration และ Z-Score
│   ├── screener.py        # ระบบสแกนหาคู่สินทรัพย์ที่ดีที่สุด
│   └── notifier.py        # ระบบส่งข้อความแจ้งเตือนผ่าน LINE
│
├── main.py                # สคริปต์หลักสำหรับรันระบบ End-to-End
├── requirements.txt       # รายการไลบรารีที่ต้องใช้
└── README.md              # คำอธิบายโปรเจกต์

⚙️ การติดตั้งและใช้งาน (Installation & Usage)
1. Clone Repository
git clone [https://github.com/USERNAME/stat-arb-engine.git](https://github.com/Noppijit/stat-arb-engine.git)
cd stat-arb-engine

2. ติดตั้งไลบรารี
pip install -r requirements.txt

3. ตั้งค่า LINE Token (สำหรับการแจ้งเตือน)
ตั้งค่า Environment Variable สำหรับ LINE_TOKEN ในระบบปฏิบัติการของคุณ หรือแก้ไขตัวแปรในไฟล์ main.py เพื่อใช้ทดสอบ

4. รันระบบ
python main.py
มื่อรันคำสั่ง ระบบจะทำการดาวน์โหลดข้อมูล สแกนหาคู่หุ้น แจ้งผลตอบแทน Backtest และส่งแจ้งเตือนสถานะปัจจุบันไปที่ LINE ของคุณ

⚠️ คำเตือน (Disclaimer)
โปรเจกต์นี้ถูกสร้างขึ้นเพื่อ วัตถุประสงค์ทางการศึกษาและการวิจัยทางสถิติเท่านั้น ตลาดเงินและตลาดทุนมีความเสี่ยงสูง ข้อมูลและการทำนายที่เกิดจากโปรเจกต์นี้ไม่ถือเป็นคำแนะนำในการลงทุนผู้พัฒนาจะไม่รับผิดชอบต่อความสูญเสียใดๆ ที่เกิดขึ้นจากการนำโค้ดหรือสัญญาณนี้ไปใช้เทรดจริง