# src/notifier.py
import requests

class LineNotifier:
    def __init__(self, token: str):
        self.token = token
        self.url = 'https://notify-api.line.me/api/notify'

    def send_message(self, message: str):
        """ส่งข้อความไปยัง LINE"""
        headers = {'Authorization': f'Bearer {self.token}'}
        data = {'message': message}
        
        try:
            response = requests.post(self.url, headers=headers, data=data)
            if response.status_code == 200:
                print("✅ ส่งข้อความแจ้งเตือนผ่าน LINE สำเร็จ!")
            else:
                print(f"❌ ส่งข้อความล้มเหลว (Status Code: {response.status_code})")
        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาดในการเชื่อมต่อ LINE Notify: {e}")