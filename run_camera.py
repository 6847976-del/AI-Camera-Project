import cv2
import math
import time
import cvzone
from ultralytics import YOLO

# --- การตั้งค่า ---
# เลขกล้อง: ปกติคอมตั้งโต๊ะใช้เลข 0 (ถ้าเป็นโน้ตบุ๊กใช้เลข 1 หรือ 0)
CAMERA_ID = 0  
CONFIDENCE_THRESHOLD = 0.4  # ความมั่นใจ 40% ขึ้นไปถึงจะจับ

print("กำลังเริ่มระบบ... กรุณารอสักครู่...")

# 1. โหลดโมเดล
try:
    model = YOLO("helmet_model.pt")
except Exception as e:
    print("!!! ไม่เจอไฟล์ helmet_model.pt !!!")
    print("กรุณาเอาไฟล์ helmet_model.pt มาวางไว้ที่เดียวกับไฟล์โค้ดนี้ก่อนครับ")
    exit()

# ชื่อ Class (ต้องตรงกับที่เทรนมา)
classNames = ["Helmet", "No Helmet"]

# 2. เปิดกล้อง
cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
cap.set(3, 1280) # กว้าง
cap.set(4, 720)  # สูง

# เช็คว่ากล้องเปิดติดไหม
if not cap.isOpened():
    print(f"❌ เปิดกล้องเลข {CAMERA_ID} ไม่ติด! ลองเปลี่ยนเลขเป็น 1 ดูครับ")
    exit()

print("✅ ระบบพร้อมทำงาน! กดปุ่ม 'q' เพื่อปิดโปรแกรม")

while True:
    success, img = cap.read()
    if not success:
        break

    # ส่งรูปให้ AI ตรวจจับ
    results = model(img, stream=True, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # ดึงพิกัดสี่เหลี่ยม
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # ค่าความมั่นใจ
            conf = math.ceil((box.conf[0] * 100)) / 100
            
            if conf > CONFIDENCE_THRESHOLD:
                # เช็คว่าเป็น Class อะไร
                cls = int(box.cls[0])
                if cls < len(classNames):
                    currentClass = classNames[cls]
                else:
                    currentClass = "Unknown"

                # กำหนดสี (เขียว=ใส่หมวก, แดง=ไม่ใส่)
                if currentClass == "Helmet":
                    color = (0, 255, 0)  # สีเขียว
                elif currentClass == "No Helmet":
                    color = (0, 0, 255)  # สีแดง
                else:
                    color = (255, 0, 0)  # สีน้ำเงิน (อื่นๆ)

                # วาดกรอบและตัวหนังสือ
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), l=15, colorR=color)
                cvzone.putTextRect(img, f'{currentClass} {conf}', 
                                   (max(0, x1), max(35, y1)), scale=1.5, thickness=2, 
                                   colorR=color, offset=5)

    # แสดงผลหน้าจอ
    cv2.imshow("Helmet Detection System", img)

    # กด q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
