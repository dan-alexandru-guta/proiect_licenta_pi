import cv2
import re
import time
import requests
import numpy as np
from gpiozero import LED, Button
from RPi import GPIO
from paddleocr import PaddleOCR
from ultralytics import YOLO
from picamera2 import Picamera2
from RpiMotorLib import RpiMotorLib
import socket

GPIO.setmode(GPIO.BCM)


sensor_entry = Button(17)
sensor_status1 = Button(5)
sensor_status2 = Button(6)
sensor_exit = Button(26)


led1_red = LED(22)
led1_green = LED(27)
led2_red = LED(13)
led2_green = LED(19)


motor_pins = [18, 23, 24, 25]
motor = RpiMotorLib.BYJMotor("Barrier", "GPIO")


picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (1280, 720)}))
picam2.start()
time.sleep(2)


model = YOLO('license_plate_detector.pt')
ocr = PaddleOCR(use_angle_cls=True, lang='en')

try:
    laptop_ip = socket.gethostbyname("DESKTOP-A3F02CA.local")
except Exception as e:
    print(f"Could not resolve hostname: {e}")

GET_PLATES_URL = "http://{0}:5000/get_plates".format(laptop_ip)
ADD_LOG_URL = "http://{0}:5000/add_log".format(laptop_ip)


def clean_plate_text(text):
    text = text.upper()
    text = re.sub(r'^(RO|PL|D|BG|UA|MD|H|SK|CZ|I|F|E)[\-\s:\[\]]*', '', text)
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text

def get_plate_ids():
    try:
        response = requests.get(GET_PLATES_URL)
        return {note["data"]: note["id"] for note in response.json()}
    except Exception as e:
        print(f"[ERROR] Could not fetch plate list: {e}")
        return {}

def log_plate(note_id):
    try:
        requests.post(ADD_LOG_URL, json={"plateId": note_id})
        print(f"[LOG] Plate ID {note_id} logged.")
    except Exception as e:
        print(f"[ERROR] Could not log plate: {e}")

def open_barrier():
    print("[INFO] Opening barrier...")
    motor.motor_run(motor_pins, 0.005, 128, False, False, "half", 0.01)
    time.sleep(3)
    print("[INFO] Closing barrier...")
    motor.motor_run(motor_pins, 0.005, 128, True, False, "half", 0.01)

try:
    print("[INFO] System ready. Waiting for car...")

    while True:
        if sensor_exit.is_pressed:
            print("[INFO] Exit sensor triggered. Opening gate.")
            open_barrier()
            time.sleep(1)


        if sensor_status1.is_pressed:
            led1_red.on()
            led1_green.off()
        else:
            led1_red.off()
            led1_green.on()


        if sensor_status2.is_pressed:
            led2_red.on()
            led2_green.off()
        else:
            led2_red.off()
            led2_green.on()


        if sensor_entry.is_pressed:
            print("[INFO] Car detected at entry.")

            frame_color = picam2.capture_array()
            gray = cv2.cvtColor(frame_color, cv2.COLOR_BGR2GRAY)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            print("[INFO] Running YOLOv8 detection...")
            results = model(frame)
            detected_texts = []

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    if conf < 0.5:
                        continue

                    margin = 10
                    h, w, _ = frame.shape
                    y1 = max(0, y1 - margin)
                    y2 = min(h, y2 + margin)
                    x1 = max(0, x1 - margin)
                    x2 = min(w, x2 + margin)
                    plate_img = frame[y1:y2, x1:x2]
                    cv2.imwrite("last_plate.jpg", plate_img)

                    ocr_result = ocr.ocr(plate_img, cls=True)
                    plate_chars = []
                    for line in ocr_result:
                        for item in line:
                            text = item[1][0]
                            print("[DEBUG] OCR Raw Text:", text)
                            plate_chars.append(clean_plate_text(text).replace(' ', ''))

                    full_plate = ''.join(plate_chars)
                    if full_plate:
                        detected_texts.append(full_plate)

            if detected_texts:
                plate_db = get_plate_ids()
                for plate in detected_texts:
                    print(f"[DETECTED] {plate}")
                    if plate in plate_db:
                        log_plate(plate_db[plate])
                        open_barrier()
                        break
                    else:
                        print("[INFO] Plate not found in database.")
            else:
                print("[INFO] No valid plates detected.")

        time.sleep(0.2)

except KeyboardInterrupt:
    print("\n[INFO] Exiting gracefully.")
finally:
    GPIO.cleanup()
    picam2.stop()
    print("[INFO] Cleanup complete.")
