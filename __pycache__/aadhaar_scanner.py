import cv2
import numpy as np
import pytesseract
import re
import os
from datetime import datetime
from dateutil import parser
from csv_helper import append_capture_to_csv
import threading
import queue
import platform
import time

# Use playsound for playing alert sound file
try:
    from playsound import playsound
except ImportError:
    print("⚠️ playsound module not found. Install it via 'pip install playsound' to enable alert sounds.")
    playsound = None

# 1. Tesseract Path Check
DEFAULT_TESS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if os.path.exists(DEFAULT_TESS_PATH):
    pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESS_PATH
    print(f"✅ Tesseract found at: {DEFAULT_TESS_PATH}")
else:
    print("❌ Tesseract not found at default path.")
    print("   Please install from: https://github.com/UB-Mannheim/tesseract/wiki")
    print("   Or update the path in this script.")
    exit(1)

# Path to your alert sound file (update this path as needed)
ALERT_SOUND_FILE = "alert.wav"  # Put your alert sound file here

# 2. Aadhaar Helpers
def find_aadhaar_number(text):
    """
    Extract Aadhaar number from text using regex.
    Cleans OCR text to remove common OCR errors.
    """
    # Clean common OCR errors
    text = text.replace('O', '0').replace('o', '0').replace('I', '1').replace('l', '1').replace('B', '8')
    # Remove non-digit and non-space chars except newline
    text = re.sub(r"[^0-9\s]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text)

    patterns = [
        r"\b\d{4}\s\d{4}\s\d{4}\b",
        r"\b\d{12}\b",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            num = m.group(0).replace(" ", "")
            if len(num) == 12:
                return f"{num[0:4]} {num[4:8]} {num[8:12]}"
    return None

def find_dob_and_gender_and_name(text):
    """
    Extract Name (line above DOB line), DOB (from DOB line), and Gender (line below DOB line).
    DOB line contains 'जन्म तारीख' or 'DOB' or 'Date of Birth'.
    """
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    dob_line_idx = None
    dob_str = None
    gender_str = None
    name_str = None

    dob_pattern = re.compile(r"(जन्म\s*तारीख|DOB|Date of Birth)", re.I)
    date_pattern = re.compile(r"(\d{2}/\d{2}/\d{4}|\d{2}-\d{2}-\d{4}|\d{4}-\d{2}-\d{2})")

    # Find DOB line index and extract DOB string
    for i, line in enumerate(lines):
        if dob_pattern.search(line):
            dob_line_idx = i
            date_match = date_pattern.search(line)
            if date_match:
                dob_str = date_match.group(1)
            break

    if dob_line_idx is not None:
        # Name is line above DOB line if exists
        if dob_line_idx > 0:
            name_str = lines[dob_line_idx - 1]

        # Gender is line below DOB line if exists
        if dob_line_idx + 1 < len(lines):
            gender_line = lines[dob_line_idx + 1]
            # Detect gender keywords
            if re.search(r"\bMale\b|\bM\b|पुरुष", gender_line, re.I):
                gender_str = "Male"
            elif re.search(r"\bFemale\b|\bF\b|महिला", gender_line, re.I):
                gender_str = "Female"
            elif re.search(r"\bOther\b|अन्य", gender_line, re.I):
                gender_str = "Other"
            else:
                gender_str = gender_line  # fallback to whatever text is there
    else:
        # Fallback: try to find DOB anywhere and gender nearby
        for i, line in enumerate(lines):
            date_match = date_pattern.search(line)
            if date_match:
                dob_str = date_match.group(1)
                if i > 0:
                    name_str = lines[i - 1]
                if i + 1 < len(lines):
                    gender_str = lines[i + 1]
                break

    return name_str, dob_str, gender_str

def calculate_age(dob_str):
    try:
        dob = parser.parse(dob_str, dayfirst=True)
        today = datetime.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return age
    except Exception:
        return None

# 3. OCR Helpers
def preprocess_for_ocr(img):
    """
    Preprocess image to improve OCR accuracy:
    - Convert to grayscale
    - Apply bilateral filter to reduce noise while keeping edges sharp
    - Sharpen image using kernel
    - Adaptive thresholding for binarization
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)

    # Sharpening kernel
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    thr = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 10)
    return thr

def ocr_image(img):
    cfg = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(img, config=cfg, lang="eng+hin")
    return text

# 4. Card Detection
def detect_card_contour(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx)
            if area > best_area:
                best_area = area
                best = approx
    return best

def order_corners(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_warp(image, pts, out_w=900, out_h=560):
    rect = order_corners(pts.astype("float32"))
    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (out_w, out_h))
    return warped

# 5. Face Capture Helpers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def capture_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None, None
    faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
    (x, y, w, h) = faces[0]
    face_img = frame[y:y+h, x:x+w]
    return face_img, (x, y, w, h)

# --- Voting record helpers ---

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
VOTED_RECORD_FILE = os.path.join(DATA_DIR, "voted_aadhaars.csv")

def load_voted_aadhaars():
    if not os.path.exists(VOTED_RECORD_FILE):
        return set()
    with open(VOTED_RECORD_FILE, "r") as f:
        lines = f.read().splitlines()
    return set(line.strip() for line in lines if line.strip())

def add_voted_aadhaar(aadhaar_number):
    with open(VOTED_RECORD_FILE, "a") as f:
        f.write(aadhaar_number.replace(" ", "") + "\n")

# Function to play alert sound
def play_alert_sound():
    if playsound and os.path.exists(ALERT_SOUND_FILE):
        try:
            playsound(ALERT_SOUND_FILE)
        except Exception as e:
            print(f"⚠️ Failed to play alert sound: {e}")
    else:
        # Fallback: On Windows, use winsound beep if playsound not available or file missing
        if platform.system() == "Windows":
            import winsound
            duration_ms = 3000
            freq_hz = 2000
            try:
                winsound.Beep(freq_hz, duration_ms)
            except Exception as e:
                print(f"⚠️ Failed to play beep sound: {e}")
        else:
            print("⚠️ Alert sound file missing or playsound module not installed.")

# --- Threading for OCR ---

class OCRWorker(threading.Thread):
    def __init__(self):
        super().__init__()
        self.frame_queue = queue.Queue(maxsize=1)  # Only keep latest frame
        self.result_lock = threading.Lock()
        self.latest_result = None  # To store OCR results
        self.running = True

    def run(self):
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            # Process OCR
            poly = detect_card_contour(frame)
            if poly is not None:
                warped = four_point_warp(frame, poly.reshape(-1, 2))
            else:
                warped = frame.copy()

            proc = preprocess_for_ocr(warped)
            full_text = ocr_image(proc)

            aadhaar_num = find_aadhaar_number(full_text)
            name_, dob_, gender_ = find_dob_and_gender_and_name(full_text)
            age_ = calculate_age(dob_) if dob_ else None

            with self.result_lock:
                self.latest_result = {
                    "aadhaar_num": aadhaar_num,
                    "name": name_,
                    "dob": dob_,
                    "gender": gender_,
                    "age": age_,
                    "warped": warped,
                    "full_text": full_text
                }

    def submit_frame(self, frame):
        # Put frame in queue, discard old if full
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        self.frame_queue.put(frame)

    def get_result(self):
        with self.result_lock:
            return self.latest_result

    def stop(self):
        self.running = False

# 6. Main Webcam Loop
def main():
    print(f"Voted Aadhaar record file: {os.path.abspath(VOTED_RECORD_FILE)}")
    voted_aadhaars = load_voted_aadhaars()
    print(f"Loaded {len(voted_aadhaars)} voted Aadhaar numbers.")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    print("Hold your Aadhaar card steady. Press Q to quit.")
    # print("Press 'X' to clear voting records and allow re-voting.")

    mode = "aadhaar_scan"
    frozen_card = None
    aadhaar_number = None
    name = None
    dob = None
    gender = None
    age = None

    ocr_worker = OCRWorker()
    ocr_worker.start()

    last_ocr_time = 0
    OCR_INTERVAL = 0.5  # seconds

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        if mode == "aadhaar_scan":
            current_time = time.time()
            if current_time - last_ocr_time > OCR_INTERVAL:
                # Submit frame for OCR
                ocr_worker.submit_frame(frame.copy())
                last_ocr_time = current_time

            # Get latest OCR result if available
            result = ocr_worker.get_result()
            if result is not None:
                aadhaar_num = result["aadhaar_num"]
                name_ = result["name"]
                dob_ = result["dob"]
                gender_ = result["gender"]
                age_ = result["age"]
                warped = result["warped"]

                if aadhaar_num:
                    aadhaar_key = aadhaar_num.replace(" ", "")
                    if aadhaar_key in voted_aadhaars:
                        # Play alert sound file or beep
                        play_alert_sound()

                        print(f"❌ Multiple voting attempt detected for Aadhaar: {aadhaar_num}")
                        cv2.putText(display, "⚠️ Multiple voting attempt detected! Access denied.",
                                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                        cv2.putText(display, "Voting more than once is a crime under election law.",
                                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        cv2.imshow("Aadhaar Scanner", display)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord('q'), ord('Q')):
                            print("Exiting...")
                            break
                        continue

                    print(f"✅ Aadhaar detected: {aadhaar_num}")
                    print(f"   Name: {name_ if name_ else 'Unknown'}")
                    print(f"   DOB: {dob_ if dob_ else 'Unknown'}")
                    print(f"   Gender: {gender_ if gender_ else 'Unknown'}")
                    print(f"   Age: {age_ if age_ is not None else 'Unknown'}")

                    if age_ is not None and age_ >= 18:
                        print("✅ Eligible to vote. Switching to face capture mode.")
                        frozen_card = warped.copy()
                        aadhaar_number = aadhaar_num
                        name = name_ if name_ else "Unknown"
                        dob = dob_ if dob_ else "Unknown"
                        gender = gender_ if gender_ else "Unknown"
                        age = age_
                        mode = "face_capture"
                        print("Press 'c' to capture face, 'r' to retry Aadhaar scan, 'q' to quit.")
                    else:
                        print("❌ Not eligible to vote (Age < 18). Please try again with valid Aadhaar.")
                        cv2.putText(display, "Not eligible to vote (Age < 18). Show valid Aadhaar.",
                                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(display, "Show Aadhaar card clearly. Press Q to quit.",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(display, "Show Aadhaar card clearly. Press Q to quit.",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Aadhaar Scanner", display)

        elif mode == "face_capture":
            face_img, face_rect = capture_face(frame)
            if face_img is not None:
                (x, y, w, h) = face_rect
                cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(display, "Face detected - Press 'c' to capture",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(display, "No face detected - Adjust position",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Face Capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q')):
            print("Exiting...")
            break

        # Clear voting record on 'x' key press
        if key in (ord('x'), ord('X')):
            if os.path.exists(VOTED_RECORD_FILE):
                os.remove(VOTED_RECORD_FILE)
            voted_aadhaars.clear()
            print("🗑️ Voting record cleared. All voters can vote again.")

        if mode == "face_capture":
            if key in (ord('r'), ord('R')):
                print("Retrying Aadhaar scan...")
                mode = "aadhaar_scan"
                frozen_card = None
                aadhaar_number = None
                name = None
                dob = None
                gender = None
                age = None
            elif key == ord('c'):
                if face_img is not None and aadhaar_number is not None:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    os.makedirs("output", exist_ok=True)
                    aadhaar_img_path = f"output/aadhaar_{aadhaar_number.replace(' ', '')}_{ts}.png"

                    face_img_path = f"output/face_{aadhaar_number.replace(' ', '')}_{ts}.png"

                    cv2.imwrite(aadhaar_img_path, frozen_card)
                    cv2.imwrite(face_img_path, face_img)

                    append_capture_to_csv(
                        aadhaar_number=aadhaar_number,
                        name=name,
                        dob=dob,
                        gender=gender,
                        age=age,
                        aadhaar_img_path=aadhaar_img_path,
                        face_img_path=face_img_path
                    )

                    add_voted_aadhaar(aadhaar_number)
                    voted_aadhaars.add(aadhaar_number.replace(" ", ""))

                    print(f"💾 Saved Aadhaar image: {aadhaar_img_path}")
                    print(f"💾 Saved Face image: {face_img_path}")
                    print("✅ Capture complete. Restarting Aadhaar scan...")

                    mode = "aadhaar_scan"
                    frozen_card = None
                    aadhaar_number = None
                    name = None
                    dob = None
                    gender = None
                    age = None
                else:
                    print("⚠️ No face detected to capture.")

    # Cleanup
    ocr_worker.stop()
    ocr_worker.join()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
