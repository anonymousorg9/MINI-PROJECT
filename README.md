# AttendAI — Facial Recognition Attendance System

A fully local, real-time attendance system using your webcam and OpenCV LBPH
face recognition. No cloud, no internet required after installation.

---

## Requirements

- Python 3.9 or newer
- A webcam (built-in laptop cam or USB camera)
- ~200 MB disk space

---

## Setup (one-time)

```bash
# 1. Install dependencies
pip install opencv-python flask numpy scikit-learn

# 2. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

---

## How to Use

### Step 1 — Register Students
1. Click the **"Register Students"** tab
2. Enter the student's ID (e.g. `CS2101`) and Full Name
3. Have the student sit in front of the camera
4. Click **"Capture Photo"** 5–10 times:
   - Look straight for 2–3 captures
   - Turn slightly left, then right
   - Try different lighting if possible
5. Repeat for every student
6. Click **"Train Recognition Model"** after all students are registered

### Step 2 — Take Attendance
1. Go to **"Live Session"** tab
2. Enter the subject name (e.g. `Machine Learning - CS401`)
3. Click **"Start Session"**
4. The camera will automatically detect and recognize faces in real-time
5. Temporal aggregation: students are marked **Present** if detected in ≥30% of frames
6. Click **"Finalize Session"** to save the record

### Step 3 — Export Records
- Finalized sessions are saved as CSV + JSON in `attendance_records/`
- Use the **"Records"** tab to browse past sessions

---

## How It Works

### Face Detection
Uses OpenCV's Haar Cascade classifier (`haarcascade_frontalface_default.xml`)
to detect faces in each camera frame.

### Face Recognition
Uses OpenCV's **LBPH (Local Binary Pattern Histogram)** recognizer:
- Divides face into a grid of cells
- Computes LBP histogram per cell
- Compares against trained histograms using chi-square distance
- Threshold: distance < 80 = recognized

### Dataset Augmentation
Each captured photo generates 6 variants:
- Original, Brighter, Darker, Rotated -10°, Rotated +10°, Horizontally flipped

### Temporal Aggregation (Union Logic)
- Detection ratio = frames_detected / total_frames
- ≥ 30% → Present
- 10–30% → Partial (late arrival / brief absence)
- < 10% → Absent

---

## Accuracy Tips

| Situation | Recommendation |
|-----------|---------------|
| Poor lighting | Add more photos under similar lighting |
| Glasses/no glasses variation | Register with AND without glasses |
| False matches | Lower CONFIDENCE_THRESHOLD in face_engine.py |
| Missed detections | Raise CONFIDENCE_THRESHOLD |
| Profile faces not detected | Use haarcascade_profileface.xml for side views |

---

## File Structure

```
attendai/
├── app.py              ← Flask server (run this)
├── face_engine.py      ← Detection, recognition, session logic
├── requirements.txt
├── README.md
├── dataset/            ← Face photos per student (auto-created)
│   └── CS2101/
│       ├── meta.json
│       ├── face_0000_0.jpg
│       └── ...
├── models/             ← Trained LBPH model (auto-created)
│   ├── face_model.yml
│   └── label_map.json
├── attendance_records/ ← Session exports (auto-created)
│   └── 20250421_143022_Machine_Learning.csv
└── templates/
    └── index.html      ← Web UI
```

---

## Troubleshooting

**Camera not working**: Make sure no other app is using the webcam.
Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `app.py`.

**"No face detected"**: Ensure good lighting and face the camera directly.

**Low accuracy**: Register more photos (aim for 10+ per person).

**Port 5000 in use**: Change `port=5000` to `port=8080` in `app.py`.
