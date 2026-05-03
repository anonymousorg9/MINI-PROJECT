"""
AttendAI Face Recognition Engine
Pure numpy LBP — no cv2.face required.
"""

import cv2
import numpy as np
import json
from datetime import datetime
from pathlib import Path

BASE_DIR    = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR  = BASE_DIR / "models"
RECORDS_DIR = BASE_DIR / "attendance_records"
for d in [DATASET_DIR, MODELS_DIR, RECORDS_DIR]:
    d.mkdir(exist_ok=True)

MODEL_PATH     = MODELS_DIR / "face_model.npz"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

model_trained   = False
label_map: dict = {}
name_to_label: dict = {}
_train_features = None
_train_labels   = None
CONFIDENCE_THRESHOLD = 55


def _fast_lbp(gray):
    h, w = gray.shape
    lbp = np.zeros((h-2, w-2), dtype=np.uint8)
    offsets = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    center = gray[1:-1, 1:-1]
    for k,(di,dj) in enumerate(offsets):
        nb = gray[1+di:h-1+di, 1+dj:w-1+dj]
        lbp |= np.uint8(1<<k) * (nb >= center).astype(np.uint8)
    return lbp


def extract_lbp_feature(gray, grid=7):
    lbp = _fast_lbp(gray)
    h, w = lbp.shape
    gh, gw = h//grid, w//grid
    feats = []
    for gi in range(grid):
        for gj in range(grid):
            cell = lbp[gi*gh:(gi+1)*gh, gj*gw:(gj+1)*gw]
            hist,_ = np.histogram(cell.ravel(), bins=256, range=(0,256))
            hist = hist.astype(np.float32)/(hist.sum()+1e-7)
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def _chi2_distances(query, db):
    diff = (query - db)**2
    return (diff / (query + db + 1e-7)).sum(axis=1)


def preprocess_face(img, size=100):
    if len(img.shape)==3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    resized = cv2.resize(gray, (size,size), interpolation=cv2.INTER_LANCZOS4)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(resized)


def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
    return list(faces) if len(faces)>0 else []


def augment_face(face):
    h, w = face.shape
    cx, cy = w//2, h//2
    variants = [face]
    variants.append(cv2.convertScaleAbs(face, alpha=1.35, beta=25))
    variants.append(cv2.convertScaleAbs(face, alpha=0.65, beta=-20))
    for angle in [-12,12,-6,6]:
        M = cv2.getRotationMatrix2D((cx,cy), angle, 1.0)
        variants.append(cv2.warpAffine(face,M,(w,h),borderMode=cv2.BORDER_REPLICATE))
    variants.append(cv2.flip(face,1))
    variants.append(cv2.GaussianBlur(face,(3,3),0.8))
    return variants


def get_all_students():
    students = []
    for d in sorted(DATASET_DIR.iterdir()):
        if d.is_dir():
            mp = d/"meta.json"
            if mp.exists():
                with open(mp) as f:
                    meta = json.load(f)
                meta["photo_count"] = len(list(d.glob("*.jpg")))
                students.append(meta)
    return students


def save_face_photo(student_id, name, frame):
    student_dir = DATASET_DIR/student_id
    student_dir.mkdir(exist_ok=True)
    mp = student_dir/"meta.json"
    if not mp.exists():
        with open(mp,"w") as f:
            json.dump({"id":student_id,"name":name,"registered_at":datetime.now().isoformat()},f)
    faces = detect_faces(frame)
    if len(faces)==0:
        return {"success":False,"message":"No face detected — ensure good lighting and face the camera"}
    if len(faces)>1:
        return {"success":False,"message":f"{len(faces)} faces detected — register one person at a time"}
    x,y,w,h = faces[0]
    pad = int(min(w,h)*0.15)
    x1,y1 = max(0,x-pad), max(0,y-pad)
    x2,y2 = min(frame.shape[1],x+w+pad), min(frame.shape[0],y+h+pad)
    crop = frame[y1:y2,x1:x2]
    processed = preprocess_face(crop)
    existing = list(student_dir.glob("*.jpg"))
    base_idx = len(existing)
    variants = augment_face(processed)
    for i,v in enumerate(variants):
        cv2.imwrite(str(student_dir/f"face_{base_idx:04d}_{i}.jpg"), v)
    total = len(list(student_dir.glob("*.jpg")))
    raw = total//len(variants)
    return {"success":True,"count":total,"raw_captures":raw,
            "message":f"Photo {raw} saved ({len(variants)} augments). Total: {total} images."}


def train_model():
    global model_trained,label_map,name_to_label,_train_features,_train_labels
    feats_list,labels_list = [],[]
    label_map,name_to_label = {},{}
    cur = 0
    students = get_all_students()
    if not students:
        return {"success":False,"message":"No students in dataset. Register students first."}
    trained = 0
    for s in students:
        sid,sname = s["id"],s["name"]
        imgs = list((DATASET_DIR/sid).glob("*.jpg"))
        if len(imgs)<5: continue
        label_map[cur]={"id":sid,"name":sname}
        name_to_label[sid]=cur
        for p in imgs:
            img = cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img,(100,100))
                feats_list.append(extract_lbp_feature(img))
                labels_list.append(cur)
        cur+=1; trained+=1
    if not feats_list:
        return {"success":False,"message":"Not enough data. Capture at least 3 photos per student."}
    _train_features = np.array(feats_list,dtype=np.float32)
    _train_labels   = np.array(labels_list,dtype=np.int32)
    np.savez_compressed(str(MODEL_PATH),features=_train_features,labels=_train_labels)
    with open(LABEL_MAP_PATH,"w") as f:
        json.dump(label_map,f,indent=2)
    model_trained = True
    return {"success":True,"students":trained,"total_images":len(feats_list),
            "feature_dims":int(_train_features.shape[1]),
            "message":f"Trained: {trained} students · {len(feats_list)} images · {_train_features.shape[1]}D features"}


def load_model():
    global model_trained,label_map,name_to_label,_train_features,_train_labels
    if not MODEL_PATH.exists() or not LABEL_MAP_PATH.exists():
        return False
    try:
        data = np.load(str(MODEL_PATH))
        _train_features = data["features"].astype(np.float32)
        _train_labels   = data["labels"].astype(np.int32)
        with open(LABEL_MAP_PATH) as f:
            raw = json.load(f)
        label_map     = {int(k):v for k,v in raw.items()}
        name_to_label = {v["id"]:k for k,v in label_map.items()}
        model_trained = True
        return True
    except Exception as e:
        print(f"[AttendAI] Load failed: {e}")
        return False


def recognize_frame(frame):
    if not model_trained or _train_features is None:
        return []
    results = []
    faces = detect_faces(frame)
    gray_full = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    for (x,y,w,h) in faces:
        crop = cv2.resize(gray_full[y:y+h,x:x+w],(100,100))
        clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
        crop = clahe.apply(crop)
        query = extract_lbp_feature(crop)
        dists = _chi2_distances(query,_train_features)
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        pred_label = int(_train_labels[best_idx])
        confidence = max(0.0, 100.0-(best_dist/CONFIDENCE_THRESHOLD)*100)
        known = best_dist < CONFIDENCE_THRESHOLD
        if known and pred_label in label_map:
            info = label_map[pred_label]
            results.append({"bbox":[int(x),int(y),int(w),int(h)],"student_id":info["id"],"name":info["name"],
                             "confidence":round(confidence,1),"distance":round(best_dist,2),"known":True})
        else:
            results.append({"bbox":[int(x),int(y),int(w),int(h)],"student_id":None,"name":"Unknown",
                             "confidence":round(confidence,1),"distance":round(best_dist,2),"known":False})
    return results


class AttendanceSession:
    def __init__(self,session_id,subject):
        self.session_id=session_id; self.subject=subject
        self.start_time=datetime.now(); self.frame_count=0
        self.detection_log={}; self.unknown_count=0; self.finalized=False

    def update(self,recognitions):
        self.frame_count+=1
        for r in recognitions:
            if r["known"] and r["student_id"]:
                sid=r["student_id"]
                if sid not in self.detection_log: self.detection_log[sid]=[]
                self.detection_log[sid].append({"frame":self.frame_count,"confidence":r["confidence"]})
            else:
                self.unknown_count+=1

    def get_status(self,sid):
        dets=self.detection_log.get(sid,[])
        if not dets: return "absent"
        ratio=len(dets)/max(self.frame_count,1)
        return "present" if ratio>=0.30 else "partial" if ratio>=0.10 else "absent"

    def get_summary(self,all_students):
        rows=[]
        for s in all_students:
            sid=s["id"]; dets=self.detection_log.get(sid,[])
            avg_conf=round(float(np.mean([d["confidence"] for d in dets])),1) if dets else 0.0
            rows.append({"id":sid,"name":s["name"],"status":self.get_status(sid),
                         "detection_count":len(dets),"total_frames":self.frame_count,
                         "detection_ratio":round(len(dets)/max(self.frame_count,1)*100,1),
                         "avg_confidence":avg_conf,"first_seen_frame":dets[0]["frame"] if dets else None})
        return {"session_id":self.session_id,"subject":self.subject,
                "start_time":self.start_time.isoformat(),"total_frames":self.frame_count,
                "unknown_detections":self.unknown_count,"students":rows}

    def export_csv(self,all_students):
        s=self.get_summary(all_students)
        lines=["Student ID,Name,Status,Detection Count,Total Frames,Detection %,Avg Confidence"]
        for r in s["students"]:
            lines.append(f"{r['id']},{r['name']},{r['status']},{r['detection_count']},{r['total_frames']},{r['detection_ratio']}%,{r['avg_confidence']}")
        return "\n".join(lines)

load_model()
