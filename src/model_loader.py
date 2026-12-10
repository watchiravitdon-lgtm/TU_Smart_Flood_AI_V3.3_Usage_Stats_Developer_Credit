"""โหลดโมเดลแบบปลอดภัย: ถ้าไฟล์ .pkl สร้างจาก scikit-learn/numpy คนละเวอร์ชันกับที่ใช้รัน
(เช่น TypeError ใน sklearn.tree._tree.Tree.__cinit__) จะเทรนใหม่จาก data/flood_data.csv อัตโนมัติ"""
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

MODEL_PATH = Path("models/flood_model.pkl")
DATA_PATH = Path("data/flood_data.csv")
FEATURES = ["Rainfall_1h_mm", "Rainfall_24h_mm", "Rainfall_3d_mm", "Rainfall_7d_mm",
            "Water_Level_m", "Water_Trend_m", "Humidity_percent", "Temperature_C",
            "Max_Situation_Level", "Overbank_Count", "Warning_Station_Count",
            "Critical_Station_Count"]


def _ensure_data():
    """ถ้าไม่มีชุดข้อมูลสังเคราะห์ ให้สร้างด้วย generate_data.py"""
    if DATA_PATH.exists():
        return
    import runpy
    runpy.run_path("generate_data.py")


def train_and_save(verbose=False):
    _ensure_data()
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df["Risk"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=2,
                                   random_state=42, class_weight="balanced_subsample", n_jobs=-1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred, labels=["LOW", "MEDIUM", "HIGH"])
    bundle = {"model": model, "features": FEATURES, "classes": list(model.classes_),
              "accuracy": acc, "confusion_matrix": cm.tolist(), "version": "3.3",
              "sklearn_version": sklearn.__version__, "numpy_version": np.__version__}
    if verbose:
        print(f"Accuracy: {acc:.4f}")
        print(cm)
    try:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    except OSError:
        pass  # เช่น filesystem อ่านอย่างเดียว — ยังใช้โมเดลในหน่วยความจำได้
    return bundle


def load_bundle():
    """คืนค่า bundle ของโมเดล โดยเทรนใหม่เมื่อโหลดไฟล์เดิมไม่ได้หรือเวอร์ชันไม่ตรง"""
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # InconsistentVersionWarning -> ถือว่าใช้ไม่ได้
                bundle = joblib.load(MODEL_PATH)
            if bundle.get("sklearn_version", sklearn.__version__) == sklearn.__version__:
                bundle["model"].predict(pd.DataFrame([{f: 0.0 for f in bundle["features"]}]))
                return bundle
        except Exception:
            pass
    return train_and_save()
