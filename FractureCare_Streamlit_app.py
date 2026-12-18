# FractureCare — standalone Streamlit application
# Models are downloaded from a Hugging Face Hub repository.
import os, sys, io, uuid, json, base64, sqlite3, smtplib, math, html, traceback, secrets, urllib.parse, shutil
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from email.message import EmailMessage

import numpy as np
import requests
import yaml
import tensorflow as tf
import streamlit as st
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import qrcode
from gtts import gTTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

st.set_page_config(page_title="FractureCare", page_icon="🦴", layout="wide")

def setting(name, default=""):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

# ---------- Hugging Face model configuration ----------
# Lines 41–45

HF_REPO_ID = setting("HF_REPO_ID", "Dharshiny1903/FinalProject")
HF_TOKEN = setting("HF_TOKEN", "")

HF_MODEL1_FILE = setting("HF_MODEL1_FILE", "bone_fractureharini.h5")
HF_MODEL2_FILE = setting("HF_MODEL2_FILE", "bone_fracturedharsh.h5")
HF_MODEL3_FILE = setting("HF_MODEL3_FILE", "bone_fracturedharshbin.h5")

@st.cache_resource(show_spinner="Downloading and loading FractureCare AI models from Hugging Face...")
def load_fracturecare_models(repo_id, token, file1, file2, file3):
    if not repo_id or "YOUR_HUGGINGFACE" in repo_id:
        raise ValueError("Set HF_REPO_ID in Streamlit Secrets to your Hugging Face model repository, e.g. username/repository.")
    paths = []
    for filename in (file1, file2, file3):
        paths.append(hf_hub_download(repo_id=repo_id, filename=filename, token=token or None))
    loaded = [tf.keras.models.load_model(path, compile=False) for path in paths]
    m1, m2, m3 = loaded
    if int(m1.output_shape[-1]) != 4:
        raise ValueError(f"{file1} should be the 4-class model; output shape is {m1.output_shape}")
    if int(m2.output_shape[-1]) != 3:
        raise ValueError(f"{file2} should be the 3-class body-part model; output shape is {m2.output_shape}")
    if int(m3.output_shape[-1]) != 1:
        raise ValueError(f"{file3} should be the binary sigmoid model; output shape is {m3.output_shape}")
    return m1, m2, m3

try:
    model1, model2, model3 = load_fracturecare_models(
        HF_REPO_ID, HF_TOKEN, HF_MODEL1_FILE, HF_MODEL2_FILE, HF_MODEL3_FILE
    )
except Exception as model_error:
    st.error(f"Unable to load the three H5 models: {type(model_error).__name__}: {model_error}")
    st.info("Add HF_REPO_ID (and HF_TOKEN if the repository is private) under Streamlit app Settings → Secrets. Check the three HF filenames too.")
    st.stop()

model = model1
body_model = model2
binary_model = model3

if int(model.output_shape[-1]) != 4:
    st.error("The first model must have 4 output classes."); st.stop()
if int(body_model.output_shape[-1]) != 3:
    st.error("The second model must have 3 output classes."); st.stop()
if int(binary_model.output_shape[-1]) != 1:
    st.error("The third model must have one sigmoid output."); st.stop()

BINARY_CLASS_0_LABEL = setting("BINARY_CLASS_0_LABEL", "Normal")
BINARY_CLASS_1_LABEL = setting("BINARY_CLASS_1_LABEL", "Fractured")
BINARY_THRESHOLD = float(setting("BINARY_THRESHOLD", "0.50"))

# ---------- FRACATLAS LOCALIZATION + GRAD-CAM ----------
# The fracdet package is installed by requirements.txt. The two evaluated
# checkpoints are downloaded from Hugging Face and verified by FracturePipeline
# against the SHA-256 hashes and provenance in configs/serve.yaml.
FRACATLAS_HF_REPO = setting(
    "FRACATLAS_HF_REPO", "akinchanJain7/fracture-detection-model"
)
FRACATLAS_CLASSIFIER_FILE = "classifier_convnext_tiny_s44.pt"
FRACATLAS_DETECTOR_FILE = "detector_s42_best.pt"
FRACATLAS_CONFIG_URL = (
    "https://raw.githubusercontent.com/Akinchan-Jain-7/"
    "fracatlas-fracture-detection/main/configs/serve.yaml"
)
FRACATLAS_ASSET_DIR = setting("FRACATLAS_ASSET_DIR", "assets/fracatlas")
FRACATLAS_MODEL_DIR = os.path.join(FRACATLAS_ASSET_DIR, "fracdet_models")
FRACATLAS_CONFIG_PATH = os.path.join(FRACATLAS_ASSET_DIR, "serve.yaml")

@st.cache_resource(show_spinner="Downloading and loading FracAtlas localization and Grad-CAM models...")
def load_fracatlas_pipeline(repo_id, token, asset_dir):
    """Download the official FracAtlas config/checkpoints and load fracdet once."""
    # Import lazily so the three TensorFlow H5 models remain usable if the
    # optional PyTorch package cannot be installed in the deployment runtime.
    from fracdet.serve.pipeline import FracturePipeline

    model_dir = os.path.join(asset_dir, "fracdet_models")
    config_path = os.path.join(asset_dir, "serve.yaml")
    os.makedirs(model_dir, exist_ok=True)

    # Keep the exact two files expected by the official serve.yaml.
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=[FRACATLAS_CLASSIFIER_FILE, FRACATLAS_DETECTOR_FILE],
        local_dir=model_dir,
        token=token or None,
    )

    # Fetch the serving config from the same official source repository.
    response = requests.get(FRACATLAS_CONFIG_URL, timeout=30)
    response.raise_for_status()
    config_text = response.text
    if not config_text.strip():
        raise RuntimeError("FracAtlas serve.yaml download returned an empty file.")
    with open(config_path, "w", encoding="utf-8") as config_file:
        config_file.write(config_text)

    with open(config_path, "r", encoding="utf-8") as config_file:
        fracatlas_config = yaml.safe_load(config_file)
    if not isinstance(fracatlas_config, dict) or "classifier" not in fracatlas_config or "detector" not in fracatlas_config:
        raise ValueError("Downloaded FracAtlas serve.yaml is missing classifier/detector configuration.")

    # from_dir verifies checkpoint hashes and training provenance before loading.
    return FracturePipeline.from_dir(model_dir, cfg=fracatlas_config, device="cpu")

hf_pipeline = None
FRACATLAS_LOAD_ERROR = None
try:
    hf_pipeline = load_fracatlas_pipeline(
        FRACATLAS_HF_REPO, HF_TOKEN, FRACATLAS_ASSET_DIR
    )
except Exception as localization_error:
    FRACATLAS_LOAD_ERROR = f"{type(localization_error).__name__}: {localization_error}"
    print(f"FracAtlas localization/Grad-CAM unavailable: {FRACATLAS_LOAD_ERROR}")

# Store app data in a local folder. Streamlit Community Cloud local disk is ephemeral;
# use a persistent external database/object store before real patient deployment.
DATA = setting("FRACTURECARE_DATA_DIR", "data")
os.makedirs(DATA, exist_ok=True)
UPLOAD_DIR = os.path.join(DATA, "patient_xrays")
PHOTO_DIR = os.path.join(DATA, "patient_photos")
REPORT_DIR = os.path.join(DATA, "patient_reports")
DATABASE = os.path.join(DATA, "patients.db")
IMG_SIZE = 224
for folder in (UPLOAD_DIR, PHOTO_DIR, REPORT_DIR):
    os.makedirs(folder, exist_ok=True)

CLASS_NAMES = ["Augmented_Comminuted", "Augmented_Simple", "Orginal_Comminuted", "Orginal_Simple"]
BODY_PART_CLASSES = ["XR_ELBOW", "XR_FINGER", "XR_FOREARM"]
MULTI_CLASS_NAMES = BODY_PART_CLASSES

def get_connection():
    return sqlite3.connect(DATABASE)

COLS = {"name": "TEXT", "age": "INTEGER", "height": "REAL", "weight": "REAL", "bmi": "REAL",
        "blood_group": "TEXT", "gender": "TEXT", "email": "TEXT", "phone": "TEXT",
        "location": "TEXT", "prediction": "TEXT", "confidence": "REAL", "xray": "TEXT",
        "date": "TEXT", "hf_probability": "REAL", "hf_flagged": "INTEGER",
        "hf_boxes": "TEXT", "photo": "TEXT", "body_part": "TEXT", "body_part_conf": "REAL",
        "diabetes": "TEXT", "hba1c": "REAL", "blood_pressure": "TEXT",
        "bp_control": "TEXT", "previous_fracture": "TEXT", "smoking": "TEXT",
        "alcohol": "TEXT", "fracture_date": "TEXT", "current_treatment": "TEXT",
        "surgery_history": "TEXT", "followup_details": "TEXT", "hybrid_summary": "TEXT",
        "binary_status": "TEXT", "binary_confidence": "REAL"}

def init_database():
    conn = get_connection(); c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS patients (id INTEGER PRIMARY KEY AUTOINCREMENT, "
              + ", ".join(f"{k} {v}" for k, v in COLS.items()) + ")")
    c.execute("PRAGMA table_info(patients)")
    existing = {r[1] for r in c.fetchall()}
    for col, t in COLS.items():
        if col not in existing:
            c.execute(f"ALTER TABLE patients ADD COLUMN {col} {t}")
    conn.commit(); conn.close()

init_database()

# ---------- HELPERS ----------
def esc(x):
    return html.escape(str(x if x is not None else ""))

def calculate_bmi(h, w):
    if h is None or w is None: return None
    h, w = float(h), float(w)
    return round(w / ((h / 100) ** 2), 2) if h > 0 and w > 0 else None

def healing_risk(age, bmi, pred):
    score, why = 0, []
    age = float(age or 0)
    if age >= 60: score += 2; why.append("age 60+")
    elif age >= 45: score += 1; why.append("age 45+")
    if bmi:
        if float(bmi) >= 30: score += 2; why.append("obesity (BMI 30+)")
        elif float(bmi) < 18.5: score += 1; why.append("underweight (BMI < 18.5)")
    comm = "comminuted" in (pred or "").lower()
    if comm: score += 2; why.append("comminuted pattern")
    lo = (12 if comm else 6) + score
    level = "LOW" if score <= 1 else "MEDIUM" if score <= 3 else "HIGH"
    return level, f"{lo}-{lo + 4} weeks", why

# ---- INNOVATION 1: AI Agreement Check (safety net when the two models disagree) ----
def agreement_check(conf, hf):
    notes = []
    prob = float(hf["probability"]) * 100
    if float(conf) < 70:
        notes.append("Classifier confidence is below 70%.")
    if not hf["flagged"]:
        notes.append("Localization AI did not flag any fracture region, but the classifier gave a fracture class. The two models disagree.")
    elif prob < 60:
        notes.append(f"Localization fracture probability is only {prob:.0f}%.")
    if notes:
        return "⚠️ REVIEW NEEDED - get a doctor to check this X-ray", notes
    return "✅ MODELS AGREE", ["Classifier confidence is high and the localization AI flagged a fracture region."]

def _prepare_for_model(img, keras_model):
    """Resize and scale an uploaded X-ray to the model's declared input shape."""
    shape = keras_model.input_shape
    if isinstance(shape, list) or len(shape) != 4:
        raise ValueError(f"Only single-input channels-last models are supported: {shape}")
    _, h, w, ch = shape
    h, w = int(h or 224), int(w or 224)
    ch = int(ch or 3)
    if ch == 1:
        im = img.convert("L").resize((w, h))
        arr = np.asarray(im, dtype=np.float32)[..., None]
    elif ch == 3:
        im = img.convert("RGB").resize((w, h))
        arr = np.asarray(im, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported model channel count: {ch}")
    # Both supplied models were prepared for pixel values scaled to [0, 1].
    return np.expand_dims(arr / 255.0, axis=0)

def _to_probabilities(raw):
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Model returned non-finite values.")
    if np.any(raw < 0) or np.any(raw > 1):
        exp = np.exp(raw - np.max(raw))
        return exp / np.sum(exp)
    total = float(np.sum(raw))
    if total <= 0:
        raise ValueError("Model returned zero probabilities.")
    return raw / total

def create_hybrid_summary(patient, prediction, confidence, hf_result, body_label, body_conf):
    """English + Tamil patient-specific summary; combines CNN output and localization heatmap evidence."""
    hf_pct = float(hf_result.get("probability", 0.0)) * 100
    flagged = bool(hf_result.get("flagged"))
    comminuted = "comminuted" in str(prediction).lower()
    pattern_en = "comminuted fracture pattern" if comminuted else "simple fracture pattern"
    pattern_ta = "பல துண்டுகளாக உடைந்திருக்கக்கூடிய முறிவு" if comminuted else "எளிய முறிவு இருக்கக்கூடிய அமைப்பு"
    heat_en = ("The localization model flagged a region and produced a Grad-CAM heatmap for visual review."
               if flagged else "The localization model did not flag a region; the heatmap should be reviewed carefully.")
    heat_ta = ("Localization model ஒரு பகுதியைக் குறித்துள்ளது; Grad-CAM heatmap-ஐ மருத்துவர் பார்வையிட வேண்டும்."
               if flagged else "Localization model தெளிவான பகுதியைக் குறிக்கவில்லை; heatmap-ஐ கவனமாக மருத்துவர் பார்வையிட வேண்டும்.")
    medical = [
        f"Diabetes: {patient.get('diabetes') or 'Not provided'}",
        f"HbA1c: {patient.get('hba1c') if patient.get('hba1c') is not None else 'Not provided'}",
        f"Blood pressure: {patient.get('blood_pressure') or 'Not provided'}",
        f"BP control / medication: {patient.get('bp_control') or 'Not provided'}",
        f"Previous fracture: {patient.get('previous_fracture') or 'Not provided'}",
        f"Smoking: {patient.get('smoking') or 'Not provided'}; Alcohol: {patient.get('alcohol') or 'Not provided'}",
        f"Fracture date: {patient.get('fracture_date') or 'Not provided'}",
        f"Current treatment: {patient.get('current_treatment') or 'Not provided'}",
        f"Surgery history: {patient.get('surgery_history') or 'Not provided'}",
        f"Follow-up: {patient.get('followup_details') or 'Not provided'}"
    ]
    return (
        f"ENGLISH — Patient {patient.get('name')}, age {patient.get('age')}: "
        f"the 4-class CNN predicts **{prediction}** with **{confidence:.2f}%** confidence "
        f"({pattern_en}). The 3-class body-part model predicts the body-part category **{pretty_part(body_label)}** "
        f"with **{body_conf:.2f}%** confidence; this model does not predict fracture-positive/negative status. The localization model estimates "
        f"**{hf_pct:.2f}%** fracture probability; flagged: **{flagged}**. {heat_en} "
        f"Patient history is considered below; it is contextual information and does not alter the model prediction.\n\n"
        f"PATIENT HISTORY — " + " | ".join(medical) +
        f"\n\nTAMIL — நோயாளி {patient.get('name')}, வயது {patient.get('age')}: "
        f"4 வகுப்பு CNN மாதிரி **{prediction}** என **{confidence:.2f}%** நம்பகத்தன்மையுடன் கணித்துள்ளது. "
        f"உடல் பகுதி மாதிரி **{pretty_part(body_label)}** என **{body_conf:.2f}%** நம்பகத்தன்மையுடன் கணித்துள்ளது. "
        f"Localization மாதிரியின் fracture probability **{hf_pct:.2f}%**; குறிக்கப்பட்டதா: **{('ஆம்' if flagged else 'இல்லை')}**. "
        f"{pattern_ta}. {heat_ta} நோயாளியின் மருத்துவ வரலாறு மருத்துவர் மதிப்பீட்டிற்கு உதவும் தகவலாக மட்டும் சேர்க்கப்பட்டுள்ளது. "
        f"இது மருத்துவ diagnosis அல்ல; orthopaedic மருத்துவரை அணுகவும்."
    )

def predict_image(img):
    if img is None:
        raise ValueError("Please upload an X-ray image.")
    arr = _prepare_for_model(img, model)
    raw = model.predict(arr, verbose=0)[0]
    probs_arr = _to_probabilities(raw)
    if len(probs_arr) != len(CLASS_NAMES):
        raise ValueError(f"Expected 4 classification outputs, received {len(probs_arr)}.")
    idx = int(np.argmax(probs_arr))
    probs = {CLASS_NAMES[i]: round(float(probs_arr[i]) * 100, 2) for i in range(len(CLASS_NAMES))}
    return CLASS_NAMES[idx], round(float(probs_arr[idx]) * 100, 2), probs

def predict_fracture_status(img):
    """Binary model: sigmoid output represents class index 1 probability."""
    if img is None:
        raise ValueError("Please upload an X-ray image.")
    arr = _prepare_for_model(img, binary_model)
    raw = np.asarray(binary_model.predict(arr, verbose=0)).reshape(-1)
    if raw.size != 1 or not np.isfinite(raw[0]):
        raise ValueError(f"Expected one finite sigmoid output; received {raw}.")
    class1_score = float(np.clip(raw[0], 0.0, 1.0))
    class0_score = 1.0 - class1_score
    class1_idx = 1 if class1_score >= BINARY_THRESHOLD else 0
    label = BINARY_CLASS_1_LABEL if class1_idx == 1 else BINARY_CLASS_0_LABEL
    confidence = class1_score if class1_idx == 1 else class0_score
    return {
        "status": label,
        "confidence": round(confidence * 100, 2),
        "class_0_label": BINARY_CLASS_0_LABEL,
        "class_0_probability": round(class0_score * 100, 2),
        "class_1_label": BINARY_CLASS_1_LABEL,
        "class_1_probability": round(class1_score * 100, 2),
        "threshold": BINARY_THRESHOLD
    }

def run_extra_models(img):
    # Kept for compatibility with earlier notebook helper calls.
    return detect_body_part(img)[0]

def pretty_part(label):
    if not label:
        return "Unknown"
    return str(label).replace("XR_", "").replace("_", " ").title()

BP_THRESHOLD = 0  # Always show the best of the 3 trained body-part classes.

def detect_body_part(img):
    if img is None:
        raise ValueError("Please upload an X-ray image.")
    arr = _prepare_for_model(img, body_model)
    raw = body_model.predict(arr, verbose=0)[0]
    probs_arr = _to_probabilities(raw)
    if len(probs_arr) != len(MULTI_CLASS_NAMES):
        raise ValueError(f"Expected 3 body-part outputs, received {len(probs_arr)}.")
    idx = int(np.argmax(probs_arr))
    label = MULTI_CLASS_NAMES[idx]
    conf = round(float(probs_arr[idx]) * 100, 2)
    summary = {
        "3-Class Body Part Model": {
            "label": label,
            "confidence": conf,
            "probs": {MULTI_CLASS_NAMES[i]: round(float(probs_arr[i]) * 100, 2)
                      for i in range(len(MULTI_CLASS_NAMES))}
        },
        "BEST GUESS": {"body_part": pretty_part(label), "confidence": conf}
    }
    return summary, (label, conf)

def bodypart_table_md(summary):
    rows = ["| Model | Predicted Part | Confidence | All probabilities |", "|---|---|---|---|"]
    for n, r in summary.items():
        if n == "BEST GUESS" or not isinstance(r, dict): continue
        if r.get("label") == "ERROR":
            rows.append(f"| {n} | ERROR | - | {r.get('error', '')} |"); continue
        probs = ", ".join(f"{pretty_part(k)}: {v}%" for k, v in r["probs"].items())
        rows.append(f"| {n} | {pretty_part(r['label'])} | {r['confidence']}% | {probs} |")
    return "\n".join(rows)

def analyze_fracture_location(img):
    """Run the official FracAtlas classifier, Grad-CAM and Faster R-CNN detector."""
    if img is None:
        raise ValueError("Please upload an X-ray.")
    if hf_pipeline is None:
        return {
            "probability": 0.0,
            "flagged": False,
            "threshold": 0.096791435,
            "boxes": [],
            "heatmap_layer": "Unavailable",
            "timing_ms": {},
            "heatmap_png": None,
            "localization_available": False,
            "error": FRACATLAS_LOAD_ERROR or "FracAtlas pipeline is not loaded.",
        }

    # The official API accepts raw JPEG/PNG bytes. Use PNG bytes so the image
    # passed to FracAtlas is not altered by a lossy JPEG re-encode.
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    result = hf_pipeline.predict(buf.getvalue())
    if not isinstance(result, dict):
        raise TypeError("FracAtlas predict() did not return a dictionary.")

    required = ("probability", "flagged", "threshold", "boxes", "heatmap_png", "heatmap_layer", "timing_ms")
    missing = [key for key in required if key not in result]
    if missing:
        raise KeyError(f"FracAtlas result is missing required fields: {', '.join(missing)}")

    result["localization_available"] = True
    result["error"] = None
    return result


def draw_fracture_boxes(img, result):
    """Draw FracAtlas normalized (0..1) boxes on a copy of the original X-ray."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    if result.get("localization_available") and result.get("flagged"):
        for box in result.get("boxes", []):
            try:
                x0 = max(0, min(w - 1, round(float(box["x0"]) * w)))
                y0 = max(0, min(h - 1, round(float(box["y0"]) * h)))
                x1 = max(0, min(w - 1, round(float(box["x1"]) * w)))
                y1 = max(0, min(h - 1, round(float(box["y1"]) * h)))
                if x1 <= x0 or y1 <= y0:
                    continue
                score = float(box.get("score", 0.0))
                draw.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=max(3, round(min(w, h) / 180)))
                label = f"Fracture region: {score:.1%}"
                text_y = max(0, y0 - 22)
                draw.text((x0, text_y), label, fill=(255, 40, 40), stroke_width=1, stroke_fill="white")
            except (KeyError, TypeError, ValueError):
                continue
    return out


def generate_gradcam_overlay(img, result):
    """Decode FracAtlas's base64 RGBA heatmap and blend it over the X-ray."""
    heatmap_data = result.get("heatmap_png") if isinstance(result, dict) else None
    if not heatmap_data:
        return img.convert("RGB")
    try:
        if isinstance(heatmap_data, str):
            raw = base64.b64decode(heatmap_data, validate=True)
        elif isinstance(heatmap_data, (bytes, bytearray)):
            raw = bytes(heatmap_data)
        else:
            raise TypeError(f"Unsupported heatmap data type: {type(heatmap_data).__name__}")

        with Image.open(io.BytesIO(raw)) as heat_image:
            heat = heat_image.convert("RGBA")
        original = img.convert("RGBA")
        if heat.size != original.size:
            heat = heat.resize(original.size, Image.Resampling.BILINEAR)
        return Image.alpha_composite(original, heat).convert("RGB")
    except Exception as e:
        print("Grad-CAM overlay failed:", type(e).__name__, e)
        return img.convert("RGB")

def loc_summary(r):
    timing = r.get("timing_ms") or {}
    if isinstance(timing, dict):
        timing_text = {
            "Classifier + Grad-CAM (ms)": timing.get("classifier_and_heatmap", "N/A"),
            "Faster R-CNN detector (ms)": timing.get("detector", "N/A"),
        }
    else:
        timing_text = timing
    summary = {
        "Fracture Probability (%)": round(float(r.get("probability", 0.0)) * 100, 2),
        "Flagged": bool(r.get("flagged", False)),
        "Threshold (%)": round(float(r.get("threshold", 0.0)) * 100, 2),
        "Bounding Boxes": r.get("boxes", []),
        "Grad-CAM Layer": r.get("heatmap_layer", "Unavailable"),
        "Processing Time": timing_text,
        "Localization Available": bool(r.get("localization_available", False)),
    }
    if r.get("error"):
        summary["Localization Error"] = r["error"]
    if r.get("boxes_hidden_reason"):
        summary["Bounding Box Note"] = "Boxes are only displayed when the FracAtlas classifier flags the X-ray."
    return summary

def run_dual_ai(img):
    pred, conf, probs = predict_image(img)
    r = analyze_fracture_location(img)
    return pred, conf, probs, r, loc_summary(r), draw_fracture_boxes(img, r), generate_gradcam_overlay(img, r)

# ---------- PDF ----------
def _fit_image(path, mw, mh):
    with Image.open(path) as im: w, h = im.size
    s = min(mw * mm / w, mh * mm / h)
    return PDFImage(path, width=w * s, height=h * s)

def build_patient_pdf(p, photo_path, xray_path, box_img, heat_img):
    st = getSampleStyleSheet()
    if "FractureCareTamil" in pdfmetrics.getRegisteredFontNames():
        for _style in st.byName.values():
            _style.fontName = "FractureCareTamil"
    pdf = os.path.join(REPORT_DIR, f"report_{p['id']}.pdf")
    bp, hp = os.path.join(REPORT_DIR, f"box_{p['id']}.jpg"), os.path.join(REPORT_DIR, f"heat_{p['id']}.jpg")
    box_img.convert("RGB").save(bp, "JPEG"); heat_img.convert("RGB").save(hp, "JPEG")
    doc = SimpleDocTemplate(pdf, pagesize=A4, leftMargin=15*mm, rightMargin=15*mm, topMargin=15*mm, bottomMargin=15*mm)
    story = [Paragraph("FractureCare - Patient Report", st["Title"]), Spacer(1, 6)]
    hp_ = p.get("hf_probability"); hf_text = f"{hp_*100:.2f}%" if hp_ is not None else "N/A"
    bpart = p.get("body_part")
    bpart_text = esc(f"{pretty_part(bpart)} ({p.get('body_part_conf')}%)") if bpart else "N/A"
    S = lambda v: str(v if v is not None else "")
    rows = [["Patient ID", S(p["id"])], ["Name", Paragraph(esc(p["name"]), st["Normal"])],
            ["Age / Gender", S(f"{p['age']} / {p['gender']}")],
            ["Height / Weight", S(f"{p['height']} cm / {p['weight']} kg")], ["BMI", S(p["bmi"])],
            ["Blood Group", S(p.get("blood_group"))], ["Phone", S(p.get("phone"))],
            ["Location", Paragraph(esc(p.get("location")), st["Normal"])], ["Date", S(p["date"])]]
    details = Table(rows, colWidths=[35*mm, 85*mm])
    details.setStyle(TableStyle([("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                                 ("BACKGROUND", (0,0), (0,-1), colors.whitesmoke), ("FONTSIZE", (0,0), (-1,-1), 9)]))
    photo = PDFImage(photo_path, width=35*mm, height=45*mm) if photo_path and os.path.exists(photo_path) else Paragraph("No photo", st["Normal"])
    header = Table([[details, photo]], colWidths=[128*mm, 45*mm])
    header.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"), ("ALIGN", (1,0), (1,0), "RIGHT")]))
    story.append(header)
    story += [Spacer(1, 10), Paragraph("AI Analysis", st["Heading2"]),
              Paragraph(f"<b>Body Part Detected (best guess):</b> {bpart_text}", st["Normal"]),
              Paragraph(f"<b>Binary fracture screening:</b> {esc(p.get('binary_status', 'N/A'))} ({p.get('binary_confidence', 'N/A')}% confidence)", st["Normal"]),
              Paragraph(f"<b>4-class fracture pattern:</b> {esc(p['prediction'])} ({p['confidence']}%)" if p.get('binary_status') != "Normal" else "<b>4-class fracture pattern:</b> NOT RUN — binary screening predicted Normal", st["Normal"]),
              Paragraph(f"<b>Localization AI Fracture Probability:</b> {hf_text}" if p.get('binary_status') != "Normal" else "<b>Localization AI:</b> NOT RUN — binary screening predicted Normal", st["Normal"]),
              Paragraph(f"<b>Flagged:</b> {'Yes' if p.get('hf_flagged') else 'No'}" if p.get('binary_status') != "Normal" else "<b>Localization Flagged:</b> NOT RUN", st["Normal"]), Spacer(1, 10)]

    try:
        bpm = p.get("bp_models") or {}
        bp_rows = [["Model", "Predicted Part", "Confidence"]]
        for n, r in bpm.items():
            if n == "BEST GUESS" or not isinstance(r, dict): continue
            bp_rows.append([Paragraph(esc(n), st["Normal"]), pretty_part(r.get("label")),
                            f"{r.get('confidence')}%" if r.get("confidence") is not None else "N/A"])
        if len(bp_rows) > 1:
            bpt = Table(bp_rows, colWidths=[90*mm, 40*mm, 30*mm])
            bpt.setStyle(TableStyle([("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                                     ("BACKGROUND", (0,0), (-1,0), colors.whitesmoke),
                                     ("FONTSIZE", (0,0), (-1,-1), 9)]))
            story += [Paragraph("Body Part Models", st["Heading3"]), bpt, Spacer(1, 10)]
    except Exception as e:
        print("PDF body-part table skipped:", e)

    imgs = Table([[_fit_image(xray_path, 52, 70), _fit_image(bp, 52, 70), _fit_image(hp, 52, 70)],
                  ["X-ray", "Fracture Boxes", "Grad-CAM"]], colWidths=[58*mm]*3)
    imgs.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER"), ("FONTSIZE", (0,1), (-1,1), 8)]))
    story += [imgs, Spacer(1, 12)]

    if p.get("binary_status") == "Normal":
        story += [Paragraph("Healing Estimate", st["Heading2"]),
                  Paragraph("Not generated because binary screening predicted Normal and fracture-pattern analysis was skipped.", st["Normal"]), Spacer(1, 6)]
        tx, level = [], ""
    else:
        hr_level, hr_weeks, hr_why = healing_risk(p["age"], p["bmi"], p["prediction"])
        story += [Paragraph("Healing Estimate", st["Heading2"]),
                  Paragraph(f"<b>Delayed healing risk:</b> {hr_level} &nbsp; <b>Estimated healing:</b> {hr_weeks}", st["Normal"]),
                  Paragraph(f"<b>Risk factors:</b> {esc(', '.join(hr_why) or 'None identified')}", st["Normal"]),
                  Spacer(1, 6)]
        tx, level = get_treatment(p["prediction"])
    if tx:
        story += [Paragraph(f"Default Treatment Guidance (Urgency: {level})", st["Heading2"])]
        story += [Paragraph(f"&bull; {esc(t)}", st["Normal"]) for t in tx]
        story.append(Spacer(1, 6))

    # Patient-specific medical history, included in every generated PDF and email attachment.
    history_rows = [
        ["Diabetes", S(p.get("diabetes"))],
        ["HbA1c", S(p.get("hba1c"))],
        ["Blood pressure", S(p.get("blood_pressure"))],
        ["BP control / medication", S(p.get("bp_control"))],
        ["Previous fracture", S(p.get("previous_fracture"))],
        ["Smoking", S(p.get("smoking"))],
        ["Alcohol", S(p.get("alcohol"))],
        ["Fracture date", S(p.get("fracture_date"))],
        ["Current treatment", S(p.get("current_treatment"))],
        ["Surgery history", S(p.get("surgery_history"))],
        ["Follow-up details", S(p.get("followup_details"))],
    ]
    story += [Paragraph("Patient Medical History", st["Heading2"])]
    htable = Table([[Paragraph(esc(a), st["Normal"]), Paragraph(esc(b), st["Normal"])]
                    for a, b in history_rows], colWidths=[45*mm, 105*mm])
    htable.setStyle(TableStyle([("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                                ("BACKGROUND", (0,0), (0,-1), colors.whitesmoke),
                                ("FONTSIZE", (0,0), (-1,-1), 8),
                                ("VALIGN", (0,0), (-1,-1), "TOP")]))
    story += [htable, Spacer(1, 8)]
    if p.get("hybrid_summary"):
        story += [Paragraph("Personalized Hybrid AI Summary (English + Tamil)", st["Heading2"]),
                  Paragraph(esc(p["hybrid_summary"]).replace("\n", "<br/>"), st["Normal"]), Spacer(1, 8)]
    story += [Paragraph("<i>Treatment information is general guidance only. The treating orthopaedic doctor decides the final plan. "
                        "Healing estimate is a simple rule-based general estimate, not a clinical formula. "
                        "Research demonstration only. Not a medical diagnosis. Consult a qualified medical professional.</i>", st["Normal"])]
    doc.build(story)
    return pdf

# ---------- EMAIL ----------
def send_email_report(email, name, prediction, confidence, hf_probability=None, hf_flagged=None, pdf_path=None):
    # Use the same Gmail credential names as the successful SMTP test cell.
    # Legacy names are accepted as a fallback; no model settings are changed.
    u = setting("SENDER_EMAIL") or setting("MAIL_USERNAME")
    pw = setting("SENDER_APP_PASSWORD") or setting("SENDER_PASSWORD") or setting("MAIL_PASSWORD")

    if not u or not pw:
        return (
            "Email credentials are missing. Set SENDER_EMAIL and "
            "SENDER_PASSWORD in the environment before sending the report."
        )
    if not email or "@" not in str(email):
        return "Invalid patient email address."

    try:
        msg = EmailMessage()
        msg["Subject"] = "FractureCare - AI Analysis Report"
        msg["From"] = u
        msg["To"] = email

        hf_text = f"{hf_probability * 100:.2f}%" if hf_probability is not None else "Unavailable"
        tx_list, _ = get_treatment(prediction)
        tx_text = "\n".join(f"- {t}" for t in tx_list) or "Consult an orthopaedic doctor."

        msg.set_content(f"""Hello {name},

Your FractureCare AI analysis report is attached as a PDF.

Predicted Class: {prediction}
Model Confidence: {confidence}%
Fracture Probability: {hf_text}
Flagged: {hf_flagged if hf_flagged is not None else "Unavailable"}

Default Treatment Guidance:
{tx_text}

IMPORTANT: Experimental AI research output, not a medical diagnosis.
Please consult a qualified medical professional.

Thank you,
FractureCare Team
""")

        if pdf_path:
            if not os.path.isfile(pdf_path):
                return f"PDF attachment not found: {pdf_path}"
            with open(pdf_path, "rb") as f:
                msg.add_attachment(
                    f.read(),
                    maintype="application",
                    subtype="pdf",
                    filename=os.path.basename(pdf_path),
                )

        # Match the known-working Gmail SMTP configuration from the test cell.
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
            smtp.login(u, pw)
            smtp.send_message(msg)

        return "SUCCESS: Email report sent successfully!"

    except Exception as e:
        return f"EMAIL ERROR: {type(e).__name__}: {e}"

# ---------- REGISTRATION ----------
def analyze_patient(name, age, height, weight, blood_group, gender, email, phone, location,
                    diabetes, hba1c, blood_pressure, bp_control, previous_fracture,
                    smoking, alcohol, fracture_date, current_treatment, surgery_history,
                    followup_details, xray, patient_photo):
    stage = "validation"
    try:
        if not name or not str(name).strip(): raise ValueError("Enter patient name.")
        if age is None or float(age) <= 0: raise ValueError("Enter a valid age.")
        if height is None or weight is None: raise ValueError("Enter height and weight.")
        if float(height) <= 0 or float(weight) <= 0: raise ValueError("Height and weight must be positive.")
        if not email or "@" not in str(email): raise ValueError("Enter a valid email address.")
        if len("".join(c for c in str(phone) if c.isdigit())) < 7: raise ValueError("Enter a valid phone number.")
        if xray is None: raise ValueError("Please upload an X-ray image.")
        if patient_photo is None: raise ValueError("Please upload a passport size photo.")

        bmi = calculate_bmi(height, weight)

        # PRIMARY GATE: the binary screening model decides whether any other
        # fracture/body-part/localization model is allowed to run.
        stage = "binary fracture screening"
        binary_result = predict_fracture_status(xray)
        binary_status = binary_result["status"]
        binary_confidence = binary_result["confidence"]

        if binary_status == "Normal":
            # Do not run or display either multiclass model or localization AI.
            pred = "SKIPPED — Binary model predicts Normal"
            conf = 0.0
            probs = {"Skipped": "Binary result is Normal"}
            hf = {"probability": 0.0, "flagged": False, "threshold": 0.5,
                  "boxes": [], "heatmap_layer": "Skipped", "timing_ms": 0,
                  "heatmap_png": None, "localization_available": False}
            hf_sum = {"Status": "Skipped because binary screening predicted Normal"}
            box_v = xray.convert("RGB")
            heat_v = xray.convert("RGB")
            bp_summary = {"Status": "Skipped because binary screening predicted Normal"}
            bp_label, bp_conf, bp_text = None, None, "Skipped — binary screening predicted Normal"
        else:
            stage = "fracture pattern and localization AI"
            pred, conf, probs, hf, hf_sum, box_v, heat_v = run_dual_ai(xray)
            stage = "body part detection"
            bp_summary, bp_best = detect_body_part(xray)
            bp_label = bp_best[0] if bp_best else None
            bp_conf = bp_best[1] if bp_best else None
            bp_text = f"{pretty_part(bp_label)} ({bp_conf}%)" if bp_best else "Not detected"
        patient_context = {
            "name": str(name).strip(), "age": int(float(age)), "diabetes": diabetes,
            "hba1c": hba1c, "blood_pressure": blood_pressure, "bp_control": bp_control,
            "previous_fracture": previous_fracture, "smoking": smoking, "alcohol": alcohol,
            "fracture_date": fracture_date, "current_treatment": current_treatment,
            "surgery_history": surgery_history, "followup_details": followup_details
        }
        if binary_status == "Normal":
            hybrid_summary = (
                f"ENGLISH — Binary screening predicts NORMAL ({binary_confidence:.2f}% confidence). "
                "The 4-class fracture-pattern model, 3-class body-part model, and localization AI were NOT run. "
                "No fracture-pattern or localization result is reported. This screening result is not a medical diagnosis.\n\n"
                f"TAMIL — Binary screening மாதிரி NORMAL ({binary_confidence:.2f}% confidence) என கணித்துள்ளது. "
                "மற்ற fracture-pattern, body-part மற்றும் localization மாதிரிகள் இயக்கப்படவில்லை. "
                "இது மருத்துவ diagnosis அல்ல; மருத்துவரின் மதிப்பீடு அவசியம்."
            )
        else:
            hybrid_summary = create_hybrid_summary(
                patient_context, pred, conf, hf, bp_label or "Unknown", bp_conf or 0
            )
        hybrid_summary += (
            f"\\n\\nBINARY FRACTURE SCREENING: {binary_status} "
            f"({binary_confidence:.2f}% confidence). "
            f"Class 0 ({binary_result['class_0_label']}): {binary_result['class_0_probability']}%; "
            f"Class 1 ({binary_result['class_1_label']}): {binary_result['class_1_probability']}%. "
            "This is an AI screening result, not a diagnosis."
        )

        stage = "saving images"
        image_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.jpg")
        xray.convert("RGB").save(image_path, format="JPEG")
        photo_path = os.path.join(PHOTO_DIR, f"{uuid.uuid4().hex}.jpg")
        patient_photo.convert("RGB").resize((413, 531)).save(photo_path, format="JPEG")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        stage = "database insert"
        conn = get_connection(); cur = conn.cursor()
        cur.execute("""INSERT INTO patients (
            name, age, height, weight, bmi, blood_group, gender, email, phone, location,
            prediction, confidence, xray, date, hf_probability, hf_flagged, hf_boxes, photo,
            body_part, body_part_conf, diabetes, hba1c, blood_pressure, bp_control,
            previous_fracture, smoking, alcohol, fracture_date, current_treatment,
            surgery_history, followup_details, hybrid_summary, binary_status, binary_confidence
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (str(name).strip(), int(float(age)), float(height), float(weight), bmi, blood_group, gender,
             str(email).strip(), str(phone), location, pred, float(conf), image_path, now,
             float(hf["probability"]), int(bool(hf["flagged"])), json.dumps(hf["boxes"], default=float), photo_path,
             bp_label, bp_conf, diabetes, hba1c, blood_pressure, bp_control, previous_fracture,
             smoking, alcohol, fracture_date, current_treatment, surgery_history, followup_details,
             hybrid_summary, binary_status, binary_confidence))
        pid = cur.lastrowid; conn.commit(); conn.close()

        stage = "PDF report"
        patient = {"id": pid, "name": str(name).strip(), "age": int(float(age)), "gender": gender,
                   "height": height, "weight": weight, "bmi": bmi, "blood_group": blood_group,
                   "phone": phone, "location": location, "date": now, "prediction": pred,
                   "confidence": conf, "binary_status": binary_status, "binary_confidence": binary_confidence,
                   "hf_probability": float(hf["probability"]), "hf_flagged": bool(hf["flagged"]),
                   "body_part": bp_label, "body_part_conf": bp_conf, "bp_models": bp_summary,
                   "diabetes": diabetes, "hba1c": hba1c, "blood_pressure": blood_pressure,
                   "bp_control": bp_control, "previous_fracture": previous_fracture,
                   "smoking": smoking, "alcohol": alcohol, "fracture_date": fracture_date,
                   "current_treatment": current_treatment, "surgery_history": surgery_history,
                   "followup_details": followup_details, "hybrid_summary": hybrid_summary}
        pdf, pdf_note = None, ""
        try:
            pdf = build_patient_pdf(patient, photo_path, image_path, box_v, heat_v)
        except Exception as e:
            traceback.print_exc()
            pdf_note = f"\n\n> PDF could not be generated: `{type(e).__name__}: {e}`\n"

        stage = "report text"
        if binary_status == "Normal":
            hr_level, hr_weeks, hr_why = "Not assessed", "Not estimated", ["Fracture-pattern analysis skipped after Normal screening"]
            ag_label, ag_notes = "Not applicable", ["Other AI models were skipped because binary screening predicted Normal."]
        else:
            hr_level, hr_weeks, hr_why = healing_risk(age, bmi, pred)
            ag_label, ag_notes = agreement_check(conf, hf)
        ag_md = "\n".join(f"- {n}" for n in ag_notes)
        report = f"""
# FractureCare - Patient Analysis Report

| Field | Details |
|---|---|
| Patient ID | {pid} |
| Patient Name | {name} |
| Age | {age} |
| Gender | {gender} |
| Height | {height} cm |
| Weight | {weight} kg |
| BMI | {bmi} |
| Blood Group | {blood_group} |
| Email | {email} |
| Phone | {phone} |
| Location | {location} |
| Date | {now} |

### Patient Medical History
| Field | Details |
|---|---|
| Diabetes | {diabetes or "Not provided"} |
| HbA1c | {hba1c if hba1c is not None else "Not provided"} |
| Blood Pressure | {blood_pressure or "Not provided"} |
| BP Control / Medication | {bp_control or "Not provided"} |
| Previous Fracture | {previous_fracture or "Not provided"} |
| Smoking | {smoking or "Not provided"} |
| Alcohol | {alcohol or "Not provided"} |
| Fracture Date | {fracture_date or "Not provided"} |
| Current Treatment | {current_treatment or "Not provided"} |
| Surgery History | {surgery_history or "Not provided"} |
| Follow-up Details | {followup_details or "Not provided"} |

**Body Part Detected:** {bp_text}

### 3-Class Body-Part Model (body part only)
{bodypart_table_md(bp_summary)}

**Binary Fracture Screening:** {binary_status} ({binary_confidence}% confidence)

**Binary Model Scores:** {binary_result["class_0_label"]}: {binary_result["class_0_probability"]}% | {binary_result["class_1_label"]}: {binary_result["class_1_probability"]}%

**Model Execution Rule:** {"Binary result is Normal; all other AI models were skipped." if binary_status == "Normal" else "Binary result is Fractured; additional AI analysis was run."}

**4-Class CNN Fracture Pattern:** {pred if binary_status != "Normal" else "NOT RUN — skipped because binary screening predicted Normal"} {f"({conf}%)" if binary_status != "Normal" else ""}

**3-Class Body-Part Model:** {bp_text if binary_status != "Normal" else "NOT RUN — skipped because binary screening predicted Normal"}

**Localization AI Fracture Probability:** {f"{float(hf['probability'])*100:.2f}%" if binary_status != "Normal" else "NOT RUN — skipped because binary screening predicted Normal"}

**Localization Flagged:** {hf["flagged"] if binary_status != "Normal" else "NOT RUN"}

### Personalized Hybrid AI Summary (English + Tamil)
{hybrid_summary}

### AI Agreement Check: {ag_label}
{ag_md}

**Delayed Healing Risk:** {hr_level} | **Estimated healing:** {hr_weeks}
**Risk factors:** {", ".join(hr_why) or "None identified"}

**Next step:** use Quick Actions (Translate / Voice / PDF / Care Plan / Email / Doctor QR) or open Find Ortho Specialist and enter Patient ID {pid}.

**Research demonstration only. Not a medical diagnosis.**
{pdf_note}"""
        return report, pred, probs, image_path, str(pid), hf_sum, box_v, heat_v, pdf, bp_summary, binary_result
    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        msg = f"## ERROR at stage: {stage}\n\n**{type(e).__name__}: {e}**\n\n```\n{tb[-1500:]}\n```"
        return (msg, "Analysis failed", {}, "", "Not generated", {}, None, None, None, {}, {})

# ---------- HISTORY ----------
HISTORY_COLS = "id, name, age, height, weight, bmi, blood_group, gender, email, phone, location, prediction, confidence, date, hf_probability, hf_flagged, body_part, diabetes, hba1c, blood_pressure, previous_fracture, smoking, alcohol"

def _query(sql, args=()):
    try:
        conn = get_connection(); rows = conn.execute(sql, args).fetchall(); conn.close(); return rows
    except Exception as e:
        print("DB error:", e); return []

def search_patient(pid):
    if pid is None or int(float(pid)) <= 0: return []
    return _query(f"SELECT {HISTORY_COLS} FROM patients WHERE id = ? LIMIT 10", (int(float(pid)),))

def all_patients():
    return _query(f"SELECT {HISTORY_COLS} FROM patients ORDER BY id DESC LIMIT 10")

# ---------- EMAIL EXISTING ----------
def email_existing_patient(pid):
    if pid is None or str(pid).strip() == "": return "Enter a Patient ID."
    try:
        keys = ["id","name","age","height","weight","bmi","blood_group","gender","email","phone","location",
                "prediction","confidence","xray","date","hf_probability","hf_flagged","photo",
                "body_part","body_part_conf","diabetes","hba1c","blood_pressure","bp_control",
                "previous_fracture","smoking","alcohol","fracture_date","current_treatment",
                "surgery_history","followup_details","hybrid_summary"]
        rows = _query(f"SELECT {', '.join(keys)} FROM patients WHERE id = ?", (int(float(pid)),))
        if not rows: return "Patient record not found."
        p = dict(zip(keys, rows[0]))
        if not p["email"]: return "No email address saved."
        xi = Image.open(p["xray"]).convert("RGB")
        r = analyze_fracture_location(xi)
        pdf = build_patient_pdf(p, p["photo"], p["xray"], draw_fracture_boxes(xi, r), generate_gradcam_overlay(xi, r))
        return send_email_report(p["email"], p["name"], p["prediction"], p["confidence"],
                                 p["hf_probability"], p["hf_flagged"], pdf_path=pdf)
    except Exception as e:
        traceback.print_exc()
        return f"ERROR: {type(e).__name__}: {e}"

# ---------- DASHBOARD ----------
def dashboard():
    try:
        conn = get_connection(); cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        simple = cur.execute("SELECT COUNT(*) FROM patients WHERE prediction LIKE '%Simple%'").fetchone()[0]
        comm = cur.execute("SELECT COUNT(*) FROM patients WHERE prediction LIKE '%Comminuted%'").fetchone()[0]
        flagged = cur.execute("SELECT COUNT(*) FROM patients WHERE hf_flagged = 1").fetchone()[0]
        rows = cur.execute("""SELECT CASE WHEN prediction LIKE '%Comminuted%' THEN '🔴 HIGH' ELSE '🟡 MODERATE' END,
                              id, name, age, height, weight, bmi, prediction, confidence,
                              hf_probability, hf_flagged, date FROM patients
                              ORDER BY CASE WHEN prediction LIKE '%Comminuted%' THEN 0 ELSE 1 END, id DESC""").fetchall()
        conn.close()
        summary = f"""
# FractureCare Dashboard

### Total Patients: {total}

### Simple Class Predictions: {simple}

### Comminuted Class Predictions: {comm}

### 🚨 Triage: {comm} HIGH urgency patients waiting

### Localization AI Flagged Results: {flagged}
"""
        return summary, rows
    except Exception as e:
        return f"Dashboard error: {e}", []

def delete_patient(pid):
    if pid is None or int(float(pid)) <= 0:
        return ("Enter a valid Patient ID.",) + dashboard()
    pid = int(float(pid))
    try:
        conn = get_connection(); cur = conn.cursor()
        row = cur.execute("SELECT xray, photo FROM patients WHERE id = ?", (pid,)).fetchone()
        if not row:
            conn.close(); return (f"Patient ID {pid} not found.",) + dashboard()
        cur.execute("DELETE FROM patients WHERE id = ?", (pid,))
        conn.commit(); conn.close()
        files = [row[0], row[1]] + [os.path.join(REPORT_DIR, f"{k}_{pid}.{e}")
                                    for k, e in (("report", "pdf"), ("box", "jpg"), ("heat", "jpg"))]
        for fp in files:
            try:
                if fp and os.path.exists(fp): os.remove(fp)
            except Exception: pass
        return (f"Patient ID {pid} deleted successfully.",) + dashboard()
    except Exception as e:
        return (f"DELETE ERROR: {type(e).__name__}: {e}",) + dashboard()

# ---------- LOCALIZATION ONLY ----------
def localization_only(img):
    if img is None: raise ValueError("Please upload an X-ray.")
    r = analyze_fracture_location(img)
    bp_summary, _ = detect_body_part(img)
    return loc_summary(r), draw_fracture_boxes(img, r), generate_gradcam_overlay(img, r), bp_summary

# ---------- ORTHO FINDER ----------
IST = ZoneInfo("Asia/Kolkata")
HEADERS = {"User-Agent": "FractureCare-student-project/1.0 (set-your-email-here)"}
GOOGLE_KEY = setting("GOOGLE_MAPS_API_KEY")
OVERPASS_URLS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter"
]

# {"doctor": "Dr. Name", "hospital": "Exact name", "speciality": "General / Trauma",
#  "slots": [("Mon","10:00","13:00")], "phone": "+91-XXXXXXXXXX"}
DOCTOR_DIRECTORY = []

_COMM_TX = ["Immobilise the limb (splint), no food/drink until assessed (surgery likely).",
            "Pain relief and X-ray/CT to map the fragments.",
            "Usual treatment: surgery - ORIF with plates/screws, intramedullary nail or external fixator.",
            "After surgery: cast/brace, physiotherapy, follow-up X-rays for 3-6 months."]
_SIMPLE_TX = ["Immobilise with splint/cast; apply ice and keep the limb elevated.",
              "Pain relief as advised by a doctor; confirm with X-ray at an orthopaedic clinic.",
              "Usual treatment: closed reduction + cast/brace for about 6-8 weeks (surgery rarely needed).",
              "Follow-up X-ray at 2 and 6 weeks, then physiotherapy to restore movement."]

CLASS_INFO = {
    "Augmented_Comminuted": {"level": "HIGH", "need_emergency": True,
        "advice": "Comminuted pattern (augmented-data class). Go to a hospital with 24x7 casualty and an orthopaedic trauma surgeon today.",
        "treatment": _COMM_TX},
    "Orginal_Comminuted": {"level": "HIGH", "need_emergency": True,
        "advice": "Comminuted pattern (original-data class). Go to a hospital with 24x7 casualty and an orthopaedic trauma surgeon today.",
        "treatment": _COMM_TX},
    "Augmented_Simple": {"level": "MODERATE", "need_emergency": False,
        "advice": "Simple fracture pattern (augmented-data class). See an orthopaedic doctor within 24-48 hours.",
        "treatment": _SIMPLE_TX},
    "Orginal_Simple": {"level": "MODERATE", "need_emergency": False,
        "advice": "Simple fracture pattern (original-data class). See an orthopaedic doctor within 24-48 hours.",
        "treatment": _SIMPLE_TX},
}

def get_treatment(pred_class):
    info = CLASS_INFO.get(pred_class)
    if info is None:
        n = (pred_class or "").lower()
        info = CLASS_INFO["Orginal_Comminuted"] if "comminuted" in n else \
               CLASS_INFO["Orginal_Simple"] if "simple" in n else {}
    return info.get("treatment", []), info.get("level", "UNKNOWN")

SYMPTOMS = ["Open wound / bone visible", "Numbness / tingling", "Blue, pale or cold limb",
            "Visible deformity", "Heavy bleeding", "Cannot move fingers / toes"]

def apply_symptoms(sev, symptoms):
    sev = dict(sev)
    if symptoms:
        sev["level"], sev["need_emergency"] = "HIGH", True
        sev["advice"] += " Red-flag symptoms selected: " + ", ".join(symptoms) + "."
        sev["alert"] = "EMERGENCY: " + ", ".join(symptoms) + ". Call 108 / 112 now or go to the nearest casualty. Do not wait for an appointment."
    return sev

def severity_from_prediction(pred_class, confidence=None):
    info = CLASS_INFO.get(pred_class)
    if info is None:
        n = (pred_class or "").lower()
        info = CLASS_INFO["Orginal_Comminuted"] if "comminuted" in n else \
               CLASS_INFO["Orginal_Simple"] if "simple" in n else \
               {"level": "UNKNOWN", "need_emergency": False,
                "advice": "Severity unclear. Get the X-ray reviewed by an orthopaedic doctor.", "treatment": []}
    info = dict(info)
    if confidence is not None and float(confidence) < 70:
        info["advice"] += " (Model confidence is low - human review is essential.)"
    return info

BODY_PARTS = {"General / Trauma": "orthopaedic trauma surgeon", "Hand & Wrist": "hand and wrist orthopaedic surgeon",
              "Shoulder & Elbow": "shoulder elbow orthopaedic surgeon", "Hip & Knee": "hip knee orthopaedic surgeon",
              "Foot & Ankle": "foot ankle orthopaedic surgeon", "Spine": "spine orthopaedic surgeon",
              "Child (Paediatric)": "paediatric orthopaedic surgeon"}

PART_TO_SPECIALITY = {"XR_ELBOW": "Shoulder & Elbow", "XR_FINGER": "Hand & Wrist", "XR_FOREARM": "Hand & Wrist",
                      "XR_HAND": "Hand & Wrist", "XR_HUMERUS": "Shoulder & Elbow", "XR_SHOULDER": "Shoulder & Elbow"}

def haversine_km(a1, o1, a2, o2):
    p1, p2 = math.radians(a1), math.radians(a2)
    dp, dl = p2 - p1, math.radians(o2 - o1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * 6371.0 * math.asin(math.sqrt(a))

def geocode_place(text):
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": text, "format": "json", "limit": 1}, headers=HEADERS, timeout=15)
    r.raise_for_status(); d = r.json()
    if not d: raise ValueError(f"Could not find the place: {text}")
    return float(d[0]["lat"]), float(d[0]["lon"])

def fetch_osm(lat, lon, rad):
    """Fetch nearby facilities from Overpass with response validation and failover.

    Overpass mirrors sometimes return HTML, an empty body, or rate-limit responses.
    Treat those as a failed mirror and try the next one instead of crashing the app.
    """
    q = f"""[out:json][timeout:25];
    (nwr["amenity"="hospital"](around:{rad},{lat},{lon});
     nwr["healthcare"="hospital"](around:{rad},{lat},{lon});
     nwr["healthcare:speciality"~"orthop",i](around:{rad},{lat},{lon}););
    out center tags 120;"""

    els = None
    errors = []
    request_headers = {
        **HEADERS,
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"
    }

    for url in OVERPASS_URLS:
        # One retry per mirror for transient gateway / rate-limit failures.
        for attempt in range(2):
            try:
                r = requests.post(
                    url, data={"data": q}, headers=request_headers, timeout=(10, 45)
                )
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                body = (r.text or "").strip()
                if not body:
                    raise ValueError("empty response")
                try:
                    payload = r.json()
                except ValueError:
                    preview = body[:100].replace("\n", " ")
                    raise ValueError(f"non-JSON response: {preview}")
                if not isinstance(payload, dict) or "elements" not in payload:
                    raise ValueError("JSON response did not contain an elements list")
                els = payload.get("elements") or []
                break
            except Exception as e:
                errors.append(f"{url} (attempt {attempt + 1}): {e}")
        if els is not None:
            break

    if els is None:
        # Do not crash the whole hospital finder. Google Places can still provide results.
        print("Overpass temporarily unavailable; continuing with other sources. " + " | ".join(errors))
        return []

    out = []
    for el in els:
        t = el.get("tags", {})
        name = t.get("name")
        if not name:
            continue
        la = el.get("lat") or (el.get("center") or {}).get("lat")
        lo = el.get("lon") or (el.get("center") or {}).get("lon")
        if la is None or lo is None:
            continue
        hours = t.get("opening_hours", "")
        out.append({"name": name, "lat": la, "lon": lo,
                    "phone": t.get("phone") or t.get("contact:phone") or "",
                    "website": t.get("website") or t.get("contact:website") or "",
                    "address": ", ".join(x for x in [t.get("addr:street"), t.get("addr:city")] if x),
                    "emergency": t.get("emergency") == "yes", "hours": hours,
                    "open_now": True if hours.strip() == "24/7" else None,
                    "is_ortho": "orthop" in (t.get("healthcare:speciality", "") + " " + name).lower(),
                    "rating": None, "rating_count": None, "source": "OpenStreetMap"})
    return out

def fetch_google(lat, lon, rad, query):
    if not GOOGLE_KEY: return []
    r = requests.post("https://places.googleapis.com/v1/places:searchText",
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": GOOGLE_KEY,
                 "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.location,places.rating,places.userRatingCount,places.nationalPhoneNumber,places.websiteUri,places.googleMapsUri,places.currentOpeningHours.openNow"},
        json={"textQuery": query, "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lon},
              "radius": float(min(rad, 50000))}}, "maxResultCount": 10}, timeout=20)
    r.raise_for_status(); out = []
    for p in r.json().get("places", []):
        loc = p.get("location", {})
        out.append({"name": p.get("displayName", {}).get("text", "Unknown"),
                    "lat": loc.get("latitude"), "lon": loc.get("longitude"),
                    "phone": p.get("nationalPhoneNumber", ""), "website": p.get("websiteUri", ""),
                    "address": p.get("formattedAddress", ""), "emergency": False, "hours": "",
                    "open_now": (p.get("currentOpeningHours") or {}).get("openNow"), "is_ortho": True,
                    "rating": p.get("rating"), "rating_count": p.get("userRatingCount"),
                    "maps_url": p.get("googleMapsUri", ""), "source": "Google Places"})
    return [x for x in out if x["lat"] is not None]

def merge_sources(g, o_list):
    merged = list(g)
    for o in o_list:
        dup = next((x for x in merged if haversine_km(x["lat"], x["lon"], o["lat"], o["lon"]) < 0.12), None)
        if dup:
            dup["emergency"] = dup["emergency"] or o["emergency"]
            dup["hours"] = dup["hours"] or o["hours"]; dup["phone"] = dup["phone"] or o["phone"]
        else: merged.append(o)
    return merged

_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def doctor_availability(entry, now=None):
    now = now or datetime.now(IST); today = _DAYS[now.weekday()]; hm = now.strftime("%H:%M")
    for d, s, e in entry["slots"]:
        if d == today and s <= hm < e: return f"Available now (until {e})"
    for off in range(8):
        day = _DAYS[(now.weekday() + off) % 7]
        for d, s, e in sorted(entry["slots"], key=lambda x: x[1]):
            if d == day and not (off == 0 and s <= hm):
                return f"Next: {'Today' if off == 0 else 'Tomorrow' if off == 1 else day} {s}-{e}"
    return "Call to confirm"

def doctors_for_hospital(hosp, body):
    hn = hosp.lower()
    return [d for d in DOCTOR_DIRECTORY if (d["hospital"].lower() in hn or hn in d["hospital"].lower())
            and d.get("speciality", "General / Trauma") in (body, "General / Trauma")]

def rank_places(places, lat, lon, sev):
    for p in places:
        p["dist_km"] = haversine_km(lat, lon, p["lat"], p["lon"]); s = p["dist_km"]
        if p["rating"]: s -= (p["rating"] - 3.5) * 2
        if p["open_now"] is True: s -= 3
        if p["is_ortho"]: s -= 3
        if sev["need_emergency"]:
            s -= 6 if p["emergency"] else 0
            s += 0 if p["emergency"] or p["open_now"] else 8
        p["score"] = s
    return sorted(places, key=lambda x: x["score"])[:5]

def _card(i, p, body):
    e = html.escape
    maps = p.get("maps_url") or f"https://www.google.com/maps/dir/?api=1&destination={p['lat']},{p['lon']}"
    if p["open_now"] is True: status = "<span style='color:#15803d'>Open now</span>"
    elif p["open_now"] is False: status = "<span style='color:#b91c1c'>Closed now</span>"
    elif p["hours"]: status = f"Hours: {e(p['hours'])} <i>(verify)</i>"
    else: status = "Hours unknown - call first"
    tags = (["Emergency/casualty listed"] if p["emergency"] else []) + (["Orthopaedics"] if p["is_ortho"] else [])
    rating = f"{p['rating']} ★ ({p['rating_count']} reviews)" if p["rating"] else "Rating: n/a (add Google key)"
    docs = doctors_for_hospital(p["name"], body)
    doc_html = "".join(f"<div>👨‍⚕️ <b>{e(d['doctor'])}</b> - {e(doctor_availability(d))}"
                       f"{(' · ' + e(d['phone'])) if d.get('phone') else ''}</div>" for d in docs) or \
        "<div style='color:#666'>Doctor names/slots: not in directory - call the hospital to confirm.</div>"
    phone = f"<a href='tel:{e(p['phone'])}'>📞 {e(p['phone'])}</a>" if p["phone"] else "No phone listed"
    return f"""<div style="border:1px solid #d0d7de;border-radius:12px;padding:14px;margin:10px 0">
      <div style="font-size:1.1em"><b>{i}. {e(p['name'])}</b><span style="float:right">{p['dist_km']:.1f} km</span></div>
      <div style="color:#555">{e(p['address'])}</div>
      <div>{status} &nbsp;|&nbsp; {rating}</div><div>{' · '.join(tags)}</div>{doc_html}
      <div style="margin-top:6px">{phone} &nbsp; <a href="{e(maps)}" target="_blank">🗺️ Directions</a>
      &nbsp; <span style="color:#888;font-size:.85em">source: {p['source']}</span></div></div>"""

def render_results(patient_line, sev, places, body, loc_line):
    bg = {"HIGH": "#fee2e2", "MODERATE": "#fef9c3"}.get(sev["level"], "#e5e7eb")
    tx = "".join(f"<li>{html.escape(t)}</li>" for t in sev.get("treatment", []))
    tx_html = f"<div style='margin-top:8px'><b>Default treatment (general guidance):</b><ul style='margin:4px 0 0 18px'>{tx}</ul></div>" if tx else ""
    cards = "".join(_card(i, p, body) for i, p in enumerate(places, 1)) or \
        "<p>No facilities found. Increase the radius or type a nearby town.</p>"
    alert_html = (f"<div style='background:#b91c1c;color:#fff;border-radius:12px;padding:14px;margin-bottom:10px;font-size:1.1em'>"
                  f"🚨 <b>{html.escape(sev['alert'])}</b> &nbsp; <a href='tel:108' style='color:#fff'>📞 Call 108</a></div>") if sev.get("alert") else ""
    return f"""{alert_html}<div style="background:{bg};border-radius:12px;padding:14px">
      <div><b>{html.escape(patient_line)}</b> &nbsp; Urgency: <b>{sev['level']}</b></div>
      <div>{html.escape(sev['advice'])}</div>{tx_html}
      <div style="margin-top:8px"><b>Severe pain, bone through skin, numb/blue limb, heavy bleeding? Call 108 / 112 now.</b></div>
      <div style="color:#555;font-size:.9em">Searching near: {html.escape(loc_line)} · {datetime.now(IST).strftime('%d %b %Y %H:%M IST')}</div>
    </div>{cards}
    <p style="color:#777;font-size:.85em">AI output is a research demo, not a diagnosis. Treatment info is general guidance - the doctor decides. Always call before travelling.</p>"""

def find_ortho(patient_id, manual_class, lat, lon, place_text, body_part, radius_km, symptoms=None):
    try:
        pred, conf, patient_line, saved_loc, saved_part = manual_class, None, "Manual class selection", "", None
        if patient_id:
            conn = get_connection()
            row = conn.execute("SELECT name, prediction, confidence, location, body_part FROM patients WHERE id=?",
                               (int(patient_id),)).fetchone()
            conn.close()
            if not row: return "<p>Patient ID not found.</p>"
            name, pred, conf, saved_loc, saved_part = row
            patient_line = f"Patient #{int(patient_id)} - {name} ({pred}, {conf}%)"
            if saved_part:
                patient_line += f" - {pretty_part(saved_part)}"
                if body_part == "General / Trauma":
                    body_part = PART_TO_SPECIALITY.get(saved_part, body_part)
        if pred:
            sev = severity_from_prediction(pred, conf)
            sev = apply_symptoms(sev, symptoms)
        else:
            # Allow a location-only hospital search without requiring a patient record
            # or fracture-class selection.
            patient_line = "Nearby hospitals and orthopaedic facilities"
            sev = {
                "level": "GENERAL",
                "need_emergency": False,
                "advice": "Facilities are listed by proximity. Call the hospital to confirm orthopaedic services and availability.",
                "treatment": []
            }
        try:
            la, lo = float(lat), float(lon); loc_line = f"live GPS ({la:.4f}, {lo:.4f})"
        except (TypeError, ValueError):
            q = (place_text or saved_loc or "").strip()
            if not q: return "<p>Tap 'Use my live location' or type your area.</p>"
            la, lo = geocode_place(q); loc_line = q
        rad = int(float(radius_km) * 1000)
        osm = fetch_osm(la, lo, rad)
        goog = fetch_google(la, lo, rad, BODY_PARTS.get(body_part, BODY_PARTS["General / Trauma"])) if GOOGLE_KEY else []
        results = render_results(patient_line, sev, rank_places(merge_sources(goog, osm), la, lo, sev), body_part, loc_line)
        if not osm and not GOOGLE_KEY:
            results += ("<p style='color:#a16207'><b>Live hospital data is temporarily unavailable.</b> "
                        "OpenStreetMap servers did not respond, and Google Places API is not configured. "
                        "Please retry in a few minutes or enter a nearby area and try again.</p>")
        elif not osm and GOOGLE_KEY:
            results += ("<p style='color:#a16207'>OpenStreetMap is temporarily unavailable; "
                        "the results above are from Google Places.</p>")
        return results
    except Exception as e:
        return f"<p>Error: {html.escape(type(e).__name__)}: {html.escape(str(e))}</p>"

GET_LOCATION_JS = """
() => new Promise((resolve) => {
  if (!window.isSecureContext) {
    resolve(["", "", "GPS needs a secure HTTPS page. Open the public public Streamlit app link."]);
    return;
  }
  if (!navigator.geolocation) {
    resolve(["", "", "This browser does not support location access. Enter your area manually."]);
    return;
  }
  navigator.geolocation.getCurrentPosition(
    (p) => resolve([
      p.coords.latitude.toFixed(6),
      p.coords.longitude.toFixed(6),
      "Location detected successfully. Now click Find nearby orthopaedic care."
    ]),
    (err) => {
      let msg = "Location permission was denied. Allow Location access in browser settings, then try again.";
      if (err.code === 2) msg = "Your location is unavailable. Check device location/GPS and try again, or enter your area manually.";
      if (err.code === 3) msg = "Location request timed out. Try again near a window or enter your area manually.";
      resolve(["", "", msg]);
    },
    {enableHighAccuracy: true, timeout: 20000, maximumAge: 0}
  );
})
"""

# =====================================================================
# EXTRA FEATURES: Voice + Translate + Report file + Care Plan + Healing Tracker + Doctor QR
# =====================================================================
_e = html.escape
DT_FMT = "%Y-%m-%d %H:%M:%S"

def init_feature_tables():
    conn = get_connection()
    conn.execute("""CREATE TABLE IF NOT EXISTS followups (id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER, xray TEXT, date TEXT, hf_probability REAL, n_boxes INTEGER,
        progress REAL, note TEXT)""")
    conn.execute("CREATE TABLE IF NOT EXISTS share_links (token TEXT PRIMARY KEY, patient_id INTEGER, expires TEXT)")
    conn.commit(); conn.close()
init_feature_tables()

PKEYS = ["id", "name", "age", "gender", "bmi", "location", "prediction", "confidence", "xray", "photo",
         "date", "hf_probability", "hf_flagged", "hf_boxes", "body_part", "body_part_conf",
         "diabetes", "hba1c", "blood_pressure", "bp_control", "previous_fracture", "smoking",
         "alcohol", "fracture_date", "current_treatment", "surgery_history", "followup_details",
         "hybrid_summary"]

def _patient(pid):
    try:
        if pid is None or int(float(pid)) <= 0: return None
    except Exception:
        return None
    rows = _query(f"SELECT {', '.join(PKEYS)} FROM patients WHERE id=?", (int(float(pid)),))
    return dict(zip(PKEYS, rows[0])) if rows else None

# ---------- 1. VOICE REPORT ----------
LANGS = {"தமிழ் (Tamil)": "ta", "हिन्दी (Hindi)": "hi", "English": "en"}
VOICE = {
 "en": {
  "tpl": "Hello {name}. Your X-ray analysis result: {type}. Urgency: {urg}. {adv} Estimated healing time is {weeks} weeks. "
         "If the bone is visible through the skin, bleeding is heavy, or the limb turns blue or numb, call 108 immediately. "
         "This is a research demonstration and not a medical diagnosis. Please consult an orthopaedic doctor.",
  "comm": "a complex fracture where the bone is broken into several pieces",
  "simple": "a simple fracture with a single break line",
  "high": "very urgent, please go to a hospital today",
  "mod": "please see an orthopaedic doctor within 24 to 48 hours",
  "adv_c": "Keep the injured part still with a splint, and avoid food and water as surgery may be needed.",
  "adv_s": "Keep the injured part still, apply an ice pack and keep it raised."},
 "ta": {
  "tpl": "வணக்கம் {name}. உங்கள் எக்ஸ்-ரே பகுப்பாய்வு முடிவு: {type}. அவசர நிலை: {urg}. {adv} மதிப்பிடப்பட்ட குணமாகும் காலம் {weeks} வாரங்கள். "
         "எலும்பு தோலுக்கு வெளியே தெரிந்தாலோ, அதிக இரத்தப்போக்கு இருந்தாலோ, கை அல்லது கால் நீல நிறமாகி உணர்வின்மை ஏற்பட்டாலோ உடனே 108 எண்ணை அழைக்கவும். "
         "இது ஆராய்ச்சி மாதிரி மட்டுமே, மருத்துவ கண்டறிதல் அல்ல. தயவுசெய்து எலும்பு மருத்துவரை அணுகவும்.",
  "comm": "எலும்பு பல துண்டுகளாக உடைந்த சிக்கலான முறிவு",
  "simple": "ஒரே கோட்டில் உடைந்த எளிய முறிவு",
  "high": "மிக அவசரம், இன்றே மருத்துவமனைக்குச் செல்லுங்கள்",
  "mod": "24 முதல் 48 மணி நேரத்துக்குள் எலும்பு மருத்துவரைப் பாருங்கள்",
  "adv_c": "காயமடைந்த பகுதியை அசைக்காமல் கட்டு போடுங்கள். அறுவை சிகிச்சை தேவைப்படலாம் என்பதால் உணவு, தண்ணீர் தவிர்க்கவும்.",
  "adv_s": "காயமடைந்த பகுதியை அசைக்காமல் வைத்து, ஐஸ் ஒத்தடம் கொடுத்து, உயர்த்தி வையுங்கள்."},
 "hi": {
  "tpl": "नमस्ते {name}। आपकी एक्स-रे जांच का नतीजा: {type}। अत्यावश्यकता: {urg}। {adv} अनुमानित ठीक होने का समय {weeks} सप्ताह है। "
         "अगर हड्डी त्वचा से बाहर दिखे, ज्यादा खून बहे, या अंग नीला पड़ जाए या सुन्न हो जाए तो तुरंत 108 पर कॉल करें। "
         "यह केवल एक शोध प्रदर्शन है, चिकित्सकीय निदान नहीं। कृपया हड्डी रोग विशेषज्ञ से मिलें।",
  "comm": "जटिल फ्रैक्चर, जिसमें हड्डी कई टुकड़ों में टूटी है",
  "simple": "साधारण फ्रैक्चर, जिसमें हड्डी एक रेखा में टूटी है",
  "high": "बहुत जरूरी, आज ही अस्पताल जाइए",
  "mod": "24 से 48 घंटे के अंदर हड्डी रोग विशेषज्ञ को दिखाइए",
  "adv_c": "घायल हिस्से को हिलाए बिना पट्टी बांधें। सर्जरी की जरूरत हो सकती है, इसलिए खाना और पानी न लें।",
  "adv_s": "घायल हिस्से को हिलाए बिना रखें, बर्फ की सिकाई करें और उसे ऊपर उठाकर रखें।"},
}

# ---------- 1b. TRANSLATION (pre-written, works offline, no rate limit) ----------
TR = {
 "en": {
  "patient": "Patient", "age": "Age", "result": "Result", "conf": "confidence",
  "urgency": "Urgency", "risk": "Delayed healing risk", "heal": "Estimated healing",
  "factors": "Risk factors", "none": "none identified", "guide": "Guidance",
  "weeks": "weeks",
  "gender": {"Male": "Male", "Female": "Female", "Other": "Other"},
  "urg": {"HIGH": "HIGH", "MODERATE": "MODERATE", "UNKNOWN": "UNKNOWN"},
  "lvl": {"LOW": "LOW", "MEDIUM": "MEDIUM", "HIGH": "HIGH"},
  "why": {"age 60+": "age 60+", "age 45+": "age 45+", "obesity (BMI 30+)": "obesity (BMI 30+)",
          "underweight (BMI < 18.5)": "underweight (BMI < 18.5)", "comminuted pattern": "comminuted pattern"},
  "tx_c": _COMM_TX, "tx_s": _SIMPLE_TX,
  "end": "If bone is visible, bleeding is heavy, or the limb is blue or numb, call 108 now. "
         "Research demonstration only, not a medical diagnosis."},
 "ta": {
  "patient": "நோயாளி", "age": "வயது", "result": "முடிவு", "conf": "நம்பகத்தன்மை",
  "urgency": "அவசர நிலை", "risk": "தாமதமான குணமாதல் அபாயம்", "heal": "மதிப்பிடப்பட்ட குணமாகும் காலம்",
  "factors": "அபாயக் காரணிகள்", "none": "எதுவும் இல்லை", "guide": "வழிகாட்டுதல்",
  "weeks": "வாரங்கள்",
  "gender": {"Male": "ஆண்", "Female": "பெண்", "Other": "மற்றவர்"},
  "urg": {"HIGH": "மிக அவசரம்", "MODERATE": "மிதமானது", "UNKNOWN": "தெளிவாக இல்லை"},
  "lvl": {"LOW": "குறைவு", "MEDIUM": "நடுத்தரம்", "HIGH": "அதிகம்"},
  "why": {"age 60+": "வயது 60+", "age 45+": "வயது 45+", "obesity (BMI 30+)": "உடல் பருமன் (BMI 30+)",
          "underweight (BMI < 18.5)": "எடை குறைவு (BMI < 18.5)", "comminuted pattern": "பல துண்டு முறிவு"},
  "tx_c": ["காயமடைந்த பகுதியை கட்டு (splint) போட்டு அசைக்காமல் வைக்கவும். மருத்துவர் பரிசோதிக்கும் வரை உணவு, தண்ணீர் தவிர்க்கவும் (அறுவை சிகிச்சை தேவைப்படலாம்).",
           "வலி நிவாரணம் பெறவும்; துண்டுகளைப் பார்க்க எக்ஸ்-ரே / சி.டி ஸ்கேன் எடுக்கவும்.",
           "வழக்கமான சிகிச்சை: அறுவை சிகிச்சை - தட்டு, திருகு (ORIF), எலும்புக்குள் ஆணி அல்லது வெளிப்புற fixator.",
           "அறுவை சிகிச்சைக்குப் பிறகு: கட்டு/பிரேஸ், பிசியோதெரபி, 3-6 மாதங்கள் தொடர் எக்ஸ்-ரே."],
  "tx_s": ["கட்டு/காஸ்ட் போட்டு அசைக்காமல் வைக்கவும்; ஐஸ் ஒத்தடம் கொடுத்து, உயர்த்தி வைக்கவும்.",
           "மருத்துவர் சொன்னபடி வலி நிவாரணம்; எலும்பு மருத்துவமனையில் எக்ஸ்-ரே மூலம் உறுதிப்படுத்தவும்.",
           "வழக்கமான சிகிச்சை: எலும்பை சரிசெய்து சுமார் 6-8 வாரங்கள் காஸ்ட்/பிரேஸ் (அறுவை சிகிச்சை அரிதாகவே தேவை).",
           "2 மற்றும் 6 வாரங்களில் தொடர் எக்ஸ்-ரே, பின்னர் இயக்கத்தை மீட்க பிசியோதெரபி."],
  "end": "எலும்பு வெளியே தெரிந்தாலோ, அதிக இரத்தப்போக்கு இருந்தாலோ, கை/கால் நீலமாகவோ உணர்வின்மையாகவோ இருந்தாலோ உடனே 108 அழைக்கவும். "
         "இது ஆராய்ச்சி மாதிரி மட்டுமே, மருத்துவ கண்டறிதல் அல்ல."},
 "hi": {
  "patient": "मरीज", "age": "उम्र", "result": "नतीजा", "conf": "विश्वसनीयता",
  "urgency": "अत्यावश्यकता", "risk": "देर से ठीक होने का जोखिम", "heal": "अनुमानित ठीक होने का समय",
  "factors": "जोखिम कारक", "none": "कोई नहीं", "guide": "मार्गदर्शन",
  "weeks": "सप्ताह",
  "gender": {"Male": "पुरुष", "Female": "महिला", "Other": "अन्य"},
  "urg": {"HIGH": "बहुत जरूरी", "MODERATE": "मध्यम", "UNKNOWN": "स्पष्ट नहीं"},
  "lvl": {"LOW": "कम", "MEDIUM": "मध्यम", "HIGH": "ज्यादा"},
  "why": {"age 60+": "उम्र 60+", "age 45+": "उम्र 45+", "obesity (BMI 30+)": "मोटापा (BMI 30+)",
          "underweight (BMI < 18.5)": "कम वजन (BMI < 18.5)", "comminuted pattern": "कई टुकड़ों वाला फ्रैक्चर"},
  "tx_c": ["घायल अंग को स्प्लिंट से स्थिर करें। जांच होने तक खाना-पानी न लें (सर्जरी की संभावना है)।",
           "दर्द की दवा लें और टुकड़ों को देखने के लिए एक्स-रे/सीटी स्कैन कराएं।",
           "आम इलाज: सर्जरी - प्लेट/स्क्रू (ORIF), इंट्रामेडुलरी नेल या एक्सटर्नल फिक्सेटर।",
           "सर्जरी के बाद: कास्ट/ब्रेस, फिजियोथेरेपी, और 3-6 महीने तक फॉलो-अप एक्स-रे।"],
  "tx_s": ["स्प्लिंट/कास्ट से स्थिर करें; बर्फ लगाएं और अंग को ऊपर उठाकर रखें।",
           "डॉक्टर की सलाह से दर्द की दवा लें; हड्डी रोग क्लिनिक में एक्स-रे से पुष्टि कराएं।",
           "आम इलाज: हड्डी बैठाकर लगभग 6-8 सप्ताह कास्ट/ब्रेस (सर्जरी की जरूरत कम ही पड़ती है)।",
           "2 और 6 सप्ताह पर फॉलो-अप एक्स-रे, फिर हरकत वापस लाने के लिए फिजियोथेरेपी।"],
  "end": "अगर हड्डी दिखे, ज्यादा खून बहे, या अंग नीला/सुन्न हो जाए तो तुरंत 108 पर कॉल करें। "
         "यह केवल शोध प्रदर्शन है, चिकित्सकीय निदान नहीं।"},
}

def translate_report(pid, lang_label):
    try:
        p = _patient(pid)
        if not p: return "Analyze a patient first (Patient ID not found)."
        code = LANGS[lang_label]; T = TR[code]; V = VOICE[code]
        level, weeks, why = healing_risk(p["age"], p["bmi"], p["prediction"])
        _, urg = get_treatment(p["prediction"])
        comm = "comminuted" in (p["prediction"] or "").lower()
        tx = T["tx_c"] if comm else T["tx_s"]
        weeks_txt = weeks.replace(" weeks", "") + " " + T["weeks"]
        why_txt = ", ".join(T["why"].get(w, w) for w in why) or T["none"]
        return (f"{T['patient']}: {p['name']}, {T['age']} {p['age']}, {T['gender'].get(p['gender'], p['gender'])}.\n"
                f"{T['result']}: {V['comm'] if comm else V['simple']} ({p['confidence']}% {T['conf']}).\n"
                f"{T['urgency']}: {T['urg'].get(urg, urg)}.\n"
                f"{T['risk']}: {T['lvl'].get(level, level)}. {T['heal']}: {weeks_txt}.\n"
                f"{T['factors']}: {why_txt}.\n\n"
                f"{T['guide']}:\n" + "\n".join(f"- {t}" for t in tx) + f"\n\n{T['end']}")
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

# ---------- INNOVATION 2: CARE PLAN (recovery roadmap + calendar .ics + WhatsApp share) ----------
PLAN = {
 "en": {
  "title": "Recovery roadmap", "diet_title": "Healing diet and habits", "date": "Date", "step": "Step",
  "disc": "General guidance only. Your doctor decides the final plan.",
  "ms": {"first": "Orthopaedic doctor visit",
         "first_c": "Orthopaedic trauma surgeon visit (surgery assessment)",
         "xray2": "Follow-up X-ray (2 weeks)",
         "xray6": "Follow-up X-ray (6 weeks) and cast review",
         "xray12": "Follow-up X-ray (3 months)",
         "physio": "Start physiotherapy as advised by the doctor"},
  "diet": ["Calcium-rich foods: milk, curd, ragi, green leafy vegetables.",
           "Protein: eggs, dal, fish, sprouts, paneer.",
           "Vitamin D: safe morning sunlight, and supplements only if your doctor advises.",
           "Avoid smoking and alcohol, they slow down bone healing.",
           "Drink enough water and keep the cast dry."]},
 "ta": {
  "title": "குணமடைதல் வழித்தடம்", "diet_title": "எலும்பு குணமாக உணவு மற்றும் பழக்கங்கள்", "date": "தேதி", "step": "செய்ய வேண்டியது",
  "disc": "இது பொது வழிகாட்டுதல் மட்டுமே. இறுதி திட்டத்தை உங்கள் மருத்துவர் முடிவு செய்வார்.",
  "ms": {"first": "எலும்பு மருத்துவரைச் சந்திக்கவும்",
         "first_c": "எலும்பு அறுவை சிகிச்சை நிபுணரைச் சந்திக்கவும் (அறுவை சிகிச்சை மதிப்பீடு)",
         "xray2": "தொடர் எக்ஸ்-ரே (2 வாரம்)",
         "xray6": "தொடர் எக்ஸ்-ரே (6 வாரம்) மற்றும் கட்டு பரிசோதனை",
         "xray12": "தொடர் எக்ஸ்-ரே (3 மாதம்)",
         "physio": "மருத்துவர் சொன்னபடி பிசியோதெரபி தொடங்கவும்"},
  "diet": ["கால்சியம் நிறைந்த உணவு: பால், தயிர், கேழ்வரகு, கீரை வகைகள்.",
           "புரதம்: முட்டை, பருப்பு, மீன், முளைகட்டிய தானியங்கள், பன்னீர்.",
           "வைட்டமின் D: காலை இளம் வெயில். மருத்துவர் சொன்னால் மட்டுமே மாத்திரை.",
           "புகைப்பிடித்தல், மது தவிர்க்கவும். அவை எலும்பு குணமாவதை தாமதப்படுத்தும்.",
           "போதுமான தண்ணீர் குடிக்கவும், கட்டு (cast) நனையாமல் பார்த்துக்கொள்ளவும்."]},
 "hi": {
  "title": "रिकवरी रोडमैप", "diet_title": "ठीक होने के लिए खान-पान और आदतें", "date": "तारीख", "step": "क्या करना है",
  "disc": "यह केवल सामान्य मार्गदर्शन है। अंतिम योजना आपके डॉक्टर तय करेंगे।",
  "ms": {"first": "हड्डी रोग विशेषज्ञ से मिलें",
         "first_c": "हड्डी के सर्जन से मिलें (सर्जरी का मूल्यांकन)",
         "xray2": "फॉलो-अप एक्स-रे (2 सप्ताह)",
         "xray6": "फॉलो-अप एक्स-रे (6 सप्ताह) और कास्ट की जांच",
         "xray12": "फॉलो-अप एक्स-रे (3 महीने)",
         "physio": "डॉक्टर की सलाह से फिजियोथेरेपी शुरू करें"},
  "diet": ["कैल्शियम वाले खाद्य पदार्थ: दूध, दही, रागी, हरी पत्तेदार सब्जियां।",
           "प्रोटीन: अंडे, दाल, मछली, अंकुरित अनाज, पनीर।",
           "विटामिन D: सुबह की हल्की धूप। सप्लीमेंट केवल डॉक्टर की सलाह से।",
           "धूम्रपान और शराब से बचें, ये हड्डी जुड़ने में देर करते हैं।",
           "पर्याप्त पानी पिएं और कास्ट को सूखा रखें।"]},
}
MS_SIMPLE = [(1, "first"), (14, "xray2"), (42, "xray6"), (49, "physio")]
MS_COMM = [(1, "first_c"), (14, "xray2"), (42, "xray6"), (56, "physio"), (84, "xray12")]

def plan_items(p, code, start_text=""):
    """Returns [(date, text)]. start_text = optional YYYY-MM-DD, else the registration date."""
    start = None
    if start_text and str(start_text).strip():
        try: start = datetime.strptime(str(start_text).strip(), "%Y-%m-%d").date()
        except ValueError: start = None
    if start is None:
        start = datetime.strptime(str(p["date"]), DT_FMT).date()
    comm = "comminuted" in (p["prediction"] or "").lower()
    seq = MS_COMM if comm else MS_SIMPLE
    return [(start + timedelta(days=d), PLAN[code]["ms"][k]) for d, k in sorted(seq)]

def make_ics(p, items):
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//FractureCare//Care Plan//EN"]
    for d, text in items:
        safe = text.replace("\\", "\\\\").replace(",", "\\,").replace(";", "\\;")
        lines += ["BEGIN:VEVENT", f"UID:{uuid.uuid4()}@fracturecare", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{d.strftime('%Y%m%d')}",
                  f"DTEND;VALUE=DATE:{(d + timedelta(days=1)).strftime('%Y%m%d')}",
                  f"SUMMARY:FractureCare - {safe}",
                  "BEGIN:VALARM", "ACTION:DISPLAY", "DESCRIPTION:FractureCare reminder", "TRIGGER:-P1D", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    path = os.path.join(REPORT_DIR, f"careplan_{p['id']}.ics")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")
    return path

def care_plan(pid, lang_label, start_text=""):
    try:
        p = _patient(pid)
        if not p: return "Patient ID not found.", None
        code = LANGS[lang_label]; PL = PLAN[code]; T = TR[code]; V = VOICE[code]
        items = plan_items(p, code, start_text)
        ics = make_ics(p, items)
        comm = "comminuted" in (p["prediction"] or "").lower()
        _, urg = get_treatment(p["prediction"])
        rows = "\n".join(f"| {d.strftime('%d %b %Y')} | {t} |" for d, t in items)
        diet = "\n".join(f"- {x}" for x in PL["diet"])
        short = (f"FractureCare\n{T['patient']}: {p['name']}\n{T['result']}: {V['comm'] if comm else V['simple']}\n"
                 f"{T['urgency']}: {T['urg'].get(urg, urg)}\n108")
        wa = "https://wa.me/?text=" + urllib.parse.quote(short)
        md = (f"### {PL['title']} - {p['name']}\n\n| {PL['date']} | {PL['step']} |\n|---|---|\n{rows}\n\n"
              f"#### {PL['diet_title']}\n{diet}\n\n*{PL['disc']}*\n\n"
              f"[📲 Share short summary on WhatsApp]({wa})\n\n"
              f"📅 Download the calendar file below and open it on your phone to get reminders.")
        return md, ics
    except Exception as e:
        traceback.print_exc()
        return f"ERROR: {type(e).__name__}: {e}", None

# ---------- 1c. FULL REPORT FILE IN SELECTED LANGUAGE ----------
REPORT_CSS = """
body{font-family:'Noto Sans Tamil','Noto Sans Devanagari','Noto Sans',sans-serif;font-size:12px;margin:0}
h1{font-size:20px;margin:0 0 8px} h2{font-size:15px;margin:14px 0 4px}
table{border-collapse:collapse;width:100%} td{border:1px solid #999;padding:4px 6px}
td:first-child{background:#f3f3f3;width:35%}
.imgs{display:flex;gap:6px} .imgs div{flex:1;text-align:center;font-size:10px} .imgs img{width:100%}
.note{color:#666;font-size:10px;margin-top:14px}
"""

def local_report_file(pid, lang_label):
    try:
        p = _patient(pid)
        if not p: return None, "Patient ID not found."
        code = LANGS[lang_label]; T = TR[code]; V = VOICE[code]; PL = PLAN[code]
        level, weeks, why = healing_risk(p["age"], p["bmi"], p["prediction"])
        _, urg = get_treatment(p["prediction"])
        comm = "comminuted" in (p["prediction"] or "").lower()
        tx = T["tx_c"] if comm else T["tx_s"]
        why_txt = ", ".join(T["why"].get(w, w) for w in why) or T["none"]
        weeks_txt = weeks.replace(" weeks", "") + " " + T["weeks"]

        xi = Image.open(p["xray"]).convert("RGB")
        r = analyze_fracture_location(xi)
        box, heat = draw_fracture_boxes(xi, r), generate_gradcam_overlay(xi, r)

        rows = [(T["patient"], _e(str(p["name"]))),
                (T["age"], f"{p['age']} / {_e(T['gender'].get(p['gender'], str(p['gender'])))}"),
                (T["result"], f"{_e(V['comm'] if comm else V['simple'])} ({p['confidence']}% {T['conf']})"),
                (T["urgency"], _e(T["urg"].get(urg, urg))),
                (T["risk"], _e(T["lvl"].get(level, level))),
                (T["heal"], _e(weeks_txt)),
                (T["factors"], _e(why_txt))]
        table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
        li = "".join(f"<li>{_e(t)}</li>" for t in tx)
        plan_li = "".join(f"<li>{d.strftime('%d %b %Y')} - {_e(t)}</li>" for d, t in plan_items(p, code))
        diet_li = "".join(f"<li>{_e(x)}</li>" for x in PL["diet"])
        page = (f"<!doctype html><html><head><meta charset='utf-8'><style>{REPORT_CSS}</style></head><body>"
                f"<h1>FractureCare</h1><table>{table}</table>"
                f"<h2>{T['guide']}</h2><ul>{li}</ul>"
                f"<h2>{PL['title']}</h2><ul>{plan_li}</ul>"
                f"<h2>{PL['diet_title']}</h2><ul>{diet_li}</ul>"
                f"<div class='imgs'><div><img src='{_b64(xi, 500)}'>X-ray</div>"
                f"<div><img src='{_b64(box, 500)}'>Fracture boxes</div>"
                f"<div><img src='{_b64(heat, 500)}'>Grad-CAM</div></div>"
                f"<p><b>{_e(T['end'])}</b></p>"
                f"<p class='note'>{_e(PL['disc'])}<br>{_e(str(p['date']))} | Patient ID {p['id']}</p></body></html>")

        base = os.path.join(REPORT_DIR, f"report_{p['id']}_{code}")
        with open(base + ".html", "w", encoding="utf-8") as f:
            f.write(page)
        try:
            from weasyprint import HTML
            HTML(string=page).write_pdf(base + ".pdf")
            return base + ".pdf", "PDF ready."
        except Exception as e:
            return base + ".html", f"PDF failed ({type(e).__name__}); HTML report given. Open it in a browser and print as PDF."
    except Exception as e:
        traceback.print_exc()
        return None, f"ERROR: {type(e).__name__}: {e}"

def voice_report(pid, lang_label):
    try:
        p = _patient(pid)
        if not p: return "Patient ID not found.", None
        code = LANGS[lang_label]; V = VOICE[code]
        comm = "comminuted" in (p["prediction"] or "").lower()
        _, weeks, _ = healing_risk(p["age"], p["bmi"], p["prediction"])
        text = V["tpl"].format(name=p["name"], type=V["comm"] if comm else V["simple"],
                               urg=V["high"] if comm else V["mod"],
                               adv=V["adv_c"] if comm else V["adv_s"],
                               weeks=weeks.replace(" weeks", ""))
        path = os.path.join(REPORT_DIR, f"voice_{p['id']}_{code}.mp3")
        try:
            gTTS(text=text, lang=code).save(path)
        except Exception as e:
            return text + f"\n\n[Audio failed (internet needed): {type(e).__name__}: {e}]", None
        return text, path
    except Exception as e:
        traceback.print_exc()
        return f"ERROR: {type(e).__name__}: {e}", None

# ---------- 2. HEALING TRACKER ----------
def _side_by_side(a, b, ta, tb, h=480):
    def fit(im):
        im = im.convert("RGB"); return im.resize((max(1, int(im.width * h / im.height)), h))
    a, b = fit(a), fit(b)
    canvas = Image.new("RGB", (a.width + b.width + 10, h + 30), "white")
    canvas.paste(a, (0, 30)); canvas.paste(b, (a.width + 10, 30))
    d = ImageDraw.Draw(canvas); d.text((5, 8), ta, fill="black"); d.text((a.width + 15, 8), tb, fill="black")
    return canvas

def timeline_plot(pid):
    p = _patient(pid)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    if not p:
        ax.text(0.5, 0.5, "No patient", ha="center"); plt.close(fig); return fig
    rows = _query("SELECT date, progress FROM followups WHERE patient_id=? ORDER BY id", (p["id"],))
    labels = [str(p["date"])[:10]] + [str(r[0])[:10] for r in rows]
    ys = [0] + [float(r[1]) for r in rows]
    ax.plot(range(len(ys)), ys, marker="o", color="#2563eb")
    ax.set_xticks(range(len(ys))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("AI healing index (%)"); ax.set_title(f"Healing timeline - Patient #{p['id']}")
    ax.grid(alpha=.3); fig.tight_layout(); plt.close(fig)
    return fig

def add_followup(pid, img, note):
    try:
        p = _patient(pid)
        if not p: return "Patient ID not found.", None, None
        if img is None: return "Upload the follow-up X-ray.", None, timeline_plot(pid)
        base_img = Image.open(p["xray"]).convert("RGB")
        base_p = float(p["hf_probability"] or 0)
        base_boxes = json.loads(p["hf_boxes"] or "[]") if p["hf_flagged"] else []
        r = analyze_fracture_location(img)
        new_p = float(r["probability"]); new_n = len(r["boxes"]) if r["flagged"] else 0
        prob_drop = max(0.0, min(1.0, 1 - new_p / max(base_p, 1e-6)))
        box_drop = max(0.0, min(1.0, 1 - new_n / len(base_boxes))) if base_boxes else prob_drop
        progress = round(100 * (0.7 * prob_drop + 0.3 * box_drop), 1)

        path = os.path.join(UPLOAD_DIR, f"followup_{uuid.uuid4().hex}.jpg")
        img.convert("RGB").save(path, "JPEG")
        conn = get_connection()
        conn.execute("INSERT INTO followups (patient_id, xray, date, hf_probability, n_boxes, progress, note) VALUES (?,?,?,?,?,?,?)",
                     (p["id"], path, datetime.now().strftime(DT_FMT), new_p, new_n, progress, note or ""))
        conn.commit(); conn.close()

        label = ("Good improvement" if progress >= 60 else "Partial improvement" if progress >= 25
                 else "No clear change yet")
        warn = "" if p["hf_flagged"] else "\n\n> Baseline X-ray was not flagged, so this index is not meaningful for this patient."
        summary = f"""### Healing Tracker - Patient #{p['id']} ({_e(str(p['name']))})

| | Baseline | Follow-up |
|---|---|---|
| Fracture probability | {base_p*100:.1f}% | {new_p*100:.1f}% |
| Fracture regions flagged | {len(base_boxes)} | {new_n} |

**AI healing index: {progress}%** - {label}{warn}

*Experimental indicator from the localization model only. Use the same X-ray view/position for comparison. Healing is confirmed by the treating doctor, not by this tool.*"""
        base_vis = draw_fracture_boxes(base_img, {"flagged": bool(base_boxes), "boxes": base_boxes})
        new_vis = draw_fracture_boxes(img.convert("RGB"), r)
        return summary, _side_by_side(base_vis, new_vis, "BASELINE", "FOLLOW-UP"), timeline_plot(pid)
    except Exception as e:
        traceback.print_exc()
        return f"ERROR: {type(e).__name__}: {e}", None, None

# ---------- 3. DOCTOR SHARE (QR + link + handoff PDF) ----------
def _base_url(override):
    u = (override or "").strip() or setting("APP_BASE_URL", "")
    return u.rstrip("/")

def make_handoff_pdf(p, link, qr_path, expires):
    st = getSampleStyleSheet()
    small = ParagraphStyle("lk", parent=st["Normal"], fontSize=7, wordWrap="CJK")
    pdf = os.path.join(REPORT_DIR, f"handoff_{p['id']}.pdf")
    doc = SimpleDocTemplate(pdf, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    rows = [["Patient ID", str(p["id"])], ["Name", Paragraph(_e(str(p["name"])), st["Normal"])],
            ["Age / Gender", f"{p['age']} / {p['gender']}"],
            ["AI classification", Paragraph(_e(f"{p['prediction']} ({p['confidence']}%)"), st["Normal"])],
            ["Link valid until", expires]]
    t = Table(rows, colWidths=[40*mm, 120*mm])
    t.setStyle(TableStyle([("GRID", (0,0), (-1,-1), .5, colors.grey), ("BACKGROUND", (0,0), (0,-1), colors.whitesmoke)]))
    story = [Paragraph("FractureCare - Doctor Handoff", st["Title"]), Spacer(1, 8), t, Spacer(1, 14),
             Paragraph("Scan this QR to open the full case (X-ray, bounding boxes, Grad-CAM, AI report):", st["Normal"]),
             Spacer(1, 8), PDFImage(qr_path, width=60*mm, height=60*mm), Spacer(1, 6),
             Paragraph(_e(link), small), Spacer(1, 14),
             Paragraph("<i>Research demonstration only. Not a medical diagnosis. The link expires automatically.</i>", st["Normal"])]
    doc.build(story)
    return pdf

def create_share(pid, base_override, hours):
    try:
        p = _patient(pid)
        if not p: return "", None, None, "Patient ID not found."
        base = _base_url(base_override)
        token = secrets.token_urlsafe(16)
        exp = (datetime.now() + timedelta(hours=float(hours or 48))).strftime(DT_FMT)
        conn = get_connection()
        conn.execute("INSERT INTO share_links (token, patient_id, expires) VALUES (?,?,?)", (token, p["id"], exp))
        conn.commit(); conn.close()
        link = f"{base}/?case={token}" if base else f"(base URL unknown) ?case={token}"
        qr = qrcode.make(link).convert("RGB")
        qr_path = os.path.join(REPORT_DIR, f"qr_{p['id']}.png"); qr.save(qr_path)
        pdf = make_handoff_pdf(p, link, qr_path, exp)
        note = f"Link created, valid until {exp}." + ("" if base else " Set APP_BASE_URL to your deployed Streamlit URL and generate the link again.")
        return link, qr, pdf, note
    except Exception as e:
        traceback.print_exc()
        return "", None, None, f"ERROR: {type(e).__name__}: {e}"

def _b64(img, w=900):
    im = img.convert("RGB"); im.thumbnail((w, w))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def case_view(token):
    try:
        token = (token or "").strip()
        if not token: return "<p>Enter a case token, or open the QR link.</p>"
        row = _query("SELECT patient_id, expires FROM share_links WHERE token=?", (token,))
        if not row: return "<p style='color:#b91c1c'>Invalid link.</p>"
        pid, exp = row[0]
        if datetime.now() > datetime.strptime(exp, DT_FMT):
            return "<p style='color:#b91c1c'>This link has expired. Ask the patient to generate a new one.</p>"
        p = _patient(pid)
        xi = Image.open(p["xray"]).convert("RGB")
        r = analyze_fracture_location(xi)
        box, heat = draw_fracture_boxes(xi, r), generate_gradcam_overlay(xi, r)
        tx, level = get_treatment(p["prediction"])
        _, weeks, why = healing_risk(p["age"], p["bmi"], p["prediction"])
        ag_label, ag_notes = agreement_check(p["confidence"], r)
        fu = _query("SELECT date, progress FROM followups WHERE patient_id=? ORDER BY id DESC LIMIT 1", (p["id"],))
        fu_html = f"<div>Latest follow-up ({_e(str(fu[0][0])[:10])}): AI healing index <b>{fu[0][1]}%</b></div>" if fu else ""
        tx_html = "".join(f"<li>{_e(t)}</li>" for t in tx)
        bp = pretty_part(p["body_part"]) if p["body_part"] else "N/A"
        return f"""<div style="border:1px solid #d0d7de;border-radius:12px;padding:16px">
        <h3>Case #{p['id']} - {_e(str(p['name']))} ({p['age']} / {_e(str(p['gender']))})</h3>
        <div>Date: {_e(str(p['date']))} | Location: {_e(str(p['location']))}</div>
        <div><b>Classification:</b> {_e(str(p['prediction']))} ({p['confidence']}%) | <b>Urgency:</b> {level}</div>
        <div><b>Localization AI:</b> fracture probability {float(r['probability'])*100:.2f}%, flagged: {r['flagged']}, regions: {len(r['boxes'])}</div>
        <div><b>AI agreement check:</b> {_e(ag_label)}</div>
        <div><b>Body part (experimental):</b> {_e(bp)} | <b>Est. healing:</b> {weeks} | <b>Risk factors:</b> {_e(', '.join(why) or 'none')}</div>
        {fu_html}
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
          <div><div>X-ray</div><img src="{_b64(xi)}" style="max-width:300px"></div>
          <div><div>Fracture boxes</div><img src="{_b64(box)}" style="max-width:300px"></div>
          <div><div>Grad-CAM</div><img src="{_b64(heat)}" style="max-width:300px"></div>
        </div>
        <div style="margin-top:8px"><b>Default guidance:</b><ul>{tx_html}</ul></div>
        <p style="color:#777;font-size:.85em">Link valid until {_e(exp)}. Research demonstration only, not a medical diagnosis.</p></div>"""
    except Exception as e:
        traceback.print_exc()
        return f"<p>Error: {_e(type(e).__name__)}: {_e(str(e))}</p>"


# ================================ RAG DOCUMENTATION ASSISTANT ================================
RAG_PDF_PATH = os.environ.get(
    "RAG_PDF_PATH",
    "FractureCare_10_Page_RAG_Knowledge_Base.pdf"
)

if "RAG_INDEX" not in st.session_state:
    st.session_state.RAG_INDEX = None
    st.session_state.RAG_EMBED_MODEL = None
    st.session_state.RAG_CHUNKS = []
    st.session_state.RAG_CLIENT = None
    st.session_state.RAG_STATUS = "RAG is not initialized."


def load_rag_pdf(pdf_path):
    from pypdf import PdfReader
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"RAG PDF not found: {pdf_path}")
    reader = PdfReader(pdf_path)
    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("No readable text was extracted from the RAG PDF.")
    return text


def create_rag_chunks(full_text, chunksize=500, overlap=100):
    if chunksize <= 0 or overlap < 0 or overlap >= chunksize:
        raise ValueError("chunksize must be positive and overlap must be between 0 and chunksize - 1.")
    chunks = []
    start = 0
    step = chunksize - overlap
    while start < len(full_text):
        chunk = full_text[start:start + chunksize]
        if chunk.strip():
            chunks.append(chunk)
        start += step
    return chunks


def initialize_rag():
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        from groq import Groq

        api_key = setting("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to Streamlit Secrets.")

        full_text = load_rag_pdf(RAG_PDF_PATH)
        chunks = create_rag_chunks(full_text, chunksize=500, overlap=100)
        if not chunks:
            raise ValueError("The RAG PDF did not produce any text chunks.")

        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = embed_model.encode(chunks, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)
        vector_index = faiss.IndexFlatIP(vectors.shape[1])
        vector_index.add(vectors)

        st.session_state.RAG_INDEX = vector_index
        st.session_state.RAG_EMBED_MODEL = embed_model
        st.session_state.RAG_CHUNKS = chunks
        st.session_state.RAG_CLIENT = Groq(api_key=api_key)
        
        st.session_state.RAG_STATUS = (
            f"Ready — documentation loaded and indexed ({len(chunks)} chunks)."
        )
    except Exception as exc:
        st.session_state.RAG_INDEX = None
        st.session_state.RAG_EMBED_MODEL = None
        st.session_state.RAG_CHUNKS = []
        st.session_state.RAG_CLIENT = None
    
        st.session_state.RAG_STATUS = (
            f"RAG unavailable: {type(exc).__name__}: {exc}"
        )


def retrieve_rag_content(question, num_chunks=3):

    if (
        st.session_state.RAG_INDEX is None
        or st.session_state.RAG_EMBED_MODEL is None
    ):
        raise RuntimeError(st.session_state.RAG_STATUS)

    import faiss

    query_vector = st.session_state.RAG_EMBED_MODEL.encode(
        [question],
        convert_to_numpy=True
    )

    query_vector = np.asarray(query_vector, dtype=np.float32)

    faiss.normalize_L2(query_vector)

    chunks = st.session_state.RAG_CHUNKS

    _, indices = st.session_state.RAG_INDEX.search(
        query_vector,
        min(num_chunks, len(chunks))
    )

    return "\n\n".join(
        chunks[i] for i in indices[0] if i >= 0
    )


def answer_rag_question(question):

    if not question or not str(question).strip():
        return "Please enter a question about the FractureCare documentation."

    if st.session_state.RAG_CLIENT is None:
        return (
            f"**RAG is not ready.**\n\n"
            f"{st.session_state.RAG_STATUS}"
        )

    try:
        background = retrieve_rag_content(
            str(question).strip(),
            num_chunks=3
        )

        if not background.strip():
            return "Information Missing — no relevant documentation content was retrieved."

        prompt = (
            "You are a professional AI assistant. Answer the user's question using ONLY the "
            "document background below. Do not invent, assume, or add outside facts. "
            "If the information is not available in the background, reply exactly: Information Missing.\n\n"
            "Document Background:\n" + background +
            "\n\nUser Question: " + str(question).strip() + "\nAnswer:"
        )

        response = st.session_state.RAG_CLIENT.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
        )

        return response.choices[0].message.content or "Information Missing."

    except Exception as exc:
        return f"**RAG error:** {type(exc).__name__}: {exc}"

# RAG is initialized on demand from the Streamlit interface.

# ================================ UI ================================

# ================================ STREAMLIT UI ================================
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.fc-header {text-align:center; padding:1rem 0 .7rem; border-bottom:2px solid #d9e2ec; margin-bottom:1rem;}
.fc-title {font-size:2.2rem; font-weight:800; letter-spacing:.03em;}
.fc-sub {font-size:1rem; color: #64748b;}
</style>
""", unsafe_allow_html=True)

c1, c2 = st.columns([1, 5])
with c1:
    logo_path = "college_logo.jpg"
    if os.path.exists(logo_path):
        st.image(logo_path, width=105)
with c2:
    st.markdown("""
    <div class="fc-header">
      <div class="fc-title">SETHU INSTITUTE OF TECHNOLOGY</div>
      <div><b>Department of Artificial Intelligence and Data Science</b></div>
      <div class="fc-sub">FractureCare — AI-Based X-ray Classification and Fracture Analysis</div>
    </div>
    """, unsafe_allow_html=True)

st.warning("Research demonstration only. AI outputs are not a medical diagnosis. A qualified orthopaedic professional must review all findings.")
if hf_pipeline is None:
    st.error(
        "FracAtlas localization and Grad-CAM could not be loaded. "
        "The three H5 classifiers and other FractureCare features remain available. "
        f"Setup error: {FRACATLAS_LOAD_ERROR or 'Unknown initialization error'}"
    )
else:
    st.success("FracAtlas localization, Faster R-CNN bounding boxes and Grad-CAM are loaded.")

tabs = st.tabs([
    "Patient Registration", "Fracture Localization", "Patient History",
    "Dashboard", "Find Ortho Specialist", "Reports & Care Plan",
    "Healing Tracker", "Doctor Share / QR", "Doctor View", "Documentation Assistant"
])

def pil_from_upload(upload):
    if upload is None:
        return None
    return Image.open(upload).convert("RGB")

def show_analysis_result(result):
    report, pred, probs, image_path, pid, hf_sum, box_img, heat_img, pdf_path, bp_summary, binary_result = result
    st.session_state["last_patient_id"] = pid
    st.markdown(report)
    st.success(f"Patient ID: {pid}")
    st.write("4-class fracture-pattern prediction:", pred)
    st.json(probs)
    st.subheader("Binary fracture screening")
    st.json(binary_result)
    st.subheader("3-class body-part model")
    st.json(bp_summary)
    st.subheader("Localization")
    st.json(hf_sum)
    col_a, col_b = st.columns(2)
    with col_a:
        if box_img is not None:
            st.image(box_img, caption="FracAtlas Faster R-CNN localization / bounding-box view", use_container_width=True)
    with col_b:
        if heat_img is not None:
            heat_caption = "FracAtlas Grad-CAM heatmap overlay" if hf_sum.get("Localization Available") else "Grad-CAM unavailable — original X-ray shown"
            st.image(heat_img, caption=heat_caption, use_container_width=True)
    if pdf_path and os.path.isfile(pdf_path):
        with open(pdf_path, "rb") as f:
            st.download_button("Download patient PDF report", f.read(), file_name=f"FractureCare_Patient_{pid}.pdf", mime="application/pdf")

# 1. PATIENT REGISTRATION
with tabs[0]:
    st.header("Patient Registration & X-ray Analysis")
    with st.form("patient_registration_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Patient name")
            age = st.number_input("Age", min_value=1, max_value=120, value=25)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_group = st.selectbox("Blood group", ["", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
            email = st.text_input("Email address")
            phone = st.text_input("Phone number")
            location = st.text_input("Location")
            height = st.number_input("Height (cm)", min_value=1.0, value=160.0)
            weight = st.number_input("Weight (kg)", min_value=1.0, value=60.0)
        with col2:
            diabetes = st.selectbox("Diabetes", ["", "No", "Type 1", "Type 2", "Prediabetes", "Not sure"])
            hba1c = st.number_input("Latest HbA1c (%)", min_value=0.0, value=0.0, step=0.1)
            blood_pressure = st.text_input("Blood pressure (e.g. 120/80)")
            bp_control = st.selectbox("BP control / medication", ["", "Controlled", "Uncontrolled", "On medication", "Not known"])
            previous_fracture = st.text_input("Previous fracture")
            smoking = st.selectbox("Smoking", ["", "Never", "Former", "Current", "Not disclosed"])
            alcohol = st.selectbox("Alcohol", ["", "No", "Occasionally", "Regularly", "Not disclosed"])
            fracture_date = st.text_input("Current fracture date (YYYY-MM-DD)")
            current_treatment = st.text_input("Current treatment")
            surgery_history = st.text_input("Surgery history")
            followup_details = st.text_input("Follow-up details")
        photo_upload = st.file_uploader("Patient passport-size photo", type=["jpg", "jpeg", "png"], key="patient_photo")
        xray_upload = st.file_uploader("Upload X-ray image", type=["jpg", "jpeg", "png"], key="patient_xray")
        submitted = st.form_submit_button("Analyze X-ray", type="primary", use_container_width=True)
    if submitted:
        try:
            patient_photo = pil_from_upload(photo_upload)
            xray = pil_from_upload(xray_upload)
            if hba1c == 0: hba1c = None
            with st.spinner("Running binary screening, fracture-pattern and body-part models..."):
                result = analyze_patient(
                    name, age, height, weight, blood_group, gender, email, phone, location,
                    diabetes, hba1c, blood_pressure, bp_control, previous_fracture,
                    smoking, alcohol, fracture_date, current_treatment, surgery_history,
                    followup_details, xray, patient_photo
                )
            show_analysis_result(result)
        except Exception as e:
            st.exception(e)
    if st.session_state.get("last_patient_id"):
        st.caption(f"Latest patient ID: {st.session_state['last_patient_id']}")

# 2. LOCALIZATION
with tabs[1]:
    st.header("Fracture Localization AI")
    loc_upload = st.file_uploader("Upload X-ray", type=["jpg", "jpeg", "png"], key="loc_xray")
    if st.button("Analyze fracture region", key="loc_button", type="primary"):
        try:
            img = pil_from_upload(loc_upload)
            loc_summary_result, box_img, heat_img, bp_summary = localization_only(img)
            st.subheader("Localization details"); st.json(loc_summary_result)
            st.subheader("Body-part model"); st.json(bp_summary)
            a, b = st.columns(2)
            if box_img is not None:
                a.image(box_img, caption="FracAtlas Faster R-CNN bounding-box view", use_container_width=True)
            if heat_img is not None:
                heat_caption = "FracAtlas Grad-CAM heatmap overlay" if loc_summary_result.get("Localization Available") else "Grad-CAM unavailable — original X-ray shown"
                b.image(heat_img, caption=heat_caption, use_container_width=True)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")

# 3. HISTORY
with tabs[2]:
    st.header("Patient History")
    pid_search = st.number_input("Patient ID", min_value=0, step=1, value=0, key="history_pid")
    if st.button("Search patient", key="search_patient"):
        rows = search_patient(pid_search)
        st.dataframe(pd.DataFrame(rows, columns=HISTORY_COLS.split(", ")), use_container_width=True)
    if st.button("Show latest 10 patients", key="latest_patients"):
        rows = all_patients()
        st.dataframe(pd.DataFrame(rows, columns=HISTORY_COLS.split(", ")), use_container_width=True)

# 4. DASHBOARD
with tabs[3]:
    st.header("FractureCare Dashboard — Triage Queue")
    summary, dashboard_rows = dashboard()
    st.markdown(summary)
    dashboard_cols = ["Urgency", "ID", "Name", "Age", "Height", "Weight", "BMI", "Prediction", "Confidence", "Localization probability", "Flagged", "Date"]
    st.dataframe(pd.DataFrame(dashboard_rows, columns=dashboard_cols), use_container_width=True)
    delete_id = st.number_input("Patient ID to delete", min_value=0, step=1, key="delete_patient_id")
    if st.button("Delete patient record", type="secondary"):
        status, _, _ = delete_patient(delete_id)
        st.warning(status)
        st.rerun()

# 5. ORTHO FINDER
with tabs[4]:
    st.header("Find Nearby Orthopaedic Care")
    st.caption("Enter a place or area. Live GPS is not automatically requested in this Streamlit version.")
    ortho_pid = st.number_input("Patient ID (optional)", min_value=0, step=1, key="ortho_pid")
    ortho_class = st.selectbox("Or choose fracture class", [""] + CLASS_NAMES)
    place = st.text_input("Area / city / location", placeholder="e.g. Kariapatti, Tamil Nadu")
    body_part_choice = st.selectbox("Injured area", list(BODY_PARTS.keys()))
    radius = st.slider("Search radius (km)", 2, 50, 15)
    symptoms = st.multiselect("Symptoms / warning signs", SYMPTOMS)
    if st.button("Find nearby orthopaedic care", type="primary"):
        try:
            result_html = find_ortho(
                ortho_pid if ortho_pid else None, ortho_class or None,
                None, None, place, body_part_choice, radius, symptoms
            )
            st.markdown(result_html, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")

# 6. REPORTS / CARE PLAN / VOICE / EMAIL / TRANSLATE
with tabs[5]:
    st.header("Patient Reports & Care Plan")
    rpt_pid = st.number_input("Patient ID", min_value=0, step=1, key="report_pid")
    language = st.selectbox("Language", list(LANGS.keys()), index=0)
    a, b, c = st.columns(3)
    with a:
        if st.button("Translate report"):
            st.text_area("Translated report", translate_report(rpt_pid, language), height=260)
    with b:
        if st.button("Generate PDF report"):
            pdf_path, status = local_report_file(rpt_pid, language)
            st.info(status)
            if pdf_path and os.path.isfile(pdf_path):
                with open(pdf_path, "rb") as f:
                    st.download_button("Download translated PDF", f.read(), file_name=os.path.basename(pdf_path), mime="application/pdf")
    with c:
        if st.button("Generate voice report"):
            voice_text, audio_path = voice_report(rpt_pid, language)
            st.text_area("Voice script", voice_text, height=160)
            if audio_path and os.path.isfile(audio_path):
                st.audio(audio_path)
    st.divider()
    start_date = st.text_input("Care plan start date (optional, YYYY-MM-DD)")
    if st.button("Create care plan and calendar"):
        care_text, ics_path = care_plan(rpt_pid, language, start_date)
        st.markdown(care_text)
        if ics_path and os.path.isfile(ics_path):
            with open(ics_path, "rb") as f:
                st.download_button("Download calendar reminders (.ics)", f.read(), file_name=os.path.basename(ics_path), mime="text/calendar")
    st.divider()
    if st.button("Email PDF report to saved patient email"):
        st.info(email_existing_patient(rpt_pid))

# 7. HEALING TRACKER
with tabs[6]:
    st.header("Healing Tracker — Follow-up X-ray")
    heal_pid = st.number_input("Patient ID", min_value=0, step=1, key="healing_pid")
    followup_upload = st.file_uploader("Upload follow-up X-ray", type=["jpg", "jpeg", "png"], key="followup_xray")
    note = st.text_input("Follow-up note (optional)")
    if st.button("Compare with baseline X-ray"):
        try:
            status, comparison_img, fig = add_followup(heal_pid, pil_from_upload(followup_upload), note)
            st.info(status)
            if comparison_img is not None: st.image(comparison_img, use_container_width=True)
            if fig is not None: st.pyplot(fig)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
    if st.button("Show healing timeline"):
        st.pyplot(timeline_plot(heal_pid))

# 8. DOCTOR SHARE
with tabs[7]:
    st.header("Doctor Share — Secure Link and QR")
    share_pid = st.number_input("Patient ID", min_value=0, step=1, key="share_pid")
    public_url = st.text_input("Public Streamlit app URL", value=setting("APP_BASE_URL", ""))
    valid_hours = st.slider("Link valid for (hours)", 1, 168, 48)
    if st.button("Generate QR and share link"):
        link, qr_img, pdf_path, status = create_share(share_pid, public_url, valid_hours)
        st.info(status)
        if link: st.code(link)
        if qr_img is not None: st.image(qr_img, width=220)
        if pdf_path and os.path.isfile(pdf_path):
            with open(pdf_path, "rb") as f:
                st.download_button("Download doctor handoff PDF", f.read(), file_name=os.path.basename(pdf_path), mime="application/pdf")

# 9. DOCTOR VIEW
with tabs[8]:
    st.header("Doctor View")
    query_case = st.query_params.get("case", "")
    case_token = st.text_input("Case token", value=query_case)
    if st.button("View shared case"):
        st.markdown(case_view(case_token), unsafe_allow_html=True)

# 10. RAG DOCUMENTATION
with tabs[9]:
    st.header("FractureCare Documentation Assistant")
    st.caption("Optional: requires the documentation PDF in assets/ and GROQ_API_KEY in Streamlit Secrets.")
    if st.button("Initialize documentation assistant"):
        with st.spinner("Loading PDF and building the retrieval index..."):
            initialize_rag()
        st.info(st.session_state.RAG_STATUS)
    question = st.text_area("Ask a question about the project documentation")
    if st.button("Ask documentation"):
        st.markdown(answer_rag_question(question))

st.divider()
st.caption("FractureCare | AI Research Prototype | Research use only — not a medical diagnosis.")
