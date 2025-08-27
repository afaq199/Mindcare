from flask import Flask, render_template, request, redirect, url_for, flash, Response, stream_with_context
from werkzeug.utils import secure_filename
from datetime import datetime
import os, cv2
import numpy as np

# -------------------------- Flask setup --------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = "dev-secret"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB uploads
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
app.config["RESULT_FOLDER"] = os.path.join("static", "results")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
def allowed_file(fn: str) -> bool:
    return "." in fn and fn.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- Emotion detector + helpers ----------------
try:
    from fer import FER
    fer = FER(mtcnn=True)  # better face crops inside FER
    print("FER enabled with MTCNN")
except Exception as e:
    fer = None
    print("FER disabled:", e)

def scores_from_emotions(em_probs: dict) -> dict:
    """
    Map FER probabilities -> coarse anxiety-like / depression-like scores (0..1).
    Heuristic for educational purposes only (NOT diagnostic).
    """
    # pull probs safely
    fear     = float(em_probs.get("fear", 0))
    angry    = float(em_probs.get("angry", 0))
    surprise = float(em_probs.get("surprise", 0))
    sad      = float(em_probs.get("sad", 0))
    neutral  = float(em_probs.get("neutral", 0))
    disgust  = float(em_probs.get("disgust", 0))
    happy    = float(em_probs.get("happy", 0))

    # simple weighted mix
    anxiety = 0.60*fear + 0.20*angry + 0.20*surprise
    depression = 0.70*sad + 0.20*neutral + 0.10*disgust

    # dampen if strong positive affect
    if happy > 0.6 and max(anxiety, depression) < 0.5:
        anxiety *= 0.5
        depression *= 0.5

    if max(anxiety, depression) < 0.35:
        t = "uncertain"
    elif anxiety >= depression:
        t = "anxiety-like"
    else:
        t = "depression-like"

    return {
        "anxiety": round(min(1.0, anxiety), 3),
        "depression": round(min(1.0, depression), 3),
        "type": t
    }

def full_probs_for_crop(crop_rgb):
    """Return FER emotions-prob dict for an RGB crop if available."""
    if fer is None:
        return None
    try:
        dets = fer.detect_emotions(crop_rgb) or []
        if dets:
            return dets[0]["emotions"]
    except Exception:
        pass
    return None

def predict_emotion_better(img_bgr, box, pad=18, target=256):
    """
    Predict top emotion for a face box with padding + consistent resize.
    Returns (label, score, probs_dict or None).
    """
    if fer is None or img_bgr is None:
        return None, None, None

    H, W = img_bgr.shape[:2]
    x, y, w, h = map(int, box)

    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)

    crop_bgr = img_bgr[y0:y1, x0:x1]
    if crop_bgr.size == 0:
        return None, None, None

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_rgb = cv2.resize(crop_rgb, (target, target), interpolation=cv2.INTER_CUBIC)

    # try full probs first
    probs = full_probs_for_crop(crop_rgb)
    if probs:
        label, score = max(probs.items(), key=lambda kv: kv[1])
        return label, float(score), probs

    # fallback
    try:
        label, score = fer.top_emotion(crop_rgb) or (None, None)
        return label, (float(score) if score is not None else None), None
    except Exception:
        return None, None, None

# -------------------------- Routes --------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/health")
def health():
    return {"ok": True, "fer": bool(fer)}, 200

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        user = (request.form.get("username") or "").strip()
        flash(f"Welcome, {user or 'Guest'} (demo only).", "success")
        return redirect(url_for("home"))
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm  = request.form.get("confirm") or ""

        errs = []
        if not name: errs.append("Name is required.")
        if "@" not in email: errs.append("Valid email is required.")
        if len(password) < 6: errs.append("Password must be at least 6 characters.")
        if password != confirm: errs.append("Passwords do not match.")

        if errs:
            for e in errs: flash(e, "danger")
            return render_template("register.html", name=name, email=email)

        flash("Account created! You can log in now.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/contact", methods=["GET","POST"])
def contact():
    if request.method == "POST":
        name = request.form["name"]; email = request.form["email"]; msg = request.form["message"]
        with open("contact_messages.log","a",encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat()} | {name} <{email}>: {msg}\n")
        flash("Thanks! Your message was received.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/support")
def support():
    return render_template("support.html")

# -------- Upload image -> faces + emotions + anxiety/depression --------
@app.route("/face", methods=["GET","POST"])
def face():
    original_url = result_url = None
    faces_count = 0
    emotions = None  # list of dicts: {"label","score","scores":{anxiety,depression,type}}

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename.strip() == "":
            flash("Please choose an image file.", "danger")
            return redirect(url_for("face"))
        if not allowed_file(file.filename):
            flash("Only JPG or PNG files are supported.", "danger")
            return redirect(url_for("face"))

        safe = secure_filename(file.filename)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base, ext = os.path.splitext(safe)
        fname = f"{base}_{stamp}{ext.lower()}"
        in_path  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
        out_path = os.path.join(app.config["RESULT_FOLDER"], f"det_{fname}")

        # decode robustly
        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None:
            flash("Could not read the uploaded file as an image. Try a clear JPG/PNG photo.", "danger")
            return redirect(url_for("face"))

        # save original for UI (best effort)
        try:
            file.stream.seek(0)
            file.save(in_path)
            original_url = url_for("static", filename=f"uploads/{fname}")
        except Exception:
            original_url = None

        try:
            # Haar faces (for boxes)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
            faces_count = int(len(faces))

            emotions = []

            if faces_count > 0:
                for (x,y,w,h) in faces:
                    cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
                    label, score, probs = predict_emotion_better(img, (x,y,w,h))
                    if label is not None:
                        if probs is None:
                            # get probs for mapping if needed
                            pad = 18
                            x0, y0 = max(0, x - pad), max(0, y - pad)
                            x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
                            crop_rgb = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                            probs = full_probs_for_crop(cv2.resize(crop_rgb, (256,256))) or {label: float(score)}

                        scores = scores_from_emotions(probs)

                        emotions.append({
                            "label": label,
                            "score": round(score, 3),
                            "scores": scores
                        })

                        # pretty label above the box
                        text = f"{label}: {score:.2f}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        scale, thickness = 0.8, 2
                        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                        tx, ty = x, max(0, y - th - 8)
                        cv2.rectangle(img, (tx, ty), (tx + tw + 10, ty + th + 10), (0, 255, 0), -1)
                        cv2.putText(img, text, (tx + 5, ty + th + 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

            elif fer is not None:
                # fallback: FER-only detection
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                dets = fer.detect_emotions(rgb) or []
                for d in dets:
                    x, y, w, h = d["box"]
                    cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
                    label, score = max(d["emotions"].items(), key=lambda kv: kv[1])
                    scores = scores_from_emotions(d["emotions"])
                    emotions.append({
                        "label": label,
                        "score": round(float(score), 3),
                        "scores": scores
                    })
                    text = f"{label}: {score:.2f}"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale, thickness = 0.8, 2
                    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                    tx, ty = x, max(0, y - th - 8)
                    cv2.rectangle(img, (tx, ty), (tx + tw + 10, ty + th + 10), (0, 255, 0), -1)
                    cv2.putText(img, text, (tx + 5, ty + th + 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
                faces_count = len(dets)

            cv2.imwrite(out_path, img)
            result_url = url_for("static", filename=f"results/det_{fname}")

        except Exception as e:
            flash(f"Processing error: {e}", "danger")
            return redirect(url_for("face"))

    return render_template("face.html",
                           original_url=original_url,
                           result_url=result_url,
                           faces_count=faces_count,
                           emotions=emotions)

# ------------------- Live webcam streaming (MJPEG) ---------------------
def _open_capture(index=0, width=640, height=480):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap

def generate_frames(use_emotions=False):
    cap = _open_capture(0)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    detector = fer if use_emotions else None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))

            for (x,y,w,h) in faces:
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            if detector is not None and len(faces):
                x,y,w,h = max(faces, key=lambda b: b[2]*b[3])
                label, score, probs = predict_emotion_better(frame, (x,y,w,h))
                if label is not None:
                    scores = scores_from_emotions(probs or {label: float(score)})
                    cv2.putText(frame, f"{scores['type']} ({label}:{score:.2f})",
                                (x, max(0, y-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
    finally:
        cap.release()

@app.route("/camera")
def camera():
    return render_template("camera.html")

@app.route("/video_feed")
def video_feed():
    use_emotions = request.args.get("emotions", "0") == "1"
    return Response(stream_with_context(generate_frames(use_emotions)),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# -------------------------- Run --------------------------
if __name__ == "__main__":
    app.run(debug=True)
