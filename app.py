import io, time, urllib.request, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd, pywt, streamlit as st
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.metrics import structural_similarity
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="AI-Based Intelligent Image Processing", page_icon="🔬", layout="wide")
DATA = Path(__file__).parent / "sample_data"
MODEL = Path(__file__).parent / "models" / "yunet.onnx"
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
ss = st.session_state
ss.setdefault("log", [])

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&display=swap');
h1, h2, h3 {font-family: 'Bricolage Grotesque', sans-serif !important;}
h1 {display: inline-block; padding: 12px 24px !important; margin-bottom: 16px !important;
  --c: linear-gradient(#14532d, #14532d);
  background: var(--c) 0 0/22px 4px, var(--c) 0 0/4px 22px, var(--c) 100% 0/22px 4px, var(--c) 100% 0/4px 22px,
    var(--c) 0 100%/22px 4px, var(--c) 0 100%/4px 22px, var(--c) 100% 100%/22px 4px, var(--c) 100% 100%/4px 22px;
  background-repeat: no-repeat;}
[data-testid="stSidebar"] {background: #e8f3ec;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {color: #1a1a1a;}
[data-testid="stSidebar"] button p, [data-testid="stSidebar"] [data-baseweb="select"] * {color: #1a1a1a;}
[data-testid="stImage"] img {border: 1px solid #14532d; border-radius: 2px;}
.stApp, [data-testid="stHeader"] {background: #ffffff;}
[data-testid="stAlert"] > div {background: #e8f3ec;}
[data-testid="stAlert"] * {color: #1a1a1a;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, [data-testid="stHeader"] * {color: #1a1a1a !important;}
[data-testid="stFileUploaderDropzone"], [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] input {
  background: #e8f3ec !important; color: #1a1a1a !important;}
[data-testid="stFileUploader"] * {color: #1a1a1a !important;}
.stApp button[data-testid^="stBaseButton"]:not([data-testid*="header"]) {background: #14532d !important; border-color: #14532d !important;}
.stApp button[data-testid^="stBaseButton"]:not([data-testid*="header"]) * {color: #ffffff !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] > div {background: #ffffff !important;}
[data-baseweb="popover"] * {color: #1a1a1a !important;}
</style>""", unsafe_allow_html=True)

# ---------- helpers ----------
def read(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("This file is not a readable image. Choose a JPG or PNG.")
        st.stop()
    s = min(1.0, 960 / max(img.shape[:2]))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img

def gray(i): return i if i.ndim == 2 else cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
def rgb(i): return i if i.ndim == 2 else cv2.cvtColor(i, cv2.COLOR_BGR2RGB)
def png(i): return cv2.imencode(".png", i)[1].tobytes()
def show(col, img, cap): col.image(rgb(img), caption=cap, width="stretch")
def files(split): return sorted((DATA / "images" / split).glob("*.jpg"))

def quality(a, b):
    a, b = gray(a), gray(b)
    mse = float(np.mean((a.astype(float) - b) ** 2))
    psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    return {"MSE": round(mse, 2), "PSNR (dB)": round(float(psnr), 2),
            "SSIM": round(float(structural_similarity(a, b, data_range=255)), 4)}

def result(name, src, fn):
    """Run one operation, then compare, log, commit and download."""
    t = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t) * 1000
    m = {**quality(src, out), "Time (ms)": round(ms, 2)}
    b1, b2, b3 = st.columns(3)
    if b1.button("Commit to pipeline", type="primary", width="stretch"):
        ss.current = out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        st.rerun()
    if b2.button("Log to evaluation", width="stretch"):
        ss.log.append({"Operation": name, **m})
        st.toast("Logged to evaluation")
    b3.download_button("Download PNG", png(out), f"{name}.png", "image/png", width="stretch")
    a = src if src.ndim == out.ndim else gray(src)
    o = out if src.ndim == out.ndim else gray(out)
    wipe, side, diff, met = st.tabs(["Wipe compare", "Side-by-side", "Pixel difference", "Metrics"])
    with wipe:
        cut = int(a.shape[1] * st.slider("Wipe position", 0, 100, 50) / 100)
        mix = o.copy(); mix[:, :cut] = a[:, :cut]
        show(st, mix, f"Left: input | Right: {name}")
    with side:
        l, r = st.columns(2); show(l, src, "Input"); show(r, out, name)
    show(diff, cv2.absdiff(a, o), "Absolute difference")
    met.dataframe(pd.DataFrame([m]), hide_index=True)

# ---------- detectors ----------
def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    w = min(a[0] + a[2], b[0] + b[2]) - x
    h = min(a[1] + a[3], b[1] + b[3]) - y
    inter = max(0, w) * max(0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

def haar(img):
    c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return [tuple(map(int, b)) for b in c.detectMultiScale(cv2.equalizeHist(gray(img)), 1.1, 5, minSize=(24, 24))]

def yunet(img):
    if not MODEL.exists() or MODEL.stat().st_size < 100_000:
        MODEL.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    d = cv2.FaceDetectorYN.create(str(MODEL), "", (img.shape[1], img.shape[0]), 0.7)
    faces = d.detect(img)[1]
    return [] if faces is None else [tuple(map(int, f[:4])) for f in faces]

DETECTORS = {"Haar cascade (baseline)": haar, "YuNet deep model": yunet}

def truth(path, shape):
    lab = DATA / "labels" / path.parent.name / f"{path.stem}.txt"
    h, w = shape[:2]
    boxes = []
    for line in lab.read_text().splitlines() if lab.exists() else []:
        cx, cy, bw, bh = map(float, line.split()[-4:])
        boxes.append((int((cx - bw / 2) * w), int((cy - bh / 2) * h), int(bw * w), int(bh * h)))
    return boxes

# ---------- features ----------
def features(img):
    g = cv2.resize(gray(img), (64, 64))
    h = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    lbp = local_binary_pattern(g, 8, 1, "uniform")
    hist = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]
    return np.concatenate([h, hist])

@st.cache_data(show_spinner="Building face and non-face crops")
def crops(split):
    rng = np.random.default_rng(42)
    X, y = [], []
    for p in files(split):
        img = read(p)
        boxes = truth(p, img.shape)
        for x, yy, w, h in boxes[:3]:
            c = img[max(0, yy):yy + h, max(0, x):x + w]
            if min(c.shape[:2]) < 24: continue
            X.append(features(c)); y.append(1)
            for _ in range(20):
                s = min(max(w, h), min(img.shape[:2]) - 1)
                nx, ny = rng.integers(0, img.shape[1] - s), rng.integers(0, img.shape[0] - s)
                if all(iou((nx, ny, s, s), b) < 0.1 for b in boxes):
                    X.append(features(img[ny:ny + s, nx:nx + s])); y.append(0)
                    break
    return np.array(X), np.array(y)

def save_dataset(uploads, split):
    """Save uploaded images, label .txt files or a ZIP into sample_data."""
    items = []
    for u in uploads:
        if u.name.lower().endswith(".zip"):
            with zipfile.ZipFile(u) as z:
                items += [(n, z.read(n)) for n in z.namelist() if not n.endswith("/")]
        else:
            items.append((u.name, u.getvalue()))
    count = 0
    for name, data in items:
        p = Path(name.replace("\\", "/"))
        part = next((x for x in p.parts if x in ("train", "val")), split)
        ext = p.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png"):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            out = DATA / "images" / part
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{p.stem}.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
            count += 1
        elif ext == ".txt":
            out = DATA / "labels" / part
            out.mkdir(parents=True, exist_ok=True)
            (out / p.name).write_bytes(data)
    return count

# ---------- pages ----------
def overview():
    st.write("One platform for enhancement, frequency analysis, segmentation and face detection.")
    a, b, c = st.columns(3)
    a.metric("Training images", len(files("train"))); b.metric("Unseen test images", len(files("val")))
    c.metric("Image size", f"{img.shape[1]} × {img.shape[0]}")
    show(st, img, name)

def explorer():
    split = st.radio("Split", ["train", "val"], horizontal=True)
    mode = st.radio("Upload", ["Folder", "Files or ZIP"], horizontal=True)
    ups = st.file_uploader("Upload dataset", ["jpg", "jpeg", "png", "txt", "zip"],
                           accept_multiple_files="directory" if mode == "Folder" else True, key=mode)
    if ups and st.button("Save to dataset", type="primary"):
        ss.saved = save_dataset(ups, split)
        st.rerun()
    if "saved" in ss:
        st.success(f"{ss.pop('saved')} images saved.")
    fs = files(split)
    if not fs:
        return st.info("No images in this split yet. Upload them above.")
    with st.expander("Delete photos"):
        every = st.checkbox(f"Select all {len(fs)} photos in {split}")
        chosen = fs if every else st.multiselect("Photos to delete", fs, format_func=lambda p: p.name)
        sure = st.checkbox("Yes, delete them permanently")
        if st.button("Delete photos", disabled=not (chosen and sure)):
            for p in chosen:
                p.unlink(missing_ok=True)
                (DATA / "labels" / split / f"{p.stem}.txt").unlink(missing_ok=True)
            ss.pop("batch", None)
            crops.clear()
            st.rerun()
    start = st.number_input("Start at image", 0, max(0, len(fs) - 1), 0, 8)
    cols = st.columns(4)
    for i, p in enumerate(fs[start:start + 8]):
        im = read(p)
        for x, y, w, h in truth(p, im.shape):
            cv2.rectangle(im, (x, y), (x + w, y + h), (46, 184, 255), 3)
        show(cols[i % 4], im, p.name[:18])

def acquisition():
    st.dataframe(pd.DataFrame([{"File": name, "Width": img.shape[1], "Height": img.shape[0],
                                "Channels": img.shape[2], "Type": str(img.dtype)}]), hide_index=True)
    c = st.columns(3)
    show(c[0], img, "RGB"); show(c[1], gray(img), "Grayscale")
    show(c[2], cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0], "HSV hue channel")

def enhance():
    op = st.selectbox("Operation", ["CLAHE", "Histogram equalisation", "Gamma correction"])
    p = st.slider("Strength (CLAHE clip or gamma)", 0.2, 5.0, 2.0, 0.1)
    g = gray(img)
    out_fn = {"CLAHE": lambda: cv2.createCLAHE(p, (8, 8)).apply(g),
              "Histogram equalisation": lambda: cv2.equalizeHist(g),
              "Gamma correction": lambda: (255 * (g / 255.0) ** (1 / p)).astype(np.uint8)}[op]
    result(op, g, out_fn)
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.5))
    for a, d, t in zip(ax, (g, out_fn()), ("Input", op)):
        a.hist(d.ravel(), bins=256, range=(0, 256), color="#14532d"); a.set_title(t)
    st.pyplot(fig); plt.close(fig)

def sharpen():
    amt = st.slider("Amount", 0.1, 3.0, 1.0, 0.1)
    op = st.selectbox("Method", ["Unsharp mask", "Laplacian"])
    def fn():
        if op == "Unsharp mask":
            return cv2.addWeighted(img, 1 + amt, cv2.GaussianBlur(img, (0, 0), 3), -amt, 0)
        lap = cv2.Laplacian(img, cv2.CV_32F)
        return np.clip(img - amt * lap, 0, 255).astype(np.uint8)
    result(op, img, fn)

def filtering():
    op = st.selectbox("Filter", ["Gaussian", "Median", "Mean", "Bilateral", "Non-local means"])
    k = st.slider("Kernel size", 3, 15, 5, 2)
    result(op, img, {"Gaussian": lambda: cv2.GaussianBlur(img, (k, k), 0),
                     "Median": lambda: cv2.medianBlur(img, k),
                     "Mean": lambda: cv2.blur(img, (k, k)),
                     "Bilateral": lambda: cv2.bilateralFilter(img, k, 75, 75),
                     "Non-local means": lambda: cv2.fastNlMeansDenoisingColored(img, None, k, k, 7, 21)}[op])

def frequency():
    g = gray(img)
    kind = st.radio("Filter", ["Low-pass", "High-pass"], horizontal=True)
    r = st.slider("Cut-off radius", 5, 200, 40)
    F = np.fft.fftshift(np.fft.fft2(g))
    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
    H = np.exp(-((yy - g.shape[0] // 2) ** 2 + (xx - g.shape[1] // 2) ** 2) / (2 * r ** 2))
    if kind == "High-pass": H = 1 - H
    spec = cv2.normalize(np.log1p(np.abs(F)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    show(st, spec, "FFT magnitude spectrum")
    result(f"Gaussian {kind}", g, lambda: np.clip(np.abs(np.fft.ifft2(np.fft.ifftshift(F * H))), 0, 255).astype(np.uint8))

def compression():
    g = gray(img)
    op = st.radio("Method", ["JPEG", "Haar wavelet"], horizontal=True)
    if op == "JPEG":
        q = st.slider("Quality", 5, 100, 60)
        buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])[1]
        st.metric("Compression ratio", f"{g.size / len(buf):.1f} : 1")
        result("JPEG", g, lambda: cv2.imdecode(buf, 0))
    else:
        keep = st.slider("Coefficients kept (%)", 1, 100, 10)
        def fn():
            arr, sl = pywt.coeffs_to_array(pywt.wavedec2(g.astype(float), "haar", level=3))
            arr[np.abs(arr) < np.percentile(np.abs(arr), 100 - keep)] = 0
            rec = pywt.waverec2(pywt.array_to_coeffs(arr, sl, output_format="wavedec2"), "haar")
            return np.clip(rec[:g.shape[0], :g.shape[1]], 0, 255).astype(np.uint8)
        result("Wavelet", g, fn)

def segmentation():
    g = gray(img)
    op = st.selectbox("Method", ["Otsu", "Adaptive", "K-means colour", "Region growing (flood fill)"])
    k = st.slider("K (K-means) or tolerance (region growing)", 2, 30, 4)
    def kmeans():
        _, lab, c = cv2.kmeans(img.reshape(-1, 3).astype(np.float32), k, None,
                               (cv2.TERM_CRITERIA_MAX_ITER, 10, 1), 3, cv2.KMEANS_PP_CENTERS)
        return c[lab.ravel()].astype(np.uint8).reshape(img.shape)
    def flood():
        mask = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
        cv2.floodFill(g.copy(), mask, (g.shape[1] // 2, g.shape[0] // 2), 255, k, k)
        return mask[1:-1, 1:-1] * 255
    result(op, img, {"Otsu": lambda: cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
                     "Adaptive": lambda: cv2.adaptiveThreshold(g, 255, 1, 0, 31, 5),
                     "K-means colour": kmeans, "Region growing (flood fill)": flood}[op])

def edges():
    g = gray(img)
    op = st.selectbox("Detector", ["Canny", "Sobel", "Laplacian"])
    lo, hi = st.slider("Canny thresholds", 0, 300, (80, 180))
    result(op, g, {"Canny": lambda: cv2.Canny(g, lo, hi),
                   "Sobel": lambda: cv2.convertScaleAbs(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))),
                   "Laplacian": lambda: cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_32F))}[op])

def morphology():
    left, right = st.columns([1, 2])
    with left:
        op = st.selectbox("Operation", ["Opening", "Closing", "Erosion", "Dilation"])
        shape = st.selectbox("Structuring element", ["Rectangle", "Ellipse", "Cross"])
        k = st.slider("Kernel size", 3, 21, 5, 2)
        it = st.slider("Iterations", 1, 10, 1)
        domain = st.radio("Domain", ["Binary (Otsu mask)", "Grayscale"])
        g = gray(img)
        src = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] if domain.startswith("Binary") else g
        se = cv2.getStructuringElement({"Rectangle": 0, "Cross": 1, "Ellipse": 2}[shape], (k, k))
        code = {"Erosion": cv2.MORPH_ERODE, "Dilation": cv2.MORPH_DILATE, "Opening": cv2.MORPH_OPEN, "Closing": cv2.MORPH_CLOSE}[op]
        fn = lambda: cv2.morphologyEx(src, code, se, iterations=it)
        if domain.startswith("Binary"):
            st.metric("White area", f"{100 * np.mean(fn() > 0):.2f}%")
    with right:
        result(op, src, fn)

def extraction():
    g = gray(img)
    mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, default=None)
    row = {}
    if cnt is not None:
        area, per = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
        x, y, w, h = cv2.boundingRect(cnt)
        row.update({"Area": area, "Perimeter": per, "Aspect ratio": w / h, "Circularity": 4 * np.pi * area / (per ** 2 + 1e-9)})
    glcm = graycomatrix(g, [1], [0, np.pi / 2], symmetric=True, normed=True)
    for p in ["contrast", "homogeneity", "energy", "correlation"]:
        row[f"GLCM {p}"] = float(graycoprops(glcm, p).mean())
    for i, ch in enumerate("BGR"):
        row[f"Mean {ch}"], row[f"Std {ch}"] = float(img[:, :, i].mean()), float(img[:, :, i].std())
    df = pd.DataFrame(row.items(), columns=["Feature", "Value"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download features CSV", df.to_csv(index=False), "features.csv")

def detection():
    method = st.selectbox("Detector", list(DETECTORS), index=1)
    try:
        t = time.perf_counter(); boxes = DETECTORS[method](img); ms = (time.perf_counter() - t) * 1000
    except Exception as e:
        return st.error(f"{method} could not run ({e}). Choose the Haar cascade, or check your internet connection.")
    out = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (46, 184, 255), 3)
    a, b = st.columns(2); a.metric("Faces detected", len(boxes)); b.metric("Time", f"{ms:.0f} ms")
    show(st, out, method)
    st.download_button("Download annotated PNG", png(out), "faces.png", "image/png")

def classifier():
    st.write("Trains face vs non-face classifiers on HOG and LBP features, then tests on unseen val images.")
    k = st.slider("Features selected", 50, 1000, 400, 50)
    if not files("train") or not files("val"):
        return st.info("This page needs sample_data. Run make_sample.py first.")
    if st.button("Train and test", type="primary"):
        Xtr, ytr = crops("train"); Xte, yte = crops("val")
        rows = []
        for n, clf in {"KNN (baseline)": KNeighborsClassifier(), "SVM": SVC(),
                       "Random forest": RandomForestClassifier(random_state=42)}.items():
            m = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), clf).fit(Xtr, ytr)
            t = time.perf_counter(); p = m.predict(Xte); ms = (time.perf_counter() - t) * 1000
            rows.append({"Model": n, "Accuracy": accuracy_score(yte, p), "Precision": precision_score(yte, p),
                         "Recall": recall_score(yte, p), "F1": f1_score(yte, p), "Test time (ms)": ms,
                         "Confusion [[TN,FP],[FN,TP]]": str(confusion_matrix(yte, p).tolist())})
        ss.ml = pd.DataFrame(rows)
    if "ml" in ss: st.dataframe(ss.ml, hide_index=True, width="stretch")

def evaluation():
    st.write("Compares both detectors with the ground-truth boxes (a match needs IoU of 0.5 or more).")
    fs = files("val")
    if fs and st.button("Run on unseen images", type="primary"):
        rows = []
        for n, det in DETECTORS.items():
            tp = fp = fn = 0; t = time.perf_counter()
            try:
                for p in fs:
                    im = read(p); gt = truth(p, im.shape)
                    for b in det(im):
                        best = max(gt, key=lambda g: iou(g, b), default=None)
                        if best and iou(best, b) >= 0.5: tp += 1; gt.remove(best)
                        else: fp += 1
                    fn += len(gt)
            except Exception as e:
                st.error(f"{n} could not run: {e}"); continue
            pr, rc = tp / (tp + fp or 1), tp / (tp + fn or 1)
            rows.append({"Detector": n, "TP": tp, "FP": fp, "FN": fn, "Precision": pr, "Recall": rc,
                         "F1": 2 * pr * rc / (pr + rc or 1), "ms per image": (time.perf_counter() - t) * 1000 / len(fs)})
        ss.det = pd.DataFrame(rows)
    if not fs: st.info("Run make_sample.py to add labelled test images.")
    if "det" in ss: st.dataframe(ss.det, hide_index=True, width="stretch")
    st.subheader("Logged image quality results")
    st.dataframe(pd.DataFrame(ss.log), hide_index=True, width="stretch")

def reports():
    tables = {"Image quality log": pd.DataFrame(ss.log), "Detector comparison": ss.get("det"), "Classifier comparison": ss.get("ml")}
    text = "AI-Based Intelligent Image Processing and Analysis System\n\n"
    for title, df in tables.items():
        text += f"{title}\n{df.to_string(index=False) if df is not None and len(df) else 'Not run yet'}\n\n"
    text += "Limitations: Haar misses tilted or side faces; small sample of the dataset; small or blurred faces are hard.\n"
    st.code(text, language=None)
    st.download_button("Download report", text, "report.txt")

def pipeline(im):
    """Run every processing step on one image; return stage images and measurements."""
    g = gray(im)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    sharp = cv2.addWeighted(clahe, 2.0, cv2.GaussianBlur(clahe, (0, 0), 3), -1.0, 0)
    smooth = cv2.medianBlur(clahe, 5)
    F = np.fft.fftshift(np.fft.fft2(g))
    spec = cv2.normalize(np.log1p(np.abs(F)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    jpg = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
    otsu = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    edge = cv2.Canny(smooth, 80, 180)
    morph = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    try:
        boxes, used = yunet(im), "YuNet"
    except Exception:
        boxes, used = haar(im), "Haar"
    faces = im.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(faces, (x, y), (x + w, y + h), (46, 184, 255), 3)
    glcm = graycomatrix(g, [1], [0, np.pi / 2], symmetric=True, normed=True)
    cnts = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    big = max(cnts, key=cv2.contourArea, default=None)
    row = {"Faces": len(boxes), "Detector": used,
           "Shape area": 0.0 if big is None else cv2.contourArea(big),
           "Shape perimeter": 0.0 if big is None else cv2.arcLength(big, True),
           **{f"Texture {p}": float(graycoprops(glcm, p).mean()) for p in ("contrast", "homogeneity", "energy")},
           **{f"Mean {c}": float(im[:, :, i].mean()) for i, c in enumerate("BGR")},
           "JPEG compression ratio": g.size / len(jpg),
           **quality(g, cv2.imdecode(jpg, 0))}
    stages = {"grayscale": g, "enhanced": clahe, "sharpened": sharp, "filtered": smooth, "fft": spec,
              "segmented": otsu, "edges": edge, "morphology": morph, "faces": faces}
    return stages, row

def batch():
    split = st.radio("Split", ["train", "val"], horizontal=True)
    fs = files(split)
    if not fs:
        return st.info("No images in this split. Upload them in Dataset Explorer.")
    key = (split, tuple((p.name, p.stat().st_mtime) for p in fs))
    if ss.get("batch_key") != key or "batch" not in ss:
        rows, buf, bar = [], io.BytesIO(), st.progress(0.0)
        with zipfile.ZipFile(buf, "w") as z:
            for i, p in enumerate(fs):
                t = time.perf_counter()
                stages, row = pipeline(read(p))
                rows.append({"File": p.name, **row, "Time (ms)": (time.perf_counter() - t) * 1000})
                for n, im in stages.items():
                    z.writestr(f"{p.stem}/{n}.jpg", cv2.imencode(".jpg", im)[1].tobytes())
                bar.progress((i + 1) / len(fs))
            z.writestr("results.csv", pd.DataFrame(rows).to_csv(index=False))
        ss.batch = (split, pd.DataFrame(rows), buf.getvalue())
        ss.batch_key = key
        bar.empty()
    if "batch" in ss and ss.batch[0] == split:
        df = ss.batch[1]
        a, b, c = st.columns(3)
        a.metric("Images processed", len(df))
        b.metric("Faces detected", int(df["Faces"].sum()))
        c.metric("Average time", f"{df['Time (ms)'].mean():.0f} ms")
        st.dataframe(df, hide_index=True)
        d, e = st.columns(2)
        d.download_button("Download results CSV", df.to_csv(index=False), "results.csv")
        e.download_button("Download all processed images", ss.batch[2], "processed.zip", "application/zip")
    pick_name = st.selectbox("View every step for one image", [p.name for p in fs])
    stages, _ = pipeline(read(DATA / "images" / split / pick_name))
    cols = st.columns(3)
    for i, (n, im) in enumerate(stages.items()):
        show(cols[i % 3], im, n)

# ---------- navigation and active image ----------
def page(fn, title): return st.Page(fn, title=title, url_path=fn.__name__)
nav = st.navigation({
    "Library": [page(overview, "Overview"), page(explorer, "Dataset Explorer"), page(acquisition, "Image Acquisition")],
    "Improve": [page(enhance, "Enhancement & Histograms"), page(sharpen, "Image Sharpening"), page(filtering, "Spatial Filtering")],
    "Frequencies": [page(frequency, "Frequency Analysis"), page(compression, "Compression & Wavelets")],
    "Shapes": [page(segmentation, "Segmentation"), page(edges, "Edge Detection"), page(morphology, "Morphology")],
    "Face Detection": [page(detection, "Face Detection")],
    "Batch": [page(batch, "Process Whole Dataset")],
}, position="top")

with st.sidebar:
    up = st.file_uploader("Upload image", ["jpg", "jpeg", "png"])
    names = {p.name: p for p in files("val")}
    pick = st.selectbox("Or use a dataset image", list(names)) if names and not up else None
    name = up.name if up else pick
    if ss.get("name") != name:
        ss.name = name; ss.pop("current", None)
    if st.button("Reset pipeline"): ss.pop("current", None)
    st.caption("Developed by Udhayan")

st.title(nav.title)
if up: original = read(up.getvalue())
elif pick: original = read(names[pick])
elif nav.title in ("Machine Learning", "Evaluation History", "Reports & Exports", "Dataset Explorer", "Process Whole Dataset"): original = None
else:
    st.info("Upload an image in the sidebar to begin."); st.stop()
img = ss.get("current", original)
nav.run()
