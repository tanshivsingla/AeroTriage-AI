import io
from datetime import datetime, timezone

import streamlit as st
import torch
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageOps
from torchvision.ops import nms
from ultralytics import YOLO

MAX_MB = 50
FLOOR = 0.01  # detect everything once, then filter with the slider
# Keys match the model's class names: (severity, weight, colour, action)
TRIAGE = {
    "Rupture": ("Critical", 60, "#D62828", "Hold aircraft. Structural engineer to assess against the repair manual before flight."),
    "Fastener Damage": ("Critical", 45, "#E85D04", "Inspect this and neighbouring fasteners. Check maintenance manual limits before release."),
    "Dent": ("Moderate", 20, "#B58900", "Measure depth and width, then compare with the repair manual's allowable limits."),
}
UNKNOWN = ("Review", 20, "#555555", "Inspector to classify.")

st.set_page_config(page_title="AeroTriage AI", page_icon="✈️", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


@st.cache_data(show_spinner="Scanning photo...", max_entries=5)
def detect(data, deep):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((2560, 2560))  # keeps memory low on free hosting
    W, H = img.size
    views = [(0, 0, W, H)]
    if deep and max(W, H) > 800:  # overlapping tiles help find small defects
        tw, th = int(W * 0.6), int(H * 0.6)
        views += [(x, y, x + tw, y + th) for x in (0, W - tw) for y in (0, H - th)]
    model = load_model()
    boxes, scores, classes = [], [], []
    for x0, y0, x1, y1 in views:
        r = model.predict(img.crop((x0, y0, x1, y1)), conf=FLOOR, verbose=False)[0]
        for b in r.boxes:
            a, c, d, e = b.xyxy[0].tolist()
            boxes.append([a + x0, c + y0, d + x0, e + y0])
            scores.append(float(b.conf[0]))
            classes.append(int(b.cls[0]))
    found = []
    if boxes:
        t, s, c = torch.tensor(boxes), torch.tensor(scores), torch.tensor(classes)
        keep = nms(t + c[:, None] * 10000, s, 0.5)  # remove duplicates, per class
        for i in keep.tolist():
            x0, y0, x1, y1 = boxes[i]
            col = "left" if (x0 + x1) / 2 < W / 3 else "right" if (x0 + x1) / 2 > 2 * W / 3 else "centre"
            row = "upper" if (y0 + y1) / 2 < H / 3 else "lower" if (y0 + y1) / 2 > 2 * H / 3 else "middle"
            found.append({
                "label": model.names[classes[i]], "conf": scores[i], "box": boxes[i],
                "where": f"{row} {col}", "area": 100 * (x1 - x0) * (y1 - y0) / (W * H),
            })
    return img, found


def annotate(img, defects):
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w = max(3, max(out.size) // 300)
    for n, d in enumerate(defects, 1):
        colour = TRIAGE.get(d["label"], UNKNOWN)[2]
        x, y = d["box"][:2]
        draw.rectangle(d["box"], outline=colour, width=w)
        draw.text((x + w, y + w), f"#{n}", fill="white", stroke_fill=colour,
                  stroke_width=w, font_size=w * 7)
    return out


def crop(img, box):
    x0, y0, x1, y1 = box
    pad = max(x1 - x0, y1 - y0) * 0.35
    return img.crop((int(max(0, x0 - pad)), int(max(0, y0 - pad)),
                     int(min(img.width, x1 + pad)), int(min(img.height, y1 + pad))))


def assess(defects, weak):
    """Priority score 0-100 (a sorting aid, not an airworthiness measure) and verdict."""
    score = 0
    if defects:
        points = sorted((TRIAGE.get(d["label"], UNKNOWN)[1] * (0.5 + d["conf"] / 2) for d in defects), reverse=True)
        score = min(100, round(points[0] + 0.25 * sum(points[1:])))
    levels = {TRIAGE.get(d["label"], UNKNOWN)[0] for d in defects}
    if "Critical" in levels:
        return score, "HOLD - immediate inspector review"
    if defects:
        return score, "SCHEDULE - inspection required"
    if weak:
        return score, "VERIFY - weak signals need a manual check"
    return score, "NO DETECTION - routine visual check still required"


def make_pdf(zone, img, defects, weak, conf, score, verdict):
    pdf = FPDF()
    pdf.add_page()

    def line(text, size=10, style="", gap=5.5):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, gap, text, new_x="LMARGIN", new_y="NEXT")

    line("AeroTriage AI - Inspection Report", 17, "B", 9)
    line(f"Zone: {zone}    Date: {datetime.now(timezone.utc):%d %b %Y %H:%M} UTC")
    line(f"Verdict: {verdict}", 12, "B", 7)
    line(f"Priority score: {score}/100    Findings: {len(defects)}    Threshold: {conf:.0%}    Weaker signals: {len(weak)}")
    pdf.ln(3)
    pic = annotate(img, defects)
    scale = min(190 / pic.width, 120 / pic.height)
    pdf.image(pic, w=pic.width * scale, h=pic.height * scale)
    pdf.ln(4)
    for n, d in enumerate(defects, 1):
        level, _, _, action = TRIAGE.get(d["label"], UNKNOWN)
        if pdf.get_y() > 235:
            pdf.add_page()
        top = pdf.get_y()
        c = crop(img, d["box"])
        s = min(40 / c.width, 30 / c.height)
        pdf.image(c, x=10, y=top, w=c.width * s, h=c.height * s)
        pdf.set_left_margin(55)
        pdf.set_xy(55, top)
        line(f"#{n} {d['label']} - {level}", 11, "B")
        line(f"Confidence {d['conf']:.0%}. Location in photo: {d['where']}. Covers {d['area']:.1f}% of the image.")
        line(f"Action: {action}")
        pdf.set_left_margin(10)
        pdf.set_xy(10, max(pdf.get_y(), top + 32))
    if weak:
        line("Below threshold - verify by eye", 11, "B")
        for d in weak[:8]:
            line(f"- {d['label']}, {d['conf']:.0%}, {d['where']} of photo")
    pdf.ln(4)
    line("Limits: AI screening aid from a single photo. It can miss damage and raise false alarms. "
         "It does not replace certified inspection or approved maintenance data.", 9, "I", 5)
    pdf.ln(6)
    line("Inspector name / licence: ______________________    Signature: ______________")
    return bytes(pdf.output())


st.title("✈️ AeroTriage AI")
st.write("Photograph the damage, get a ranked triage and a sign-off ready PDF report.")
zone = st.sidebar.selectbox("Aircraft zone", ["Nose Cone", "Left Wing", "Right Wing", "Fuselage", "Engine Cowling"])
conf = st.sidebar.slider("Confidence threshold", 0.01, 1.00, 0.25, 0.01,
                         help="Lower shows more possible defects and more false alarms.")
deep = st.sidebar.toggle("Deep scan", value=True, help="Also scans zoomed sections. Slower.")

file = st.file_uploader(f"Aircraft photo (JPG or PNG, up to {MAX_MB} MB)", type=["jpg", "jpeg", "png"])
if file is None:
    st.stop()
if file.size > MAX_MB * 1024 * 1024:
    st.error(f"This photo is over {MAX_MB} MB. Upload a smaller copy.")
    st.stop()
try:
    img, found = detect(file.getvalue(), deep)
except Exception as e:
    st.error(f"Could not analyse this photo: {e}")
    st.stop()

found.sort(key=lambda d: (-TRIAGE.get(d["label"], UNKNOWN)[1], -d["conf"]))
defects = [d for d in found if d["conf"] >= conf]
weak = sorted((d for d in found if d["conf"] < conf), key=lambda d: -d["conf"])
score, verdict = assess(defects, weak)

show = st.error if verdict.startswith("HOLD") else st.warning if not verdict.startswith("NO ") else st.info
show(f"**{zone}: {verdict}**")
a, b, c = st.columns(3)
a.metric("Priority score", f"{score}/100")
b.metric("Findings", len(defects))
c.metric("Weaker signals hidden", len(weak))
left, right = st.columns(2)
left.image(img, caption="Original", width="stretch")
right.image(annotate(img, defects), caption="Findings", width="stretch")

for n, d in enumerate(defects, 1):
    level, _, _, action = TRIAGE.get(d["label"], UNKNOWN)
    with st.container(border=True):
        x, y = st.columns([1, 4])
        x.image(crop(img, d["box"]), width="stretch")
        y.markdown(f"**#{n} {d['label']}: {level}**  \nConfidence {d['conf']:.0%}, {d['where']} of photo, "
                   f"{d['area']:.1f}% of image  \n{action}")
if weak:
    with st.expander("Weaker signals to verify by eye"):
        for d in weak[:8]:
            st.write(f"{d['label']}: {d['conf']:.0%}, {d['where']} of photo")

st.download_button("📄 Download PDF report", make_pdf(zone, img, defects, weak, conf, score, verdict),
                   file_name=f"AeroTriage_{zone.replace(' ', '_')}.pdf", mime="application/pdf")
   
   
       
  
