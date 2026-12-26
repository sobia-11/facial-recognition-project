import json
import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from time import perf_counter
import av
import cv2
import torch
from fastapi import FastAPI, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np
from .model import ROOT, DEFAULT, load_model, embed, match, unit, read_gallery

STORE = ROOT / "gallery/gallery.json"
LEGACY = STORE.with_name("gallery_embeddings.json")
lock = RLock()
threshold_field = Form(DEFAULT, ge=-1, le=1)
skip_field = Form(3, ge=2, le=4)


@asynccontextmanager
async def lifespan(app):
    app.state.error = None
    try:
        cv2.setNumThreads(min(3, os.cpu_count() or 1))
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        app.state.model = load_model()
        app.state.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        app.state.eye_detectors = [
            cv2.CascadeClassifier(cv2.data.haarcascades + filename)
            for filename in ("haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml")
        ]
        if app.state.detector.empty() or any(d.empty() for d in app.state.eye_detectors):
            raise ValueError("Detector unavailable")
        app.state.gallery = read_gallery(STORE) if STORE.exists() else {}
        if os.getenv("USE_LFW_GALLERY") == "1":
            app.state.gallery = read_gallery(LEGACY)
    except Exception as exc:
        logging.exception("Startup failed")
        app.state.error = "Check model, config, detector or gallery. " + str(exc)
    yield


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def local_only(request, call_next):
    is_home = request.method == "GET" and request.url.path == "/" and request.headers.get("sec-fetch-mode") == "navigate"
    if request.headers.get("sec-fetch-site") == "cross-site" and not is_home:
        return JSONResponse({"detail": "Cross-site request blocked"}, 403)
    if getattr(app.state, "error", None) and request.url.path not in ("/", "/health") and not request.url.path.startswith("/static/"):
        return JSONResponse({"detail": app.state.error}, 503)
    return await call_next(request)


@app.get("/health")
def health():
    return dict(ok=not app.state.error, error=app.state.error, threshold=DEFAULT,
                detector_version="haar-eyes-v3", enrolled=len(getattr(app.state, "gallery", {})),
                legacy=os.getenv("USE_LFW_GALLERY") == "1")


def image_file(file):
    try:
        with Image.open(file.file) as im:
            if im.width * im.height > 20000000 or im.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError()
            return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "Choose a valid JPG, PNG or WebP up to 20 MP.")


def eye_pair(region):
    """Look for two plausible eye locations in the upper part of a Haar hit."""
    upper = cv2.resize(region, (120, 120))[:75]
    points = []
    for detector in app.state.eye_detectors:
        with lock:
            hits = detector.detectMultiScale(upper, 1.08, 3, minSize=(15, 15), maxSize=(50, 50))
        for x, y, w, h in hits:
            cx, cy = x + w/2, y + h/2
            if 14 <= cx <= 106 and 22 <= cy <= 65:
                points.append((cx, cy))
        for lx, ly in points:
            for rx, ry in points:
                if lx < 56 and rx > 64 and 28 <= rx-lx <= 74 and abs(ly-ry) <= 17:
                    return True
    return False


def scan(gray, angle, original_size):
    # Padding gives the cascade some context near the picture edges.
    view = gray.rotate(angle, expand=True, fillcolor=128, resample=Image.Resampling.BILINEAR)
    border = 45
    pixels = np.pad(np.asarray(view), border, mode="edge")
    with lock:
        boxes = app.state.detector.detectMultiScale(pixels, 1.075, 4, minSize=(32, 32))
    width, height = original_size
    scale = width / gray.width
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    found = []
    for x, y, w, h in boxes:
        if not eye_pair(pixels[y:y+h, x:x+w]):
            continue
        # Undo rotation and resizing so the browser uses original coordinates.
        dx = x + w/2 - border - view.width/2
        dy = y + h/2 - border - view.height/2
        cx = width/2 + (c*dx - s*dy)*scale
        cy = height/2 + (s*dx + c*dy)*scale
        x1, x2 = max(0, round(cx-w*scale/2)), min(width, round(cx+w*scale/2))
        y1, y2 = max(0, round(cy-h*scale/2)), min(height, round(cy+h*scale/2))
        if x2-x1 >= .7*w*scale and y2-y1 >= .7*h*scale:
            found.append(([x1, y1, x2-x1, y2-y1], angle))
    return found


ANGLES = (0, 90, -90, 30, -30, 45, -45, 15, -15, 105, 75, -105, -75, 180)


def detect(im, retry=True, preferred=0):
    # Still images can afford a wider search. In a video, reuse the last good angle.
    gray = im.convert("L")
    gray.thumbnail((540, 540))
    angles = ANGLES if retry else (preferred, 0, 20, -20)
    for angle in dict.fromkeys(angles):
        hits = scan(gray, angle, im.size)
        if hits:
            return hits
    if retry:
        # Second pass for smaller faces or low contrast.
        # A second resolution can recover faces missed near the edge.
        if max(im.size) > 540:
            reduced = im.convert("L")
            reduced.thumbnail((480, 480))
            for angle in (0, 90, -90, 45, -45):
                hits = scan(reduced, angle, im.size)
                if hits:
                    return hits
        gray = ImageOps.autocontrast(im.convert("L"), cutoff=1)
        gray.thumbnail((800, 800))
        for angle in (0, 90, -90, 35, -35, 45, -45):
            hits = scan(gray, angle, im.size)
            if hits:
                return hits
    return []


def crop(im, detection):
    (x, y, w, h), angle = detection
    m = round(w * 0.32)
    if angle == 0:
        return im.crop((max(0, x-m), max(0, y-m), min(im.width, x+w+m), min(im.height, y+h+m)))
    # Rotate just the local patch, keeping the original face centred.
    patch = im.crop((x-m, y-m, x+w+m, y+h+m))
    return patch.rotate(angle, resample=Image.Resampling.BILINEAR)


def recognize(im, threshold, gallery, retry=True, preferred=0):
    boxes = detect(im, retry, preferred)
    if not boxes:
        return []
    vectors = embed(app.state.model, [crop(im, b) for b in boxes])
    return [dict(box=b[0], angle=b[1], **match(v, gallery, threshold)) for b, v in zip(boxes, vectors)]


@app.post("/image")
def image(file: UploadFile, threshold: float = threshold_field):
    return process_photo(file, threshold, True)


def process_photo(file, threshold, retry):
    start = perf_counter()
    im = image_file(file)
    faces = recognize(im, threshold, app.state.gallery, retry)
    ms = (perf_counter() - start) * 1000
    return dict(width=im.width, height=im.height, faces=faces, latency_ms=round(ms, 2),
                fps=round(1000 / max(ms, .001), 2))


@app.post("/webcam")
def webcam(file: UploadFile, threshold: float = threshold_field, frame_skip: int = skip_field,
           frame_index: int = Form(0, ge=0)):
    if frame_index % frame_skip:
        return {"reuse": True}
    return dict(reuse=False, **process_photo(file, threshold, False))


def save(data):
    if os.getenv("USE_LFW_GALLERY") == "1":
        raise HTTPException(409, "Kaggle gallery is read-only.")
    STORE.parent.mkdir(parents=True, exist_ok=True)
    temp = STORE.with_suffix(".tmp")
    temp.write_text(json.dumps(data), encoding="utf8")
    temp.replace(STORE)
    app.state.gallery = data


@app.get("/gallery")
def gallery():
    return [dict(name=n, photos=v["photos"]) for n, v in app.state.gallery.items()]


@app.post("/enrol")
def enrol(files: list[UploadFile], name: str = Form(...)):
    name = name.strip()
    if not 1 <= len(name) <= 40 or name.casefold() == "unknown" or not all(c.isalnum() or c in " -_." for c in name) or not any(c.isalnum() for c in name):
        raise HTTPException(400, "Enter a valid name, up to 40 characters.")
    if not 2 <= len(files) <= 10:
        raise HTTPException(400, "Choose 2–10 different photos.")
    crops = []
    for i, file in enumerate(files, 1):
        im = image_file(file)
        boxes = detect(im)
        if len(boxes) != 1:
            raise HTTPException(400, f"Photo {i}: found {len(boxes)} faces. Choose one clear, upright portrait.")
        crops.append(crop(im, boxes[0]))
    vectors = embed(app.state.model, crops)
    if len(np.unique(vectors, axis=0)) < 2:
        raise HTTPException(400, "Use different photos.")
    centroid = unit(vectors.mean(axis=0))
    with lock:
        if name.casefold() in {n.casefold() for n in app.state.gallery}:
            raise HTTPException(409, "Name already enrolled.")
        save({**app.state.gallery, name: dict(embedding=centroid.tolist(), photos=len(files))})
    return dict(name=name, photos=len(files))


@app.delete("/gallery/{name}")
def remove(name: str):
    with lock:
        data = app.state.gallery.copy()
        if data.pop(name, None) is None:
            raise HTTPException(404, "Name not found.")
        save(data)
    return {"removed": name}


def annotate(im, faces):
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(14, im.width // 46))
    for face in faces:
        x, y, w, h = face["box"]
        color = "#B85C38" if face["name"] == "Unknown" else "#1F4E3D"
        label = face["name"]
        if face["similarity"] is not None:
            label += f" {face['similarity']:.4f}"
        draw.rectangle((x, y, x+w, y+h), outline=color, width=3)
        draw.text((x+2, y+2), label, fill="white", font=font, stroke_width=3, stroke_fill=color)


@app.post("/video")
def video(file: UploadFile, threshold: float = threshold_field, frame_skip: int = skip_field):
    if file.size and file.size > 200_000_000:
        raise HTTPException(413, "Video exceeds 200 MB.")
    folder = Path(tempfile.mkdtemp())
    output = folder / "annotated.mp4"
    delivered = False
    try:
        start = perf_counter()
        count = runs = hits = 0
        elapsed = 0
        preferred = 0
        people = app.state.gallery
        with av.open(file.file, "r") as source, av.open(str(output), "w") as target:
            stream = source.streams.video[0]
            rate = stream.average_rate or 25
            if not 1 <= float(rate) <= 120 or stream.width * stream.height > 4096*2160:
                raise ValueError()
            out = target.add_stream("libx264", rate=rate)
            out.width = stream.width // 2 * 2
            out.height = stream.height // 2 * 2
            out.pix_fmt = "yuv420p"
            out.options = {"preset": "veryfast", "crf": "21"}
            for frame in source.decode(stream):
                if count >= 18000:
                    raise HTTPException(413, "Use a shorter clip.")
                im = frame.to_image()
                if count % frame_skip == 0:
                    tick = perf_counter()
                    faces = recognize(im, threshold, people, retry=(runs == 0), preferred=preferred)
                    if faces:
                        preferred = faces[0]["angle"]
                    else:
                        preferred = ANGLES[(runs + 1) % len(ANGLES)]
                    elapsed += perf_counter() - tick
                    runs += 1
                    hits += bool(faces)
                annotate(im, faces)
                for packet in out.encode(av.VideoFrame.from_image(im)):
                    target.mux(packet)
                count += 1
            if not count:
                raise ValueError()
            for packet in out.encode():
                target.mux(packet)
        seconds = perf_counter() - start
        headers = {"X-FPS": f"{count/seconds:.2f}", "X-Latency-Ms": f"{elapsed*1000/runs:.2f}",
                   "X-Hits": str(hits), "X-Runs": str(runs), "Cache-Control": "no-store"}
        response = FileResponse(output, media_type="video/mp4", headers=headers,
                                background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True))
        delivered = True
        return response
    except (av.error.FFmpegError, IndexError, ValueError, EOFError):
        raise HTTPException(400, "Invalid video. Try a short MP4.")
    finally:
        if not delivered:
            shutil.rmtree(folder, ignore_errors=True)


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "frontend/index.html")
