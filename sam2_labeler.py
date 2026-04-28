#!/usr/bin/env python3
"""
SAM2 Auto-Labeler — Local Web Application
==========================================
Run:  python sam2_labeler.py
Open: http://localhost:5000

Features:
  - Upload images from your disk
  - Draw bounding boxes with the mouse directly on the image
  - SAM2 generates precise segmentation masks automatically
  - Assign class labels to each annotation
  - Export a complete YOLOv8 dataset (images + polygon labels + data.yaml)
"""

import os
import io
import json
import base64
import zipfile
import shutil
import tempfile
import threading
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from flask import Flask, jsonify, request, send_file, render_template_string
from ultralytics import SAM

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

HOST        = "127.0.0.1"
PORT        = 5000
DEFAULT_MODEL = "sam2_b.pt"      # Default model on startup
OUTPUT_DIR  = Path("yolo_dataset")
EXPORT_ZIP  = "yolo_dataset.zip"

# ─────────────────────────────────────────────────────────────────────────────
# Model Cache (allows switching between SAM2 and SAM3)
# ─────────────────────────────────────────────────────────────────────────────

_model_cache = {}

def get_model(model_name: str):
    if model_name not in _model_cache:
        print(f"Loading SAM model ({model_name})...")
        _model_cache[model_name] = SAM(model_name)
        print(f"✅ {model_name} ready\n")
    return _model_cache[model_name]

# Pre-load default model to save time on first run
get_model(DEFAULT_MODEL)

# ─────────────────────────────────────────────────────────────────────────────
# In-memory session state
# ─────────────────────────────────────────────────────────────────────────────

class AppState:
    """Holds the current image and last segmentation result in memory."""
    def __init__(self):
        self.current_image: np.ndarray | None = None   # RGB
        self.current_mask:  np.ndarray | None = None   # float H×W
        self.current_bbox:  list | None = None          # [x1,y1,x2,y2]

state = AppState()

# ─────────────────────────────────────────────────────────────────────────────
# YOLO Dataset Manager
# ─────────────────────────────────────────────────────────────────────────────

class YOLODataset:
    """
    Manages annotated images and exports them in YOLOv8 format.

    Output structure:
        yolo_dataset/
        ├── images/train/         ← source images (.jpg)
        ├── labels/train/         ← polygon labels  (.txt)
        ├── labels_bbox/train/    ← bbox labels      (.txt)  [detection format]
        └── data.yaml             ← YOLOv8 config
    """
    def __init__(self, root: Path = OUTPUT_DIR):
        self.root       = root
        self.labels: list[str]      = []   # ordered class names
        self.label2id: dict[str, int] = {}
        self.annotations: list[dict] = []
        self._makedirs()

    def _makedirs(self):
        for split in ("train", "val"):
            (self.root / "images"      / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels"      / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels_bbox" / split).mkdir(parents=True, exist_ok=True)

    def add_label(self, name: str) -> int:
        name = name.strip().lower()
        if name not in self.label2id:
            self.label2id[name] = len(self.labels)
            self.labels.append(name)
        return self.label2id[name]

    def add_annotation(self, image: np.ndarray, label: str,
                       bbox: list, mask: np.ndarray) -> dict:
        idx      = len(self.annotations)
        img_name = f"img_{idx:05d}.jpg"
        h, w     = image.shape[:2]
        class_id = self.add_label(label)

        # ── Save image ──────────────────────────────────────────────────────
        img_path = self.root / "images" / "train" / img_name
        Image.fromarray(image).save(img_path, quality=95)

        # ── Mask → contour → YOLO segmentation label ────────────────────────
        mask_u8  = (mask > 0.5).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        seg_path = self.root / "labels" / "train" / img_name.replace(".jpg", ".txt")
        if contours:
            contour = max(contours, key=cv2.contourArea)
            eps     = 0.003 * cv2.arcLength(contour, True)
            approx  = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
            pts     = [(float(p[0]) / w, float(p[1]) / h) for p in approx]
            poly    = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
            seg_path.write_text(f"{class_id} {poly}\n")

        # ── Bounding-box label (YOLO detection format) ───────────────────────
        x1, y1, x2, y2 = bbox
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = abs(x2 - x1) / w
        bh = abs(y2 - y1) / h
        bbox_path = (self.root / "labels_bbox" / "train"
                     / img_name.replace(".jpg", ".txt"))
        bbox_path.write_text(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        ann = dict(index=idx, image=img_name, label=label,
                   class_id=class_id, bbox=bbox)
        self.annotations.append(ann)
        return ann

    def export_zip(self) -> str:
        # Write data.yaml
        cfg = {
            "path":  str(self.root.absolute()),
            "train": "images/train",
            "val":   "images/val",
            "nc":    len(self.labels),
            "names": self.labels,
        }
        (self.root / "data.yaml").write_text(yaml.dump(cfg))

        # Zip everything
        with zipfile.ZipFile(EXPORT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in self.root.rglob("*"):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(self.root.parent))
        return EXPORT_ZIP

    def stats(self) -> dict:
        per: dict[str, int] = {}
        for a in self.annotations:
            per[a["label"]] = per.get(a["label"], 0) + 1
        return {
            "total":   len(self.annotations),
            "classes": len(self.labels),
            "labels":  self.labels,
            "per_class": per,
        }


dataset = YOLODataset()

# ─────────────────────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────────────────────

def numpy_to_b64(img: np.ndarray, quality: int = 88) -> str:
    """RGB numpy array → base64 JPEG string (for embedding in HTML/JSON)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def overlay_mask(image: np.ndarray, mask: np.ndarray,
                 bbox: list, label: str) -> np.ndarray:
    """Blend the SAM2 mask + bounding box + label onto the image."""
    vis       = image.copy()
    bool_mask = mask > 0.5

    # Green mask blend
    colored             = np.zeros_like(vis)
    colored[bool_mask]  = [0, 200, 100]
    vis = cv2.addWeighted(vis, 0.65, colored, 0.35, 0)

    # Contour outline
    contours, _ = cv2.findContours(bool_mask.astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 120), 2)

    # Bounding box
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 2)

    # Label badge
    font         = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _  = cv2.getTextSize(label, font, 0.7, 2)
    cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw + 6, y1), (255, 80, 0), -1)
    cv2.putText(vis, label, (x1 + 3, y1 - 4), font, 0.7, (255, 255, 255), 2)

    return vis


# ─────────────────────────────────────────────────────────────────────────────
# Flask application
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB max upload


# ── HTML template (embedded, no external files needed) ────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SAM2 Auto-Labeler</title>
<style>
  /* ── Reset & base ─────────────────────────────────────────────────────── */
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* ── Header ────────────────────────────────────────────────────────────── */
  header {
    background: #1e293b;
    border-bottom: 1px solid #334155;
    padding: 10px 20px;
    display: flex;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
  }
  header h1 { font-size: 1.1rem; font-weight: 600; }
  header span { color: #64748b; font-size: 0.85rem; }

  /* ── Main layout ───────────────────────────────────────────────────────── */
  .layout {
    display: flex;
    flex: 1;
    overflow: hidden;
    gap: 0;
  }

  /* ── Left sidebar ──────────────────────────────────────────────────────── */
  .sidebar {
    width: 280px;
    flex-shrink: 0;
    background: #1e293b;
    border-right: 1px solid #334155;
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    padding: 16px;
    gap: 16px;
  }

  .section-title {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b;
    margin-bottom: 8px;
  }

  /* Upload drop zone */
  .drop-zone {
    border: 2px dashed #334155;
    border-radius: 8px;
    padding: 20px 12px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
  }
  .drop-zone:hover, .drop-zone.over {
    border-color: #3b82f6;
    background: rgba(59,130,246,0.06);
  }
  .drop-zone input[type=file] {
    position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%;
  }
  .drop-zone .icon { font-size: 1.8rem; margin-bottom: 6px; }
  .drop-zone p { font-size: 0.82rem; color: #94a3b8; }
  .drop-zone .filename {
    margin-top: 8px; font-size: 0.78rem;
    color: #38bdf8; font-weight: 500; word-break: break-all;
  }

  /* Text input */
  label.field-label { font-size: 0.82rem; color: #94a3b8; display: block; margin-bottom: 5px; }
  input[type=text], select {
    width: 100%;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    color: #e2e8f0;
    padding: 8px 10px;
    font-size: 0.88rem;
    outline: none;
    transition: border-color 0.2s;
  }
  input[type=text]:focus, select:focus { border-color: #3b82f6; }
  select option { background: #1e293b; }

  /* Coord display */
  .coord-box {
    background: #0f172a;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
    padding: 8px 10px;
    font-family: monospace;
    font-size: 0.80rem;
    color: #38bdf8;
    min-height: 36px;
  }

  /* Buttons */
  .btn {
    width: 100%;
    padding: 9px 14px;
    border: none;
    border-radius: 6px;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s, transform 0.1s;
  }
  .btn:active { transform: scale(0.98); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-primary  { background: #3b82f6; color: #fff; }
  .btn-success  { background: #16a34a; color: #fff; }
  .btn-export   { background: #7c3aed; color: #fff; }
  .btn-clear    { background: #334155; color: #94a3b8; font-weight: 400; }

  /* Status area */
  .status {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 10px;
    font-size: 0.80rem;
    color: #94a3b8;
    line-height: 1.6;
    min-height: 70px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .status.ok  { color: #4ade80; border-color: #14532d; }
  .status.err { color: #f87171; border-color: #7f1d1d; }

  /* Stats badges */
  .stats-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.76rem;
    color: #94a3b8;
  }
  .badge b { color: #e2e8f0; }

  /* ── Canvas area ────────────────────────────────────────────────────────── */
  .canvas-area {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: #070d1a;
  }

  .canvas-toolbar {
    background: #1e293b;
    border-bottom: 1px solid #334155;
    padding: 8px 16px;
    font-size: 0.82rem;
    color: #94a3b8;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
  }
  .canvas-toolbar .tip { color: #e2e8f0; }

  .canvas-scroll {
    flex: 1;
    overflow: auto;
    display: flex;
    align-items: flex-start;
    justify-content: flex-start;
    padding: 16px;
  }

  #main-canvas {
    cursor: crosshair;
    border: 2px solid #334155;
    border-radius: 8px;
    display: block;
    /* Crisp pixels — no anti-aliasing on canvas element itself */
    image-rendering: pixelated;
  }
  #main-canvas.no-image {
    background: #1e293b;
    cursor: default;
  }

  .placeholder-msg {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #334155;
    font-size: 1rem;
    pointer-events: none;
  }

  /* ── Result panel ──────────────────────────────────────────────────────── */
  .result-panel {
    width: 300px;
    flex-shrink: 0;
    border-left: 1px solid #334155;
    background: #1e293b;
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    padding: 16px;
    gap: 14px;
  }
  .result-img {
    width: 100%;
    border-radius: 8px;
    border: 1px solid #334155;
    display: block;
    background: #0f172a;
  }
  .legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.78rem; }
  .legend-item { display: flex; align-items: center; gap: 5px; }
  .legend-dot { width: 10px; height: 10px; border-radius: 2px; }

  /* ── Loading spinner ────────────────────────────────────────────────────── */
  .spinner-overlay {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.55);
    z-index: 999;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 14px;
    font-size: 0.95rem;
    color: #e2e8f0;
  }
  .spinner-overlay.active { display: flex; }
  .spinner {
    width: 42px; height: 42px;
    border: 4px solid #334155;
    border-top-color: #3b82f6;
    border-radius: 50%;
    animation: spin 0.75s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Divider */
  .divider { border: none; border-top: 1px solid #334155; }
</style>
</head>
<body>

<!-- Loading overlay -->
<div class="spinner-overlay" id="spinner">
  <div class="spinner"></div>
  <span id="spinner-msg">Running SAM2…</span>
</div>

<!-- Header -->
<header>
  <span>🏷️</span>
  <h1>SAM2 Auto-Labeler</h1>
  <span>Draw a box → SAM2 segments → Export to YOLOv8</span>
</header>

<div class="layout">

  <!-- ── Sidebar ──────────────────────────────────────────────────────────── -->
  <aside class="sidebar">

    <!-- Image upload -->
    <div>
      <div class="section-title">Image</div>
      <div class="drop-zone" id="drop-zone">
        <input type="file" id="file-input" accept="image/*">
        <div class="icon">📂</div>
        <p>Click or drop an image here</p>
        <div class="filename" id="filename-display"></div>
      </div>
    </div>

    <!-- Model -->
    <div>
      <div class="section-title">Model</div>
      <label class="field-label" for="model-select">Choose SAM Model</label>
      <select id="model-select">
        <option value="sam2_b.pt" selected>SAM2 (sam2_b.pt)</option>
        <option value="sam3_b.pt">SAM3 (sam3_b.pt)</option>
      </select>
    </div>

    <!-- Label -->
    <div>
      <div class="section-title">Label</div>
      <label class="field-label" for="label-input">Class name</label>
      <input type="text" id="label-input" placeholder="e.g. cat, car, helmet…">
      <div style="height:8px;"></div>
      <label class="field-label" for="label-select">Or pick existing</label>
      <select id="label-select">
        <option value="">— existing labels —</option>
      </select>
    </div>

    <!-- Bounding box display -->
    <div>
      <div class="section-title">Drawn Box</div>
      <div class="coord-box" id="coord-display">No box drawn yet</div>
    </div>

    <!-- Actions -->
    <div style="display:flex; flex-direction:column; gap:8px;">
      <button class="btn btn-primary" id="btn-segment" disabled>
        🔍 Segment with SAM2
      </button>
      <button class="btn btn-success" id="btn-add" disabled>
        ➕ Add to Dataset
      </button>
      <button class="btn btn-clear" id="btn-clear">
        ✕ Clear Box
      </button>
    </div>

    <hr class="divider">

    <!-- Stats -->
    <div>
      <div class="section-title">Dataset Stats</div>
      <div class="stats-row" id="stats-row">
        <div class="badge"><b>0</b> annotations</div>
        <div class="badge"><b>0</b> classes</div>
      </div>
    </div>

    <!-- Status -->
    <div>
      <div class="section-title">Status</div>
      <div class="status" id="status-box">Ready — upload an image to start.</div>
    </div>

    <hr class="divider">

    <!-- Export -->
    <div>
      <div class="section-title">Export</div>
      <button class="btn btn-export" id="btn-export">
        📦 Export YOLOv8 Dataset (.zip)
      </button>
    </div>

  </aside>

  <!-- ── Canvas area ─────────────────────────────────────────────────────── -->
  <div class="canvas-area">
    <div class="canvas-toolbar">
      <span>🖱️</span>
      <span class="tip">Click and drag</span>
      <span>on the image to draw a bounding box · Release to confirm</span>
    </div>
    <div class="canvas-scroll" id="canvas-scroll">
      <div style="position:relative;">
        <canvas id="main-canvas" width="640" height="480" class="no-image"></canvas>
        <div class="placeholder-msg" id="placeholder-msg">
          📷 Upload an image to start labeling
        </div>
      </div>
    </div>
  </div>

  <!-- ── Result panel ────────────────────────────────────────────────────── -->
  <div class="result-panel">
    <div class="section-title">Segmentation Result</div>
    <img class="result-img" id="result-img" src="" alt=""
         style="display:none;">
    <div id="result-placeholder"
         style="color:#334155; font-size:0.85rem; text-align:center; padding:30px 0;">
      Result will appear here after segmentation
    </div>
    <div class="legend" id="legend" style="display:none;">
      <div class="legend-item">
        <div class="legend-dot" style="background:rgba(0,200,100,0.7);
             border:1px solid #00ff78;"></div>
        <span style="color:#94a3b8;">SAM2 mask</span>
      </div>
      <div class="legend-item">
        <div class="legend-dot" style="background:#ff5000;"></div>
        <span style="color:#94a3b8;">Bounding box</span>
      </div>
    </div>
    <div id="result-meta" style="display:none;">
      <div class="section-title" style="margin-bottom:6px;">Details</div>
      <div id="result-details"
           style="font-size:0.80rem; color:#94a3b8; line-height:1.8;"></div>
    </div>
  </div>

</div>

<script>
/* ═══════════════════════════════════════════════════════════════════════════
   APP STATE
═══════════════════════════════════════════════════════════════════════════ */
const app = {
  imageLoaded:  false,
  bgImg:        null,       // Image object drawn on canvas
  imgW:         0,          // original image pixel width
  imgH:         0,          // original image pixel height

  drawing:      false,
  startX: 0, startY: 0,    // mousedown pixel (image space)
  box: null,                // {x1,y1,x2,y2} confirmed box, or null

  lastSegResult: null,      // base64 overlay from last /segment call
};

/* ═══════════════════════════════════════════════════════════════════════════
   DOM REFS
═══════════════════════════════════════════════════════════════════════════ */
const canvas       = document.getElementById('main-canvas');
const ctx          = canvas.getContext('2d');
const fileInput    = document.getElementById('file-input');
const dropZone     = document.getElementById('drop-zone');
const filenameDisp = document.getElementById('filename-display');
const labelInput   = document.getElementById('label-input');
const labelSelect  = document.getElementById('label-select');
const modelSelect  = document.getElementById('model-select');
const coordDisplay = document.getElementById('coord-display');
const btnSegment   = document.getElementById('btn-segment');
const btnAdd       = document.getElementById('btn-add');
const btnClear     = document.getElementById('btn-clear');
const btnExport    = document.getElementById('btn-export');
const statusBox    = document.getElementById('status-box');
const statsRow     = document.getElementById('stats-row');
const resultImg    = document.getElementById('result-img');
const resultPh     = document.getElementById('result-placeholder');
const resultMeta   = document.getElementById('result-meta');
const resultDetail = document.getElementById('result-details');
const legend       = document.getElementById('legend');
const spinner      = document.getElementById('spinner');
const spinnerMsg   = document.getElementById('spinner-msg');
const placeholder  = document.getElementById('placeholder-msg');

/* ═══════════════════════════════════════════════════════════════════════════
   UTILITIES
═══════════════════════════════════════════════════════════════════════════ */
function setStatus(msg, type = '') {
  statusBox.textContent = msg;
  statusBox.className   = 'status ' + type;
}

function showSpinner(msg = 'Processing…') {
  spinnerMsg.textContent = msg;
  spinner.classList.add('active');
}
function hideSpinner() { spinner.classList.remove('active'); }

function updateStats(stats) {
  const { total, classes, per_class } = stats;
  let html = `<div class="badge"><b>${total}</b> annotations</div>
              <div class="badge"><b>${classes}</b> classes</div>`;
  for (const [k, v] of Object.entries(per_class || {}))
    html += `<div class="badge">${k}: <b>${v}</b></div>`;
  statsRow.innerHTML = html;
}

function refreshLabelDropdown(labels) {
  const cur = labelSelect.value;
  labelSelect.innerHTML = '<option value="">— existing labels —</option>';
  labels.forEach(l => {
    const o = document.createElement('option');
    o.value = l; o.textContent = l;
    if (l === cur) o.selected = true;
    labelSelect.appendChild(o);
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   CANVAS HELPERS
═══════════════════════════════════════════════════════════════════════════ */

/** Convert a mouse/touch event to image pixel coordinates (corrects CSS scale) */
function getPos(e) {
  const rect   = canvas.getBoundingClientRect();
  const scaleX = app.imgW / rect.width;
  const scaleY = app.imgH / rect.height;
  const cx     = e.touches ? e.touches[0].clientX : e.clientX;
  const cy     = e.touches ? e.touches[0].clientY : e.clientY;
  return {
    x: Math.max(0, Math.min(app.imgW, Math.round((cx - rect.left) * scaleX))),
    y: Math.max(0, Math.min(app.imgH, Math.round((cy - rect.top)  * scaleY))),
  };
}

function redrawBase() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (app.bgImg) ctx.drawImage(app.bgImg, 0, 0, app.imgW, app.imgH);
}

function drawLiveBox(x1, y1, x2, y2) {
  ctx.save();
  ctx.strokeStyle = 'rgba(250,204,21,0.9)';
  ctx.lineWidth   = 1.5;
  ctx.setLineDash([7, 4]);
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.restore();
}

function drawConfirmedBox(x1, y1, x2, y2) {
  ctx.save();
  ctx.fillStyle   = 'rgba(255,80,0,0.10)';
  ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
  ctx.strokeStyle = '#ff5000';
  ctx.lineWidth   = 2;
  ctx.setLineDash([]);
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  [[x1,y1],[x2,y1],[x1,y2],[x2,y2]].forEach(([px,py]) => {
    ctx.fillStyle = '#ff5000';
    ctx.fillRect(px - 4, py - 4, 8, 8);
  });
  ctx.restore();
}

function repaintCanvas() {
  redrawBase();
  if (app.box) drawConfirmedBox(app.box.x1, app.box.y1, app.box.x2, app.box.y2);
}

/* ═══════════════════════════════════════════════════════════════════════════
   IMAGE UPLOAD
═══════════════════════════════════════════════════════════════════════════ */

async function loadImageFile(file) {
  if (!file || !file.type.startsWith('image/')) return;

  filenameDisp.textContent = file.name;
  showSpinner('Uploading image…');
  setStatus('Uploading…');

  // Read file as base64 locally for canvas display (no CSP issues on localhost)
  const reader = new FileReader();
  reader.onload = async (e) => {
    const b64 = e.target.result;   // data:image/xxx;base64,...

    // Load into Image object to get dimensions
    const img = new Image();
    img.onload = async () => {
      app.bgImg   = img;
      app.imgW    = img.naturalWidth;
      app.imgH    = img.naturalHeight;

      // Resize canvas to match image
      canvas.width  = app.imgW;
      canvas.height = app.imgH;
      canvas.classList.remove('no-image');
      placeholder.style.display = 'none';

      // Draw image
      ctx.drawImage(img, 0, 0);
      app.imageLoaded = true;
      app.box         = null;
      app.lastSegResult = null;
      coordDisplay.textContent = 'No box drawn yet';
      btnSegment.disabled = true;
      btnAdd.disabled     = true;

      // Upload raw file to server so Python can run SAM2 on it
      const formData = new FormData();
      formData.append('image', file);

      try {
        const resp = await fetch('/upload', { method: 'POST', body: formData });
        const data = await resp.json();
        if (data.ok) {
          setStatus(`✅ Loaded: ${file.name}\n${app.imgW}×${app.imgH} px`, 'ok');
        } else {
          setStatus('❌ Upload failed: ' + data.error, 'err');
        }
      } catch (err) {
        setStatus('❌ Upload error: ' + err.message, 'err');
      }
      hideSpinner();
    };
    img.src = b64;
  };
  reader.readAsDataURL(file);
}

// File input change
fileInput.addEventListener('change', e => loadImageFile(e.target.files[0]));

// Drag-and-drop on drop zone
dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('over');
  loadImageFile(e.dataTransfer.files[0]);
});

// Also allow dropping directly onto the canvas
canvas.addEventListener('dragover',  e => e.preventDefault());
canvas.addEventListener('drop', e => {
  e.preventDefault();
  loadImageFile(e.dataTransfer.files[0]);
});

/* ═══════════════════════════════════════════════════════════════════════════
   MOUSE DRAWING — BOUNDING BOX
═══════════════════════════════════════════════════════════════════════════ */

canvas.addEventListener('mousedown', e => {
  if (!app.imageLoaded) return;
  e.preventDefault();
  const p    = getPos(e);
  app.startX = p.x;
  app.startY = p.y;
  app.drawing = true;
});

canvas.addEventListener('mousemove', e => {
  if (!app.drawing) return;
  e.preventDefault();
  const p = getPos(e);
  repaintCanvas();
  drawLiveBox(
    Math.min(app.startX, p.x), Math.min(app.startY, p.y),
    Math.max(app.startX, p.x), Math.max(app.startY, p.y),
  );
});

canvas.addEventListener('mouseup', e => {
  if (!app.drawing) return;
  e.preventDefault();
  app.drawing = false;
  const p = getPos(e);

  const x1 = Math.min(app.startX, p.x);
  const y1 = Math.min(app.startY, p.y);
  const x2 = Math.max(app.startX, p.x);
  const y2 = Math.max(app.startY, p.y);

  if (x2 - x1 < 5 || y2 - y1 < 5) return;   // ignore tiny clicks

  app.box = { x1, y1, x2, y2 };
  repaintCanvas();
  coordDisplay.textContent =
    `X1=${x1}  Y1=${y1}  X2=${x2}  Y2=${y2}\n${x2-x1} × ${y2-y1} px`;
  btnSegment.disabled = false;
});

canvas.addEventListener('mouseleave', e => {
  if (app.drawing) canvas.dispatchEvent(
    new MouseEvent('mouseup', { bubbles: true, clientX: e.clientX, clientY: e.clientY })
  );
});

// Touch support
function touch2mouse(type, t) {
  canvas.dispatchEvent(new MouseEvent(type, { bubbles: true,
    clientX: t.clientX, clientY: t.clientY }));
}
canvas.addEventListener('touchstart', e => { e.preventDefault(); touch2mouse('mousedown', e.touches[0]); }, { passive: false });
canvas.addEventListener('touchmove',  e => { e.preventDefault(); touch2mouse('mousemove',  e.touches[0]); }, { passive: false });
canvas.addEventListener('touchend',   e => { e.preventDefault(); touch2mouse('mouseup',    e.changedTouches[0]); }, { passive: false });

/* ═══════════════════════════════════════════════════════════════════════════
   CLEAR BOX
═══════════════════════════════════════════════════════════════════════════ */
btnClear.addEventListener('click', () => {
  app.box = null;
  repaintCanvas();
  coordDisplay.textContent = 'No box drawn yet';
  btnSegment.disabled = true;
  btnAdd.disabled     = true;
});

/* ═══════════════════════════════════════════════════════════════════════════
   SEGMENT
═══════════════════════════════════════════════════════════════════════════ */
btnSegment.addEventListener('click', async () => {
  if (!app.box) { setStatus('⚠️ Draw a box first.', 'err'); return; }
  const label = labelInput.value.trim() || labelSelect.value;
  if (!label) { setStatus('⚠️ Enter a label name.', 'err'); return; }

  showSpinner('Running SAM…');
  setStatus('Running SAM segmentation…');

  try {
    const resp = await fetch('/segment', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        bbox:  [app.box.x1, app.box.y1, app.box.x2, app.box.y2],
        label: label,
        model: modelSelect.value
      }),
    });
    const data = await resp.json();

    if (data.ok) {
      app.lastSegResult = data.overlay_b64;

      // Show overlay image in result panel
      resultImg.src              = 'data:image/jpeg;base64,' + data.overlay_b64;
      resultImg.style.display    = 'block';
      resultPh.style.display     = 'none';
      legend.style.display       = 'flex';
      resultMeta.style.display   = 'block';
      resultDetail.innerHTML =
        `Label: <b style="color:#e2e8f0">${label}</b><br>` +
        `Box: ${app.box.x1},${app.box.y1} → ${app.box.x2},${app.box.y2}<br>` +
        `Mask area: <b style="color:#4ade80">${data.mask_pct}%</b>`;

      btnAdd.disabled = false;
      setStatus(`✅ SAM done — mask area: ${data.mask_pct}%\nClick "Add to Dataset" to save.`, 'ok');
    } else {
      setStatus('❌ Segmentation failed:\n' + data.error, 'err');
    }
  } catch (err) {
    setStatus('❌ Request error:\n' + err.message, 'err');
  }
  hideSpinner();
});

/* ═══════════════════════════════════════════════════════════════════════════
   ADD TO DATASET
═══════════════════════════════════════════════════════════════════════════ */
btnAdd.addEventListener('click', async () => {
  const label = labelInput.value.trim() || labelSelect.value;
  if (!label) { setStatus('⚠️ Enter a label name.', 'err'); return; }

  showSpinner('Saving annotation…');
  try {
    const resp = await fetch('/save', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label }),
    });
    const data = await resp.json();

    if (data.ok) {
      updateStats(data.stats);
      refreshLabelDropdown(data.stats.labels);
      setStatus(
        `✅ Saved annotation #${data.index + 1}\n` +
        `Total: ${data.stats.total} annotations, ${data.stats.classes} classes`,
        'ok'
      );
      // Reset for next annotation
      app.box = null;
      repaintCanvas();
      coordDisplay.textContent = 'No box drawn yet';
      btnSegment.disabled = true;
      btnAdd.disabled     = true;
    } else {
      setStatus('❌ Save failed:\n' + data.error, 'err');
    }
  } catch (err) {
    setStatus('❌ Request error:\n' + err.message, 'err');
  }
  hideSpinner();
});

/* ═══════════════════════════════════════════════════════════════════════════
   EXPORT DATASET
═══════════════════════════════════════════════════════════════════════════ */
btnExport.addEventListener('click', async () => {
  showSpinner('Creating zip…');
  try {
    const resp = await fetch('/export');
    if (resp.ok) {
      const blob = await resp.blob();
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement('a');
      a.href     = url;
      a.download = 'yolo_dataset.zip';
      a.click();
      URL.revokeObjectURL(url);
      setStatus('✅ Dataset exported and download started!', 'ok');
    } else {
      const data = await resp.json();
      setStatus('❌ Export failed:\n' + data.error, 'err');
    }
  } catch (err) {
    setStatus('❌ Export error:\n' + err.message, 'err');
  }
  hideSpinner();
});

/* ═══════════════════════════════════════════════════════════════════════════
   LABEL SYNC (dropdown → textbox)
═══════════════════════════════════════════════════════════════════════════ */
labelSelect.addEventListener('change', () => {
  if (labelSelect.value) labelInput.value = labelSelect.value;
});
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/upload", methods=["POST"])
def upload():
    """
    Receive an uploaded image file.
    Converts to RGB numpy array and stores in session state.
    Returns image dimensions so the frontend can display stats.
    """
    if "image" not in request.files:
        return jsonify(ok=False, error="No file received"), 400

    file    = request.files["image"]
    raw     = file.read()
    np_arr  = np.frombuffer(raw, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify(ok=False, error="Could not decode image"), 400

    # Store as RGB
    state.current_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    state.current_mask  = None
    state.current_bbox  = None

    h, w = state.current_image.shape[:2]
    return jsonify(ok=True, width=w, height=h)


@app.route("/segment", methods=["POST"])
def segment():
    """
    Run SAM2 on the currently loaded image using the provided bounding box.

    Request JSON:
      { "bbox": [x1, y1, x2, y2], "label": "class_name" }

    Response JSON:
      { "ok": true, "overlay_b64": "...", "mask_pct": 12.3 }
    """
    if state.current_image is None:
        return jsonify(ok=False, error="No image loaded — upload one first"), 400

    data  = request.get_json()
    bbox  = data.get("bbox")
    label = (data.get("label") or "").strip()
    model_name = data.get("model", "sam2_b.pt")

    if not bbox or len(bbox) != 4:
        return jsonify(ok=False, error="bbox must be [x1,y1,x2,y2]"), 400
    if not label:
        return jsonify(ok=False, error="label is required"), 400

    x1, y1, x2, y2 = map(float, bbox)
    if x2 <= x1 or y2 <= y1:
        return jsonify(ok=False, error="Invalid bbox: x2>x1 and y2>y1 required"), 400

    # Run SAM
    try:
        model = get_model(model_name)
        results = model(state.current_image, bboxes=[[x1, y1, x2, y2]],
                            verbose=False)
    except Exception as e:
        return jsonify(ok=False, error=f"SAM error: {e}"), 500

    if results[0].masks is None:
        return jsonify(ok=False, error="SAM returned no mask — try a tighter box"), 400

    mask = results[0].masks.data[0].cpu().numpy()
    h, w = state.current_image.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

    # Store result
    state.current_mask = mask
    state.current_bbox = [x1, y1, x2, y2]

    # Build overlay
    vis     = overlay_mask(state.current_image, mask, [x1, y1, x2, y2], label)
    b64     = numpy_to_b64(vis, quality=85)
    pct     = round(float((mask > 0.5).sum()) / mask.size * 100, 1)

    return jsonify(ok=True, overlay_b64=b64, mask_pct=pct)


@app.route("/save", methods=["POST"])
def save():
    """
    Save the current segmentation result (image + mask + bbox) to the dataset.

    Request JSON:
      { "label": "class_name" }

    Response JSON:
      { "ok": true, "index": 3, "stats": {...} }
    """
    if state.current_image is None:
        return jsonify(ok=False, error="No image loaded"), 400
    if state.current_mask is None:
        return jsonify(ok=False, error="Run segmentation first"), 400

    data  = request.get_json()
    label = (data.get("label") or "").strip()
    if not label:
        return jsonify(ok=False, error="label is required"), 400

    ann = dataset.add_annotation(
        state.current_image, label,
        state.current_bbox, state.current_mask,
    )
    return jsonify(ok=True, index=ann["index"], stats=dataset.stats())


@app.route("/export")
def export():
    """
    Export the full dataset as a zip file and send it as a download.
    """
    if not dataset.annotations:
        return jsonify(ok=False, error="No annotations to export"), 400

    zip_path = dataset.export_zip()
    return send_file(
        zip_path,
        as_attachment=True,
        download_name="yolo_dataset.zip",
        mimetype="application/zip",
    )


@app.route("/stats")
def stats():
    return jsonify(dataset.stats())


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def open_browser():
    """Open the browser automatically after a short delay."""
    import time
    time.sleep(1.2)
    webbrowser.open(f"http://{HOST}:{PORT}")


if __name__ == "__main__":
    print("=" * 55)
    print("  SAM Auto-Labeler — Local Web App")
    print("=" * 55)
    print(f"  URL  : http://{HOST}:{PORT}")
    print(f"  Default Model: {DEFAULT_MODEL}")
    print(f"  Output: {OUTPUT_DIR.absolute()}")
    print("=" * 55)
    print("  Press Ctrl+C to stop\n")

    # Open browser in background thread
    t = threading.Thread(target=open_browser, daemon=True)
    t.start()

    app.run(host=HOST, port=PORT, debug=False)