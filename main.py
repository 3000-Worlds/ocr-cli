#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import easyocr
import numpy as np


@dataclass
class OCRBox:
    text: str
    conf: float
    x: float
    y: float
    w: float
    h: float


def load_image(path: Path, rotate: float | None) -> np.ndarray:
    """Load an image and rotate clockwise by an arbitrary angle in degrees."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    if rotate is None or abs(rotate) < 1e-3:
        rotated = img
    else:
        (h, w) = img.shape[:2]
        center = (w / 2.0, h / 2.0)
        # Positive angle in OpenCV is CCW, so negate for clockwise
        M = cv2.getRotationMatrix2D(center, -rotate, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        # Recenter the rotation to fit the whole image (avoid clipping)
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        rotated = cv2.warpAffine(
            img,
            M,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # Slight zoom-out to preserve margins after rotation
    zoom = 0.95
    if zoom != 1.0:
        rotated = cv2.resize(
            rotated,
            None,
            fx=zoom,
            fy=zoom,
            interpolation=cv2.INTER_LINEAR,
        )

    # Trim whitespace: remove 1/5 from top and 2/5 from bottom
    h = rotated.shape[0]
    top_cut = int(h * 0.2)
    bottom_cut = int(h * 0.4)
    if top_cut + bottom_cut < h:
        rotated = rotated[top_cut : h - bottom_cut, :]

    return rotated


def preprocess(img: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Grayscale, upscale, light denoise, then local contrast (CLAHE)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    scale = max(scale, 1.0)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Mild unsharp mask to crisp up character edges.
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    return gray


def run_easyocr(img: np.ndarray, langs: List[str], gpu: bool):
    print("Using EasyOCR langs:", langs, "gpu:", gpu)
    reader = easyocr.Reader(langs, gpu=gpu)  # e.g., ['ja','en']
    results = reader.readtext(img, detail=1, paragraph=False)
    print("Detected boxes:", len(results))
    for bbox, text, conf in results[:20]:
        print(f"{conf:0.2f}  {text}")
    return results


def to_boxes(results: List[Tuple], min_conf: float) -> List[OCRBox]:
    boxes: List[OCRBox] = []
    for bbox, text, conf in results:  # (bbox, text, conf)
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        h = y2 - y1
        if conf is None:
            conf = 0.0
        if conf >= min_conf and text.strip():
            boxes.append(
                OCRBox(
                    text=text.strip(),
                    conf=float(conf),
                    x=float(x1),
                    y=float((y1 + y2) / 2.0),
                    w=float(x2 - x1),
                    h=float(h),
                )
            )
    boxes.sort(key=lambda b: (b.y, b.x))  # top→bottom, then left→right
    return boxes


def group_rows(boxes: List[OCRBox], row_thresh: float) -> List[List[OCRBox]]:
    """Cluster by vertical proximity to form rows, then sort within each row by x."""
    rows: List[List[OCRBox]] = []
    for b in boxes:
        placed = False
        for row in rows:
            y_med = float(np.median([r.y for r in row]))
            if abs(b.y - y_med) <= row_thresh:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    rows.sort(key=lambda r: float(np.median([b.y for b in r])))
    for r in rows:
        r.sort(key=lambda b: b.x)
    return rows


def crop_table_region(img: np.ndarray) -> np.ndarray:
    """Roughly crop the main table area using threshold + largest contour."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    pad = int(0.02 * max(w, h))
    x = max(0, x - pad)
    y = max(0, y - pad)
    x2 = min(img.shape[1], x + w + pad)
    y2 = min(img.shape[0], y + h + pad)
    return img[y:y2, x:x2]


def build_grid(rows: List[List[OCRBox]], col_thresh: float, max_cols: int = 0) -> List[List[str]]:
    """
    Given row-clustered OCRBoxes, cluster their x-positions into columns and
    return a 2D grid of strings (rows × columns).
    """
    col_centers: List[float] = []
    for row in rows:
        for b in row:
            placed = False
            for i, cx in enumerate(col_centers):
                if abs(b.x - cx) <= col_thresh:
                    col_centers[i] = (cx + b.x) / 2.0  # running average keeps center stable
                    placed = True
                    break
            if not placed:
                col_centers.append(b.x)

    col_centers.sort()  # left → right
    print("Detected columns before cap:", len(col_centers))

    # Optionally merge nearest columns until we hit a target count (e.g., 7).
    if max_cols > 0:
        while len(col_centers) > max_cols:
            gaps = [(col_centers[i + 1] - col_centers[i], i) for i in range(len(col_centers) - 1)]
            _, idx = min(gaps, key=lambda t: t[0])
            merged = (col_centers[idx] + col_centers[idx + 1]) / 2.0
            col_centers[idx : idx + 2] = [merged]

    print("Detected columns after cap:", len(col_centers))

    grid: List[List[str]] = []
    for row in rows:
        row_cells = [""] * len(col_centers)
        for b in row:
            j = min(range(len(col_centers)), key=lambda k: abs(col_centers[k] - b.x))
            if row_cells[j]:
                row_cells[j] += " " + b.text
            else:
                row_cells[j] = b.text
        grid.append(row_cells)

    return grid


def write_csv(grid: List[List[str]], out_path: Path):
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in grid:
            writer.writerow(row)


def main():
    ap = argparse.ArgumentParser(description="Image table → CSV via EasyOCR (ja/en)")
    ap.add_argument("image_path", type=Path)
    ap.add_argument("output_csv", type=Path)
    ap.add_argument("--langs", nargs="+", default=["ja", "en"])
    ap.add_argument("--gpu", action="store_true", help="Use GPU if available")
    ap.add_argument(
        "--rotate",
        type=float,
        default=0.0,
        help="Rotate image clockwise by N degrees (e.g. 90, 85).",
    )
    ap.add_argument("--min-conf", type=float, default=0.35)
    ap.add_argument(
        "--row-thresh",
        type=float,
        default=18.0,
        help="Vertical px tolerance for row clustering (<=0 to auto)",
    )
    ap.add_argument(
        "--col-thresh",
        type=float,
        default=70.0,
        help="Horizontal px tolerance for column clustering",
    )
    ap.add_argument(
        "--max-cols",
        type=int,
        default=7,
        help="Optional hard cap on number of columns (0 to disable)",
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Preprocess upscale factor (>=1.0)",
    )
    args = ap.parse_args()

    img = load_image(args.image_path, args.rotate)
    img = crop_table_region(img)
    proc = preprocess(img, scale=args.scale)
    cv2.imwrite("debug_preprocessed.png", proc)
    print("Saved debug_preprocessed.png with shape:", proc.shape)
    results = run_easyocr(proc, args.langs, gpu=args.gpu)
    boxes = to_boxes(results, args.min_conf)

    if args.row_thresh <= 0:
        heights = [b.h for b in boxes]
        median_h = float(np.median(heights)) if heights else 0.0
        args.row_thresh = median_h * 0.9

    rows = group_rows(boxes, args.row_thresh)
    grid = build_grid(rows, col_thresh=args.col_thresh, max_cols=args.max_cols)
    write_csv(grid, args.output_csv)
    print(f"✅ Wrote {len(rows)} rows → {args.output_csv}")


if __name__ == "__main__":
    main()
