"""
thermal/inference/video_processor.py
Robust video/segmentation helper for the thermal+fuzzy integration pipeline.

Provides:
 - YOLO alias passthrough (YOLO imported from ultralytics)
 - get_segmentation_mask(results, frame_shape)
 - create_segmentation_overlay(frame, results, show_boxes=False)
 - RoadROIMonitor: zone geometry, sampling, coverage calculation, safety decision
 - draw helper functions
"""

# thermal/inference/video_processor.py

import os
import math
import json
import cv2
import numpy as np
import time
from typing import Tuple, Dict, Any, List
import argparse
import torch
import sys
import os
from collections import deque

# Import YOLO if available. Runner will import and use YOLO directly.
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None  # runner must handle availability

# Fix import path for utils
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_path = os.path.join(current_dir, 'utils')
sys.path.append(utils_path)

# === Thermal aggregation & mask helpers ===
THERMAL_AGG_FRAMES = 5
_thermal_queue = deque(maxlen=THERMAL_AGG_FRAMES)

try:
    from visualization import create_segmentation_overlay
except ImportError:
    print("Warning: Could not import visualization utils, using fallback")
    # Fallback function if import fails
    def create_segmentation_overlay(frame: np.ndarray, result_obj: Any, alpha: float=0.45, show_boxes: bool=False) -> np.ndarray:
        """
        Overlay segmentation mask onto frame. If available, also show conf + box.
        result_obj is single element from model(...) results.
        """
        overlay = frame.copy()
        H, W = frame.shape[0], frame.shape[1]

        masks = getattr(result_obj, "masks", None)
        if masks is not None:
            try:
                # get combined mask
                combined = get_segmentation_mask([result_obj], frame.shape)
                # color the mask (use hardcoded teal-ish color)
                color = np.array([0, 180, 200], dtype=np.uint8)
                mask_idx = combined > 0
                overlay[mask_idx] = (overlay[mask_idx] * (1 - alpha) + color * alpha).astype(np.uint8)

            except Exception:
                pass

        if show_boxes:
            boxes = getattr(result_obj, "boxes", None)
            if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                try:
                    xy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
                    conf = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                    cls = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
                    for i, b in enumerate(xy):
                        x1,y1,x2,y2 = [int(v) for v in b]
                        c = int(cls[i]) if cls is not None else 0
                        cv2.rectangle(overlay, (x1,y1),(x2,y2),(0,255,0),2)
                        text = f"{c}:{conf[i]:.2f}"
                        cv2.putText(overlay, text, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                except Exception:
                    pass
        return overlay

# === MASK POSTPROCESS HELPERS ===
def _ensure_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Return binary uint8 mask 0/255."""
    if mask is None:
        return None
    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8) * 255
    else:
        mask = (mask > 127).astype(np.uint8) * 255
    return mask

def _resize_mask_to(mask: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize mask to (H, W) using NEAREST to avoid interpolation zeros."""
    H, W = target_shape
    if mask.shape[:2] == (H, W):
        return mask
    # Use INTER_NEAREST to preserve binary regions
    return cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

def _morphological_clean(mask: np.ndarray,
                         closing_ksize: int = 5,
                         min_component_area: int = 30) -> np.ndarray:
    """
    - Closing to fill small holes (closing = dilation then erosion)
    - Remove tiny connected components (noise)
    """
    if mask is None:
        return None
    b = _ensure_binary_mask(mask)
    if b is None:
        return None
    # structuring element (odd size)
    k = max(1, int(closing_ksize))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(b, cv2.MORPH_CLOSE, kernel, iterations=1)

    # remove small connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    for lab in range(1, num_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= min_component_area:
            cleaned[labels == lab] = 255
    return cleaned


class RoadROIMonitor:
    def __init__(self):
        # Nama class untuk objek (kalau mau dipakai di deteksi objek)
        self.class_names = ['road']

        # Warna kalau zona TERDETEKSI jalan (per sisi) - BGR
        self.zone_colors_detected = {
            'left':   (255,   0,   0),  # biru
            'center': (  0, 255,   0),  # hijau
            'right':  (  0,   0, 255),  # merah
        }

        # Warna kalau zona TIDAK TERDETEKSI jalan (no-road) -> ABU-ABU
        self.zone_color_missing = (120, 120, 120)  # gray

        # Definisi polygon zona (koordinat dari kamu)
        self.zones = {
            '0m': {
                'center': [
                    (154, 378),
                    (320, 385),
                    (480, 376),
                    (581, 520),
                    (320, 520),
                    (50, 520)
                ],
                'left': [],
                'right': [],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            },
            '2m': {
                'center': [
                    (224, 283),
                    (319, 282),
                    (414, 281),
                    (480, 376),
                    (320, 385),
                    (154, 378)
                ],
                'left': [],
                'right': [],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            },
            '4m': {
                'center': [
                    (255, 244),
                    (320, 243),
                    (385, 242),
                    (414, 281),
                    (319, 282),
                    (224, 283)
                ],
                'left': [
                    (141, 247),
                    (254, 244),
                    (224, 283),
                    (74, 283)
                ],
                'right': [
                    (385, 242),
                    (504, 242),
                    (572, 275),
                    (414, 281)
                ],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            },
            '6m': {
                'center': [
                    (270, 224),
                    (320, 223),
                    (369, 222),
                    (385, 242),
                    (320, 243),
                    (255, 244)
                ],
                'left': [
                    (182, 226),
                    (270, 224),
                    (254, 244),
                    (141, 247)
                ],
                'right': [
                    (369, 222),
                    (460, 221),
                    (504, 242),
                    (385, 242)
                ],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            },
            '8m': {
                'center': [
                    (280, 212),
                    (320, 212),
                    (360, 212),
                    (369, 222),
                    (320, 223),
                    (270, 224)
                ],
                'left': [
                    (207, 215),
                    (280, 212),
                    (270, 224),
                    (182, 226)
                ],
                'right': [
                    (360, 212),
                    (435, 211),
                    (460, 221),
                    (369, 222)
                ],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            },
            '10m': {
                # Masih kosong; kalau mau dipakai, tambahkan polygon-nya
                'center': [],
                'left': [],
                'right': [],
                'detected': {'left': False, 'center': False, 'right': False},
                'warning_issued': False
            }
        }

        # Precompute polygon (buat akses cepat)
        self.zone_polygons = {}
        for dist, info in self.zones.items():
            for zone_name in ['left', 'center', 'right']:
                poly = info.get(zone_name, [])
                if poly and len(poly) >= 3:
                    self.zone_polygons[f"{dist}_{zone_name}"] = [
                        (int(x), int(y)) for (x, y) in poly
                    ]

        # Prioritas peringatan (dekat dulu)
        self.warning_priority = ['0m', '2m', '4m', '6m', '8m', '10m']

        # Tempat simpan coverage
        self.zone_coverage = {}

        # Mask terakhir (buat visualisasi titik, opsional)
        self._last_segmentation_mask = None

    def check_road_detection_in_zone(self,
                                     segmentation_mask,
                                     zone_name,
                                     distance,
                                     **kwargs):
        """
        DETEKSI SUPER KETAT (versi kamu):

        - Zona dianggap ADA JALAN hanya jika *semua* pixel di dalam polygon
          terdeteksi sebagai jalan (segmentation_mask > 0).
        - Kalau ada 1 pixel saja di dalam polygon yang bukan jalan (== 0),
          zona langsung dianggap TIDAK ADA JALAN.

        Return: (detected_bool, coverage_fraction)
        coverage_fraction tetap disimpan untuk analisis (road_area / zone_area).
        """

        import numpy as np
        import cv2

        zone_key = f"{distance}_{zone_name}"
        if zone_key not in self.zone_polygons:
            return False, 0.0

        polygon = self.zone_polygons[zone_key]

        # pastikan mask 2D
        seg = segmentation_mask
        if seg.ndim == 3:
            seg = cv2.cvtColor(seg, cv2.COLOR_BGR2GRAY)

        h, w = seg.shape[:2]

        # mask polygon zona: 1 di dalam, 0 di luar
        zone_mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(zone_mask, [pts], 1)

        zone_area = int(np.sum(zone_mask))
        if zone_area == 0:
            return False, 0.0

        # pixel jalan di dalam polygon: seg > 0 dan di dalam polygon
        road_pixels = np.logical_and(seg > 0, zone_mask > 0)
        road_area_in_zone = int(np.sum(road_pixels))

        # coverage buat info saja
        coverage = float(road_area_in_zone) / float(zone_area)

        # SUPER-KETAT: zona dianggap ada jalan hanya jika SELURUH pixel di polygon
        # terdeteksi sebagai jalan.
        detected = (road_area_in_zone == zone_area)

        return bool(detected), float(coverage)

    def update_detection_status(self, segmentation_mask, **kwargs):
        """
        Update status deteksi tiap zona.
        kwargs diterima biar kompatibel dengan caller yang kirim:
        pts_per_edge, interior_threshold, coverage_threshold, dll.
        """
        self._last_segmentation_mask = segmentation_mask

        for distance, zone_info in self.zones.items():
            for zone_name in ['left', 'center', 'right']:
                detected, coverage = self.check_road_detection_in_zone(
                    segmentation_mask, zone_name, distance, **kwargs
                )
                zone_info['detected'][zone_name] = detected
                self.zone_coverage[f"{distance}_{zone_name}"] = coverage

    def check_warnings(self, frame_count):
        """
        Peringatan kalau SATU BAND (misal 4m) sama sekali gak ada jalan
        di semua zona (left/center/right).
        """
        warnings = []
        for distance in self.warning_priority:
            zone_info = self.zones[distance]
            any_detected = any(zone_info['detected'].values())
            if not any_detected and not zone_info['warning_issued']:
                undetected = [z for z, d in zone_info['detected'].items() if not d]
                warnings.append(
                    f"PERINGATAN: Jalan tidak terdeteksi di {distance} zones: "
                    f"{', '.join(undetected)} (Frame {frame_count})"
                )
                zone_info['warning_issued'] = True
            elif any_detected and zone_info['warning_issued']:
                warnings.append(
                    f"PEMULIHAN: Jalan terdeteksi kembali di {distance} (Frame {frame_count})"
                )
                zone_info['warning_issued'] = False
        return warnings

    def draw_zones(self,
                   frame,
                   pts_per_edge=8,
                   radius=2,
                   interior_spacing=12,
                   viz_point_radius=2,
                   viz_interior_point_radius=1,
                   show_points=False):
        """
        Gambar polygon zona:
        - Kalau detected=True  -> warna per sisi (left/center/right).
        - Kalau detected=False -> warna merah (zona tidak ada jalan).
        - show_points=True kalau mau lihat titik sampling visual (opsional).
        """
        import numpy as np
        import cv2

        seg = self._last_segmentation_mask

        for zone_key, poly in self.zone_polygons.items():
            distance, zone_name = zone_key.split('_')
            detected = self.zones[distance]['detected'][zone_name]

            pts = np.array(poly, dtype=np.int32)
            overlay = frame.copy()

            if detected:
                fill_color = self.zone_colors_detected.get(zone_name, (0, 255, 0))
                border_col = fill_color
            else:
                fill_color = self.zone_color_missing
                border_col = self.zone_color_missing

            # translucent fill
            cv2.fillPoly(overlay, [pts], fill_color)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            # border
            border_thick = 2
            cv2.polylines(frame, [pts], True, border_col, border_thick)

            # label di centroid
            M = cv2.moments(pts)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                label = f"{distance}_{zone_name}"
                cv2.putText(frame, label, (cx - 30, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1)

            if not show_points:
                continue

            # ==== Bagian bawah ini hanya buat visualisasi titik (opsional) ====

            def _sample_points_along_polygon(polygon, pts_per_edge=6):
                pts_loc = np.array(polygon, dtype=np.float32)
                n = len(pts_loc)
                if n < 2:
                    return []
                samples = []
                for i in range(n):
                    p0 = pts_loc[i]
                    p1 = pts_loc[(i + 1) % n]
                    for k in range(pts_per_edge):
                        t = k / float(pts_per_edge)
                        x = p0[0] * (1.0 - t) + p1[0] * t
                        y = p0[1] * (1.0 - t) + p1[1] * t
                        samples.append((int(round(x)), int(round(y))))
                return samples

            def _sample_points_interior(polygon, spacing=10):
                pts_loc = np.array(polygon, dtype=np.int32)
                if pts_loc.shape[0] < 3:
                    return []
                x, y, w, h = cv2.boundingRect(pts_loc)
                samples = []
                for yy in range(y, y + h + 1, spacing):
                    for xx in range(x, x + w + 1, spacing):
                        inside = cv2.pointPolygonTest(
                            pts_loc, (float(xx), float(yy)), False
                        )
                        if inside >= 0:
                            samples.append((int(xx), int(yy)))
                return samples

            def _sample_point_is_road(seg_mask, x, y, radius=2):
                if seg_mask is None:
                    return False
                h_, w_ = seg_mask.shape[:2]
                x0 = max(0, int(x) - radius)
                x1 = min(w_ - 1, int(x) + radius)
                y0 = max(0, int(y) - radius)
                y1 = min(h_ - 1, int(y) + radius)
                patch = seg_mask[y0:y1 + 1, x0:x1 + 1]
                return np.any(patch > 0)

            # titik di edge
            edge_samples = _sample_points_along_polygon(poly, pts_per_edge=pts_per_edge)
            for (sx, sy) in edge_samples:
                fh, fw = frame.shape[:2]
                sx_c = max(0, min(int(sx), fw - 1))
                sy_c = max(0, min(int(sy), fh - 1))
                col = (150, 150, 150)
                if seg is not None:
                    is_road = _sample_point_is_road(seg, sx_c, sy_c, radius=radius)
                    col = (0, 220, 0) if is_road else (0, 0, 220)
                cv2.circle(frame, (sx_c, sy_c), viz_point_radius, col, -1)

            # titik interior
            interior_samples = _sample_points_interior(poly, spacing=interior_spacing)
            for (ix, iy) in interior_samples:
                fh, fw = frame.shape[:2]
                ix_c = max(0, min(int(ix), fw - 1))
                iy_c = max(0, min(int(iy), fh - 1))
                col = (120, 120, 120)
                if seg is not None:
                    is_road = _sample_point_is_road(seg, ix_c, iy_c, radius=radius)
                    col = (0, 200, 0) if is_road else (0, 0, 200)
                cv2.circle(frame, (ix_c, iy_c), viz_interior_point_radius, col, -1)

    def get_zone_safety_status(self, direction):
        """
        Aturan safety sederhana:
        - 'maju'        : butuh ≥2 zona center (2m,4m,6m) yang terdeteksi.
        - 'belok_kiri'  : butuh ≥1 zona left (2m/4m/6m).
        - 'belok_kanan' : butuh ≥1 zona right (2m/4m/6m).
        """
        if direction in ['maju']:
            centers = [self.zones[d]['detected']['center']
                       for d in ['2m', '4m', '6m'] if d in self.zones]
            return sum(1 for v in centers if v) >= 2

        if direction in ['belok_kanan', 'kanan']:
            rights = [self.zones[d]['detected']['right']
                      for d in ['2m', '4m', '6m'] if d in self.zones]
            return any(rights)

        if direction in ['belok_kiri', 'kiri']:
            lefts = [self.zones[d]['detected']['left']
                     for d in ['2m', '4m', '6m'] if d in self.zones]
            return any(lefts)

        return False


def get_segmentation_mask(results, frame_shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Ambil combined segmentation mask dari YOLO results TANPA tergantung class-id.
    - Semua mask dari model akan di-union jadi satu.
    - Output: uint8 (H, W) dengan nilai 0 (background) atau 255 (jalan/area positif).
    Postprocessing:
      - resize menggunakan INTER_NEAREST
      - morphological closing untuk menutup lubang kecil
      - hapus komponen sangat kecil (noise)
    """
    H, W = frame_shape[0], frame_shape[1]
    empty = np.zeros((H, W), dtype=np.uint8)

    if results is None:
        return empty

    # ambil elemen pertama batch
    try:
        r = results[0] if isinstance(results, (list, tuple)) and len(results) > 0 else results
    except Exception:
        r = results

    masks = getattr(r, "masks", None)
    if masks is None:
        return empty

    # ambil data mask sebagai numpy array
    mask_arr = None
    try:
        mask_data = masks.data
        if hasattr(mask_data, "cpu"):
            mask_arr = mask_data.cpu().numpy()
        else:
            mask_arr = np.asarray(mask_data)
    except Exception:
        try:
            mask_arr = np.asarray(masks)
        except Exception:
            mask_arr = None

    if mask_arr is None or mask_arr.size == 0:
        return empty

    # pastikan shape (N, h, w) atau (N, h, w, 1)
    if mask_arr.ndim == 2:
        mask_arr = mask_arr[None, ...]  # jadi (1, h, w)

    # build combined mask (uint8 0/255) but do NOT return early
    combined = np.zeros((H, W), dtype=np.uint8)
    for i in range(mask_arr.shape[0]):
        m = mask_arr[i]
        if m.ndim == 3 and m.shape[2] == 1:
            m = m[:, :, 0]
        try:
            # resize mask to frame size using NEAREST to preserve binary shapes
            if m.shape[:2] != (H, W):
                m_resized = cv2.resize(m.astype(np.float32), (W, H),
                                       interpolation=cv2.INTER_NEAREST)
            else:
                m_resized = m.astype(np.float32)
        except Exception:
            m_resized = np.asarray(m, dtype=np.float32)
        binm = (m_resized > 0.5).astype(np.uint8) * 255
        combined = cv2.bitwise_or(combined, binm)

    # --- Postprocess: ensure binary, closing, remove tiny components ---
    try:
        combined_bin = _ensure_binary_mask(combined)
        combined_bin = _resize_mask_to(combined_bin, (H, W))  # safe-guard
        combined_clean = _morphological_clean(combined_bin, closing_ksize=5, min_component_area=40)
        combined_final = (combined_clean > 0).astype(np.uint8) * 255
        return combined_final
    except Exception:
        # fallback
        return (combined > 0).astype(np.uint8) * 255

def aggregate_thermal_mask(mask: np.ndarray, threshold: float = 0.5) -> tuple:
    """
    Input:
      - mask: binary-like mask (0 or 255) or float mask (0..1)
    Returns:
      - agg_mask (uint8 0/255)
      - avg_heat (float array 0..1) same shape as mask
    Maintains an internal deque of last N masks to produce temporal aggregation.
    """
    if mask is None:
        return None, None
    # normalize to 0..1 float
    if mask.dtype == np.uint8:
        arr = (mask > 127).astype(np.uint8)
    else:
        arr = (mask > threshold).astype(np.uint8)
    _thermal_queue.append(arr.astype(np.float32))
    stack = np.stack(list(_thermal_queue), axis=0).astype(np.float32)
    avg = stack.mean(axis=0)  # 0..1
    agg_mask = (avg >= 0.5).astype(np.uint8) * 255
    return agg_mask, avg

def compute_mask_coverage(mask: np.ndarray, polygon: List[tuple]) -> float:
    """
    Compute fraction of pixels inside polygon that are mask>0
    polygon: list of (x,y) integer pts
    """
    if mask is None or len(polygon) < 3:
        return 0.0
    h, w = mask.shape[:2]
    zone_mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(zone_mask, [pts], 1)
    zone_area = int(zone_mask.sum())
    if zone_area == 0:
        return 0.0
    road_pixels = np.logical_and((mask > 0), (zone_mask > 0))
    road_area = int(road_pixels.sum())
    return float(road_area) / float(zone_area)

def save_mask_png(mask: np.ndarray, ts_ms: int, out_dir: str = "out/masks"):
    os.makedirs(out_dir, exist_ok=True)
    if mask is None:
        return
    out_path = os.path.join(out_dir, f"{ts_ms}.png")
    cv2.imwrite(out_path, mask)

def get_detected_objects_info(results, class_names):
    """Get information about detected objects"""
    objects_info = []

    if len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes.data.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for i, box in enumerate(boxes):
            if i < len(classes):
                class_id = int(classes[i])
                confidence = confidences[i]
                class_name = class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}"
                
                objects_info.append({
                    'class': class_name,
                    'confidence': confidence,
                    'bbox': box[:4]  # x1, y1, x2, y2
                })

    return objects_info

def draw_road_detection_info(frame, roi_monitor):
    """
    Tampilkan info jarak deteksi jalan di kiri atas:
    Left: 4m
    Center: 2m
    Right: 6m
    """
    y_offset = 140
    zones = ['left', 'center', 'right']
    distances = ['10m', '8m', '6m', '4m', '2m']

    for i, zone in enumerate(zones):
        detected_distance = None
        for dist in distances:
            if dist in roi_monitor.zones and roi_monitor.zones[dist]['detected'][zone]:
                detected_distance = dist
                break

        if detected_distance is None:
            detected_distance = 'TIDAK ADA JALAN'

        y_pos = y_offset + (i * 20)
        cv2.putText(frame, f"{zone.capitalize()}: {detected_distance}",
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)


def thermal_check(direction, thermal_input, model_path='../best.pt', conf_threshold=0.25):
    """
    Thermal check wrapper for fuzzy logic integration
    Args:
        direction: 'maju', 'belok_kanan', 'belok_kiri', 'kanan', 'kiri'
        thermal_input: Can be image path, video path, or numpy array
        model_path: Path to YOLO model
        conf_threshold: Confidence threshold for detection
    
    Returns:
        bool: True if path is safe, False if unsafe
    """
    try:
        # Initialize model if not already done
        if not hasattr(thermal_check, 'model') or thermal_check.model is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            thermal_check.model = YOLO(model_path, task='segment')
            if device == 'cuda':
                thermal_check.model.to(device)
            thermal_check.roi_monitor = RoadROIMonitor()
            print(f"Thermal model loaded on {device}")

        # Process thermal input
        if isinstance(thermal_input, str):
            # Input is file path
            if thermal_input.endswith(('.jpg', '.jpeg', '.png')):
                # Single image
                frame = cv2.imread(thermal_input)
                if frame is None:
                    print(f"Could not load image: {thermal_input}")
                    return False
                
                # Run inference
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                if device == 'cuda':
                    results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False, half=True)
                else:
                    results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False)
                
                # Get segmentation mask
                segmentation_mask = get_segmentation_mask(results, frame.shape)
                # update the singleton roi monitor attached to the function
                thermal_check.roi_monitor.update_detection_status(segmentation_mask)
                # draw zones directly on the frame if you want to visualize here
                try:
                    thermal_check.roi_monitor.draw_zones(frame, show_points=False)
                except Exception:
                    pass

                # Check safety for direction
                is_safe = thermal_check.roi_monitor.get_zone_safety_status(direction)

                print(f"Thermal check for {direction}: {'SAFE' if is_safe else 'UNSAFE'}")
                return is_safe
                
            elif thermal_input.endswith(('.mp4', '.avi', '.mov')):
                # Video - process first frame only for efficiency
                cap = cv2.VideoCapture(thermal_input)
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    # Run inference on first frame
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    if device == 'cuda':
                        results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False, half=True)
                    else:
                        results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False)
                    
                    # Get segmentation mask
                    segmentation_mask = get_segmentation_mask(results, frame.shape)
                    # update the singleton roi monitor attached to the function
                    thermal_check.roi_monitor.update_detection_status(segmentation_mask)
                    # draw zones directly on the frame if you want to visualize here
                    try:
                        thermal_check.roi_monitor.draw_zones(frame, show_points=False)
                    except Exception:
                        pass

                    # Check safety for direction
                    is_safe = thermal_check.roi_monitor.get_zone_safety_status(direction)

                    print(f"Thermal check for {direction}: {'SAFE' if is_safe else 'UNSAFE'}")
                    return is_safe
                else:
                    print(f"Could not read video frame: {thermal_input}")
                    return False
                    
        elif isinstance(thermal_input, np.ndarray):
            # Input is numpy array (frame)
            frame = thermal_input
            
            # Run inference
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            if device == 'cuda':
                results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False, half=True)
            else:
                results = thermal_check.model(frame, imgsz=640, conf=conf_threshold, verbose=False)
            
            # Get segmentation mask
            segmentation_mask = get_segmentation_mask(results, frame.shape)
            # update the singleton roi monitor attached to the function
            thermal_check.roi_monitor.update_detection_status(segmentation_mask)
            # draw zones directly on the frame if you want to visualize here
            try:
                thermal_check.roi_monitor.draw_zones(frame, show_points=False)
            except Exception:
                pass

            # Check safety for direction
            is_safe = thermal_check.roi_monitor.get_zone_safety_status(direction)

            print(f"Thermal check for {direction}: {'SAFE' if is_safe else 'UNSAFE'}")
            return is_safe
            
        else:
            print("Invalid thermal input type")
            return False
            
    except Exception as e:
        print(f"Error in thermal_check: {e}")
        return False  # Return unsafe on error (safety first)

# Initialize model cache
thermal_check.model = None
thermal_check.roi_monitor = None


def process_video(input_path, output_path, model_path, imgsz, conf):
    import cv2
    import time
    import os
    import numpy as np
    from ultralytics import YOLO

    # ==============================
    # Load model
    # ==============================
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    device = "cuda" if model.device.type != "cpu" else "cpu"
    print(f"Using device: {device}")

    # ==============================
    # Video input
    # ==============================
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video Info: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")

    # ==============================
    # Video output
    # ==============================
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # ==============================
    # ROI Monitor (INI YANG BENAR ✅)
    # ==============================
    roi_monitor = RoadROIMonitor()

    frame_count = 0
    paused = False

    print("Processing video with zone monitoring...")
    print("Controls:")
    print("   - Press 'q' to quit")
    print("   - Press 'p' to pause/resume")
    print("   - Press 's' to skip 30 frames")
    print("   - Press 'r' to restart from beginning")

    # ==============================
    # Main loop
    # ==============================
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video.")
                break

            frame_count += 1

            # ==============================
            # YOLO inference
            # ==============================
            results = model(
                frame,
                imgsz=imgsz,
                conf=conf,
                device=device,
                verbose=False
            )[0]

            processed_frame = frame.copy()

            # ==============================
            # Segmentation mask
            # ==============================
            segmentation_mask = get_segmentation_mask(results, frame.shape)

            if segmentation_mask is not None:
                segmentation_mask = (segmentation_mask > 0).astype(np.uint8) * 255

                # Temporal aggregation (opsional)
                agg_mask, avg_heat = aggregate_thermal_mask(segmentation_mask)
                if agg_mask is not None:
                    segmentation_mask = agg_mask

                # ✅ UPDATE ROI MONITOR (FIX ERROR)
                roi_monitor.update_detection_status(segmentation_mask)

            # ==============================
            # Draw zones
            # ==============================
            roi_monitor.draw_zones(processed_frame)

            # ==============================
            # Detected objects
            # ==============================
            objects_info = get_detected_objects_info(
                results,
                roi_monitor.class_names
            )

            # ==============================
            # Warning logic
            # ==============================
            warnings = roi_monitor.check_warnings(frame_count)

            for warn in warnings:
                cv2.putText(
                    processed_frame,
                    warn,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2
                )

            # ==============================
            # Info overlay
            # ==============================
            cv2.putText(
                processed_frame,
                f"Frame: {frame_count}/{total_frames}",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            out.write(processed_frame)
            cv2.imshow("Road Segmentation with Zone Monitoring", processed_frame)

        # ==============================
        # Keyboard control
        # ==============================
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("s"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count + 30)
        elif key == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Processing finished.")


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser("Thermal Road Segmentation Inference")
    parser.add_argument(
        "--input",
        type=str,
        default="thermal_video.mp4",
        help="Input video path"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_video.mp4",
        help="Output video path"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best.pt",
        help="YOLO segmentation model"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )

    args = parser.parse_args()

    print("Starting video processing...")
    print(f"Input : {args.input}")
    print(f"Output: {args.output}")
    print(f"Model : {args.model}")

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input video not found: {args.input}")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    process_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        imgsz=args.imgsz,
        conf=args.conf
    )
