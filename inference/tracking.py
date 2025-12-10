# thermal/inference/tracking.py
import numpy as np
import cv2
from collections import deque
import time
from typing import Dict, Any, Tuple

class ZoneTracker:
    """
    Per-zone lightweight tracker to compute:
      - persistence (fraction of recent frames zone was unsafe)
      - centroid history -> estimate velocity (pixels/sec)
    Usage:
      tracker = ZoneTracker(window_size=8)
      info = tracker.update_and_get(zone_key, mask, polygon, ts_ms,
                                    coverage_threshold=0.03, mask_is_road=True)
    Notes:
      - mask should be binary 0/255 uint8 for whole frame
      - mask_is_road: True if mask>0 denotes ROAD pixels (so high coverage -> SAFE)
                      False if mask>0 denotes OBSTACLE pixels (so high coverage -> UNSAFE)
    """
    def __init__(self, window_size: int = 8):
        self.window_size = window_size
        self.hist = {}  # zone_key -> deque of (ts_ms, unsafe_bool)
        self.centroids = {}  # zone_key -> deque of (ts_ms, (x,y))
        self.zone_keys = []

    def ensure_zone(self, zone_key: str):
        if zone_key not in self.hist:
            self.hist[zone_key] = deque(maxlen=self.window_size)
            self.centroids[zone_key] = deque(maxlen=self.window_size)
            self.zone_keys.append(zone_key)

    def compute_centroid(self, mask, polygon):
        # mask: 0/255 uint8; polygon ignored here (centroid of masked area)
        if mask is None:
            return None
        M = cv2.moments(mask)
        if not M:
            return None
        if M.get('m00', 0) == 0:
            return None
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return (cx, cy)

    def update_and_get(self, zone_key: str, mask, polygon, ts_ms: int,
                       coverage_threshold: float = 0.03,
                       mask_is_road: bool = True) -> Dict[str, Any]:
        """
        mask expected to be binary 0/255 for the whole frame;
        polygon used to crop mask internally by caller if needed.
        If mask_is_road == True: mask>0 means road pixels (so high coverage -> SAFE).
        If mask_is_road == False: mask>0 means obstacle pixels (so high coverage -> UNSAFE).
        Returns dict: {'persistence': 0..1, 'velocity': pixels/sec, 'coverage': 0..1}
        """
        import cv2 as _cv2
        self.ensure_zone(zone_key)

        unsafe = False
        coverage = 0.0
        try:
            if mask is not None and polygon is not None and len(polygon) >= 3:
                h, w = mask.shape[:2]
                zone_m = np.zeros((h, w), dtype=np.uint8)
                _cv2.fillPoly(zone_m, [np.array(polygon, dtype=np.int32)], 1)
                zone_area = int(zone_m.sum())
                if zone_area > 0:
                    # count pixels where mask>0 inside polygon
                    road_pixels = int(np.logical_and(mask > 0, zone_m > 0).sum())
                    coverage = float(road_pixels) / float(zone_area)
                    if mask_is_road:
                        # mask marks road pixels → unsafe when coverage is LOW
                        unsafe = coverage < coverage_threshold
                    else:
                        # mask marks obstacles → unsafe when coverage is HIGH
                        unsafe = coverage >= coverage_threshold
            else:
                # fallback: if caller didn't supply polygon, decide by mask semantics
                if mask_is_road:
                    # if mask is road, presence of mask means safe — so unsafe False
                    unsafe = False
                else:
                    # if mask marks obstacles, any mask>0 means unsafe
                    unsafe = (mask is not None and mask.max() > 0)
        except Exception:
            # conservative fallback
            unsafe = True

        # store 1/0
        self.hist[zone_key].append((ts_ms, 1 if unsafe else 0))

        # centroid (compute on cropped mask if polygon given)
        centroid = None
        try:
            area_mask = mask
            if polygon is not None and len(polygon) >= 3 and mask is not None:
                h, w = mask.shape[:2]
                zone_m = np.zeros((h, w), dtype=np.uint8)
                _cv2.fillPoly(zone_m, [np.array(polygon, dtype=np.int32)], 1)
                area_mask = (mask > 0) & (zone_m > 0)
                area_mask = (area_mask.astype(np.uint8) * 255)
            M = _cv2.moments(area_mask) if area_mask is not None else None
            if M and M.get('m00', 0) != 0:
                centroid = (int(M['m10']/M['m00']), int(M['m01']/M['m00']))
        except Exception:
            centroid = None

        if centroid is not None:
            self.centroids[zone_key].append((ts_ms, centroid))

        # persistence: fraction of recent frames that were flagged unsafe
        arr = [v for (_, v) in self.hist[zone_key]]
        persistence = float(sum(arr)) / float(len(arr)) if len(arr) > 0 else 0.0

        # velocity using two most recent centroids (pixels / sec)
        vel = 0.0
        if len(self.centroids[zone_key]) >= 2:
            (t1, c1) = self.centroids[zone_key][-1]
            (t0, c0) = self.centroids[zone_key][-2]
            dt = max(1, (t1 - t0)) / 1000.0
            dist = np.linalg.norm(np.array(c1) - np.array(c0))
            vel = dist / dt

        return {'persistence': persistence, 'velocity': vel, 'coverage': coverage}
