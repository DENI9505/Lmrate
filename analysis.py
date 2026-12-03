"""Замеры лица по фронтальному фото (MediaPipe FaceLandmarker).
Возвращает ТОЛЬКО сырые числа; оценки и нормы живут в norms.json + scoring.py.

Чтобы добавить замер: посчитай его в geometry.py -> raw_from_points(), положи в R["имя"],
затем опиши "имя" в norms.json -> metrics (см. README).
"""
import math
import os
import threading
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from geometry import raw_from_points

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
if not os.path.exists(MODEL_PATH):          # модель ~4 МБ, качается один раз
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE, num_faces=1,
    min_face_detection_confidence=0.5))
_lock = threading.Lock()


class FaceError(Exception):
    pass


def _landmarks(img):
    h, w = img.shape[:2]
    s = 1280 / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    with _lock:
        res = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        raise FaceError("no_face")
    P = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]])  # 478 точек, с радужкой
    a, b = sorted([P[468, :2], P[473, :2]], key=lambda p: p[0])  # выравниваем крен
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    M = cv2.getRotationMatrix2D(tuple(((a + b) / 2).tolist()), ang, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    P[:, :2] = P[:, :2] @ M[:, :2].T + M[:, 2]
    return img, P


def _skin(img, P):
    mask = np.zeros(img.shape[:2], np.uint8)
    for idx in ([50, 101, 118, 117, 123, 205, 36], [280, 330, 347, 346, 352, 425, 266]):
        cv2.fillConvexPoly(mask, cv2.convexHull(P[idx, :2].astype(np.int32)), 255)
    brow_y = P[[105, 334], 1].mean()
    gap = brow_y - P[10, 1]
    cv2.rectangle(mask, (int(P[105, 0]), int(P[10, 1] + 0.15 * gap)),
                  (int(P[334, 0]), int(brow_y - 0.15 * gap)), 255, -1)
    m = mask > 0
    if m.sum() < 500:
        return {}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = float((gray - cv2.GaussianBlur(gray, (0, 0), 2))[m].std())
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    col = float((lab[..., 1][m].std() + lab[..., 2][m].std()) / 2)
    return {"skin_texture": tex, "skin_tone": col}


def locate(img_bgr):
    """-> (выровненное изображение, landmarks 478x3)"""
    return _landmarks(img_bgr)


def skin_metrics(img, P):
    return _skin(img, P)


def measure_full(img_bgr):
    """-> (leveled_img, P, raw, warns) ; warns — коды ('yaw')"""
    img, P = _landmarks(img_bgr)
    R, aux = raw_from_points(P)
    R.update(_skin(img, P))
    return img, P, R, (["yaw"] if abs(aux["yaw"]) > 0.08 else [])


def annotate(img, P):
    """Статичная картинка с линиями (запасной вариант, если видео не собралось)."""
    _, aux = raw_from_points(P)
    xs, mid, brow_y = aux["xs"], aux["mid"], aux["brow_y"]
    vis = img.copy()
    th = max(1, vis.shape[1] // 600)
    for y in (P[10, 1], brow_y, P[2, 1], P[152, 1]):
        cv2.line(vis, (0, int(y)), (vis.shape[1], int(y)), (255, 180, 0), th)
    for x in xs:
        cv2.line(vis, (int(x), int(P[10, 1])), (int(x), int(P[152, 1])), (0, 200, 255), th)
    cv2.line(vis, (int(mid), int(P[10, 1])), (int(mid), int(P[152, 1])), (0, 255, 0), th)
    for i in (33, 133, 263, 362, 61, 291, 172, 397, 234, 454, 129, 358, 468, 473):
        cv2.circle(vis, (int(P[i, 0]), int(P[i, 1])), th + 2, (0, 0, 255), -1)
    return cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def measure(img_bgr):
    """-> (raw, annotated_jpeg, warnings) — для cli.py"""
    img, P, R, warns = measure_full(img_bgr)
    return R, annotate(img, P), warns
