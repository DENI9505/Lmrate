"""Morph: двигает landmarks так, чтобы замеры попали в нормы из norms.json,
и деформирует фото (кусочно-аффинный warp по триангуляции Делоне).
После каждого раунда лицо ИЗМЕРЯЕТСЯ заново на новом фото, так что итоговый балл честный."""
import cv2
import numpy as np
from scipy.spatial import Delaunay

import analysis
import scoring
from geometry import CONTROL, raw_from_points

# замеры, которые 2D-деформацией не изменить осмысленно (z-глубина) или не геометрия
SKIP = {"chin_proj", "convexity", "skin_texture", "skin_tone"}


def _spec(entry, sex):
    s = entry.get(sex) if ("male" in entry or "female" in entry) else entry.get("both")
    return s or None


def _loss(raw, sex, N):
    """Сумма штрафов за выход замеров из норм (квадратичная — есть градиент и вдали от нормы)."""
    tot = 0.0
    for name, m in N["metrics"].items():
        if name in SKIP or name not in raw:
            continue
        v = raw[name]
        for sp in m["specs"].values():
            s = _spec(sp, sex)
            if not s:
                continue
            lo, hi = s["range"]
            if s["mode"] == "band":
                dev = 0 if lo <= v <= hi else (lo - v if v < lo else v - hi)
                tot += (dev / s["tol"]) ** 2
            else:
                tot += 4 * max(0.0, 1 - (v - lo) / (hi - lo)) ** 2
    return tot


def optimize(P, sex, steps=100, cap_frac=0.06, lam=2.0):
    """Adam по смещениям контрольных точек. cap_frac — макс. сдвиг точки за раунд (доля ширины лица)."""
    N = scoring.norms()
    C = CONTROL
    W = abs(P[454, 0] - P[234, 0])
    x0 = P[C, :2].copy()
    base = P.copy()

    def f(x):
        Q = base.copy()
        Q[C, :2] = x
        raw, _ = raw_from_points(Q)
        return _loss(raw, sex, N) + lam * float((((x - x0) / W) ** 2).sum())

    eps, lr, cap = 0.002 * W, 0.004 * W, cap_frac * W
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        f0 = f(x)
        g = np.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(2):
                x[i, j] += eps
                g[i, j] = (f(x) - f0) / eps
                x[i, j] -= eps
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        x = x - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
        x = x0 + np.clip(x - x0, -cap, cap)
    return x


def spread(P, x_new):
    """Смещения контрольных точек -> плавное смещение всех 478 точек."""
    C = CONTROL
    W = abs(P[454, 0] - P[234, 0])
    disp_c = x_new - P[C, :2]
    d2 = ((P[:, None, :2] - P[C, :2][None]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * (0.15 * W) ** 2))
    out = P[:, :2] + (w @ disp_c) / (w.sum(1, keepdims=True) + 0.15)
    out[C] = x_new
    return out


def warp(img, src, dst):
    h, w = img.shape[:2]
    anchors = np.array([[0, 0], [w / 2, 0], [w - 1, 0], [0, h / 2], [w - 1, h / 2],
                        [0, h - 1], [w / 2, h - 1], [w - 1, h - 1]], float)
    S, D = np.vstack([src, anchors]), np.vstack([dst, anchors])
    D[:, 0], D[:, 1] = np.clip(D[:, 0], 0, w - 1), np.clip(D[:, 1], 0, h - 1)
    moved = np.abs(S - D).max(1) > 0.25
    out = img.copy()
    for t in Delaunay(S).simplices:
        if not moved[t].any():
            continue
        s, d = S[t].astype(np.float32), D[t].astype(np.float32)
        x, y, bw, bh = cv2.boundingRect(d)
        roi = out[y:y + bh, x:x + bw]
        bh, bw = roi.shape[:2]
        if bw < 1 or bh < 1:
            continue
        d_rel = d - np.array([x, y], np.float32)
        e1, e2 = d_rel[1] - d_rel[0], d_rel[2] - d_rel[0]
        if abs(e1[0] * e2[1] - e1[1] * e2[0]) < 1e-2:       # вырожденный треугольник
            continue
        M = cv2.getAffineTransform(d_rel, s)
        patch = cv2.warpAffine(img, M, (bw, bh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT)
        mask = np.zeros((bh, bw), np.uint8)
        poly = np.round(d_rel).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        cv2.polylines(mask, [poly], True, 255, 1)       # закрываем швы между треугольниками
        roi[mask > 0] = patch[mask > 0]
    return out


def _rate(img, P, skin, sex):
    raw, _ = raw_from_points(P)
    raw.update(skin)
    return scoring.rate(raw, sex)["composites"]


def run(img_bgr, sex, rounds=4, target=97.0):
    """-> dict(jpeg, history, before, after). Бросает analysis.FaceError, если лицо не найдено."""
    img, P = analysis.locate(img_bgr)
    skin = analysis.skin_metrics(img, P)       # кожа от warp не меняется — берём исходную
    before = _rate(img, P, skin, sex)
    best_img, best = img, before
    history = [before["Overall"]]
    for _ in range(rounds):
        x = optimize(P, sex)
        new = warp(img, P[:, :2], spread(P, x))
        try:
            img2, P2 = analysis.locate(new)
        except analysis.FaceError:
            break
        comp = _rate(img2, P2, skin, sex)
        history.append(comp["Overall"])
        if comp["Overall"] <= best["Overall"]:
            break
        best_img, best = img2, comp
        img, P = img2, P2
        if comp["Overall"] >= target:
            break
    jpeg = cv2.imencode(".jpg", best_img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return {"jpeg": jpeg, "history": history, "before": before, "after": best}
