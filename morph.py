"""Morph: двигает landmarks так, чтобы замеры попали в нормы из norms.json,
и деформирует фото (кусочно-аффинный warp по триангуляции Делоне).
После каждого раунда лицо ИЗМЕРЯЕТСЯ заново на новом фото, так что итоговый балл честный."""
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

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


IDX = {p: i for i, p in enumerate(CONTROL)}
EYES = ((468, (33, 133, 159, 145)), (473, (263, 362, 386, 374)))


def _tie_irises(x, x0):
    """Радужка двигается вместе с глазом, а не сама по себе (иначе глаз «рвётся»)."""
    x = x.copy()
    for iris, pts in EYES:
        x[IDX[iris]] = x0[IDX[iris]] + np.mean([x[IDX[p]] - x0[IDX[p]] for p in pts], axis=0)
    return x


# парные точки (левая/правая) и точки на средней линии — морф двигает их СИММЕТРИЧНО
PAIRS = [(234, 454), (105, 334), (107, 336), (46, 276), (468, 473), (33, 263), (133, 362),
         (159, 386), (145, 374), (129, 358), (61, 291), (172, 397), (176, 400), (93, 323), (54, 284)]
MID = [10, 152, 168, 2, 1, 13, 14, 0, 17]


def _sym_setup(x0):
    mid = float(x0[[IDX[p] for p in MID], 0].mean())
    pairs = []
    for a, b in PAIRS:
        if x0[IDX[a], 0] > x0[IDX[b], 0]:
            a, b = b, a
        pairs.append((IDX[a], IDX[b]))
    return mid, pairs, [IDX[p] for p in MID]


def _build(theta, mid, pairs, midi, n):
    x = np.zeros((n, 2))
    k = 0
    for ia, ib in pairs:
        x[ia] = (mid - theta[k], theta[k + 1])
        x[ib] = (mid + theta[k], theta[k + 1])
        k += 2
    for i in midi:
        x[i] = (mid, theta[k])
        k += 1
    return x


def _theta0(x0, mid, pairs, midi):
    t = []
    for ia, ib in pairs:
        t += [(x0[ib, 0] - x0[ia, 0]) / 2, (x0[ia, 1] + x0[ib, 1]) / 2]
    return np.array(t + [x0[i, 1] for i in midi])


def optimize(P, sex, steps=100, cap_frac=0.03, lam=2.0):
    """Adam по параметрам СИММЕТРИЧНОГО лица. cap_frac — макс. сдвиг за раунд (доля ширины лица)."""
    N = scoring.norms()
    C = CONTROL
    W = abs(P[454, 0] - P[234, 0])
    x_orig = P[C, :2].copy()
    mid, pairs, midi = _sym_setup(x_orig)
    th0 = _theta0(x_orig, mid, pairs, midi)
    xs0 = _build(th0, mid, pairs, midi, len(C))      # симметризованная база
    base = P.copy()

    def to_x(th):
        return _tie_irises(_build(th, mid, pairs, midi, len(C)), xs0)

    def f(th):
        x = to_x(th)
        Q = base.copy()
        Q[C, :2] = x
        raw, _ = raw_from_points(Q)
        return _loss(raw, sex, N) + lam * float((((x - x_orig) / W) ** 2).sum())

    eps, lr, cap = 0.002 * W, 0.003 * W, cap_frac * W
    th = th0.copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    for t in range(1, steps + 1):
        f0 = f(th)
        g = np.zeros_like(th)
        for i in range(th.size):
            th[i] += eps
            g[i] = (f(th) - f0) / eps
            th[i] -= eps
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        th = th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
        th = th0 + np.clip(th - th0, -cap, cap)
    return to_x(th)


def warp(img, src, dst, P):
    """Плавная деформация (thin-plate spline) вместо кусочно-аффинной: без разрывов и дыр.
    src/dst — контрольные точки до/после. Вокруг лица стоят неподвижные якоря.
    Если поле даёт складки (якобиан < 0.3), смещения автоматически ослабляются."""
    h, w = img.shape[:2]
    W = abs(P[454, 0] - P[234, 0])
    c = P[[10, 152, 234, 454], :2].mean(0)
    ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = np.c_[c[0] + 0.95 * W * np.cos(ang), c[1] + 1.15 * W * np.sin(ang)]
    border = np.array([[0, 0], [w / 2, 0], [w - 1, 0], [0, h / 2], [w - 1, h / 2],
                       [0, h - 1], [w / 2, h - 1], [w - 1, h - 1]], float)
    anchors = np.vstack([ring, border])
    q = np.vstack([dst, anchors])                                   # куда
    d_src = np.vstack([src - dst, np.zeros_like(anchors)])          # откуда: смещение обратного отображения
    step = 8
    gx, gy = np.meshgrid(np.arange(0, w + step, step), np.arange(0, h + step, step))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(float)
    for k in range(5):
        rbf = RBFInterpolator(q, d_src * (0.6 ** k), kernel="thin_plate_spline", smoothing=5.0)
        D = rbf(grid).reshape(gx.shape + (2,))
        dxy = np.gradient(D[..., 0], step, axis=1), np.gradient(D[..., 0], step, axis=0)
        dyx = np.gradient(D[..., 1], step, axis=1), np.gradient(D[..., 1], step, axis=0)
        det = (1 + dxy[0]) * (1 + dyx[1]) - dxy[1] * dyx[0]
        if det.min() > 0.3:
            break
    Dfull = cv2.resize(D.astype(np.float32), (gx.shape[1] * step, gx.shape[0] * step),
                       interpolation=cv2.INTER_LINEAR)[:h, :w]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + Dfull[..., 0], yy + Dfull[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _rate(img, P, skin, sex):
    raw, _ = raw_from_points(P)
    raw.update(skin)
    return scoring.rate(raw, sex)["composites"]


def run(img_bgr, sex, rounds=3, target=97.0, cap_frac=0.03):
    """-> dict(jpeg, history, before, after). Бросает analysis.FaceError, если лицо не найдено."""
    img, P = analysis.locate(img_bgr)
    skin = analysis.skin_metrics(img, P)       # кожа от warp не меняется — берём исходную
    before = _rate(img, P, skin, sex)
    orig_img, best_img, best = img, img, before
    history = [before["Overall"]]
    for _ in range(rounds):
        x = optimize(P, sex, cap_frac=cap_frac)
        new = warp(img, P[CONTROL, :2], x, P)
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
    return {"jpeg": jpeg, "history": history, "before": before, "after": best,
            "orig_img": orig_img, "morph_img": best_img}
