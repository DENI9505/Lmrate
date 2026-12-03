"""Видео: 10-секундное сканирование (разметка по шагам) и morph с плавной прозрачностью.
Кодирование — ffmpeg (пакет imageio-ffmpeg приносит свой бинарник). Подписи на видео — ASCII (шрифты OpenCV)."""
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

import scoring
from geometry import raw_from_points

FPS = 24
WIDTH = 720
FONT = cv2.FONT_HERSHEY_DUPLEX
CYAN, GREEN, YELLOW, RED, WHITE = (255, 220, 0), (110, 220, 60), (0, 210, 255), (70, 70, 255), (255, 255, 255)


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def encode(frames, w, h):
    exe = _ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg не найден")
    out = tempfile.mktemp(suffix=".mp4")
    p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                          "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", out], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg завершился с ошибкой")
    data = open(out, "rb").read()
    os.remove(out)
    return data


def _col(score):
    return GREEN if score >= 70 else YELLOW if score >= 55 else RED


def _text(fr, s, org, scale=0.8, col=WHITE, th=2):
    cv2.putText(fr, s, org, FONT, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(fr, s, org, FONT, scale, col, th, cv2.LINE_AA)


def _prep(img, P):
    """Кадрируем вокруг лица (3:4), масштабируем до WIDTH, пересчитываем точки."""
    h, w = img.shape[:2]
    W = abs(P[454, 0] - P[234, 0])
    cx, cy = P[[234, 454], 0].mean(), P[[10, 152], 1].mean()
    cw = min(2.6 * W, w)
    ch = cw * 4 / 3
    if ch > h:
        ch, cw = h, h * 3 / 4
    x0 = int(np.clip(cx - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    crop = img[y0:y0 + int(ch), x0:x0 + int(cw)]
    out_h = int(round(crop.shape[0] * WIDTH / crop.shape[1] / 2)) * 2
    fr = cv2.resize(crop, (WIDTH, out_h), interpolation=cv2.INTER_AREA)
    Q = (P[:, :2] - [x0, y0]) * [WIDTH / crop.shape[1], out_h / crop.shape[0]]
    return fr, Q


def _seg(fr, a, b, p, col=CYAN, th=2):
    a, b = np.asarray(a, float), np.asarray(b, float)
    e = a + (b - a) * min(max(p, 0), 1)
    cv2.line(fr, tuple(a.astype(int)), tuple(e.astype(int)), col, th, cv2.LINE_AA)
    cv2.circle(fr, tuple(a.astype(int)), 4, col, -1, cv2.LINE_AA)
    if p >= 1:
        cv2.circle(fr, tuple(b.astype(int)), 4, col, -1, cv2.LINE_AA)


def _poly(fr, pts, p, col=CYAN, th=2):
    """Ломаная, рисуется постепенно по длине."""
    pts = [np.asarray(x, float) for x in pts]
    lens = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]
    target = sum(lens) * min(max(p, 0), 1)
    for i, L in enumerate(lens):
        if target <= 0:
            break
        _seg(fr, pts[i], pts[i + 1], min(1.0, target / max(L, 1e-6)), col, th)
        target -= L


def _steps(Q, raw, res, lang="en"):
    """Список шагов: (заголовок, оценка 0-100 или None, значение-текст, функция рисования fr,p)."""
    N = scoring.norms()
    comps, singles = res["composites"], res["singles"]
    v = lambda k: scoring.fmt_raw(k, raw[k])
    mid = float(Q[[10, 168, 2, 152], 0].mean())
    brow_y = float(Q[[105, 334], 1].mean())
    ys = [Q[10, 1], brow_y, Q[2, 1], Q[152, 1]]
    xs = sorted(Q[[234, 33, 133, 362, 263, 454], 0])
    x_l, x_r = Q[234, 0] - 40, Q[454, 0] + 40

    def thirds(fr, p):
        for i, y in enumerate(ys):
            _seg(fr, (x_l, y), (x_r, y), p * 4 - i)

    def fifths(fr, p):
        for i, x in enumerate(xs):
            _seg(fr, (x, ys[0]), (x, ys[3]), p * 6 - i * 0.7, YELLOW)

    def symmetry(fr, p):
        _seg(fr, (mid, ys[0]), (mid, ys[3]), p, GREEN)
        for k, (a, b) in enumerate(((33, 263), (61, 291), (172, 397))):
            _seg(fr, Q[a], Q[b], p * 3 - k, WHITE, 1)

    def canthal(fr, p):
        _seg(fr, Q[133], Q[33], p * 2)
        _seg(fr, Q[362], Q[263], p * 2 - 0.5)

    def midface(fr, p):
        _seg(fr, Q[468], Q[473], p * 2)
        m = (Q[468] + Q[473]) / 2
        _seg(fr, m, (m[0], Q[13, 1]), p * 2 - 1, YELLOW)

    def fwhr(fr, p):
        _seg(fr, Q[234], Q[454], p * 2)
        _seg(fr, (mid, brow_y), (mid, Q[0, 1]), p * 2 - 1, YELLOW)

    def jaw(fr, p):
        _poly(fr, [Q[93], Q[172], Q[176], Q[152], Q[400], Q[397], Q[323]], p)

    def cheeks(fr, p):
        _seg(fr, Q[234], Q[454], p * 2, CYAN)
        _seg(fr, Q[172], Q[397], p * 2 - 1, YELLOW)

    def nose(fr, p):
        _seg(fr, Q[129], Q[358], p * 2)
        _seg(fr, Q[168], Q[2], p * 2 - 1, YELLOW)

    def mouth(fr, p):
        _seg(fr, Q[61], Q[291], p * 3)
        _seg(fr, Q[176], Q[400], p * 3 - 1, YELLOW)
        _seg(fr, Q[0], Q[17], p * 3 - 2, WHITE)

    def brows(fr, p):
        _seg(fr, Q[46], Q[107], p * 2)
        _seg(fr, Q[276], Q[336], p * 2)
        _seg(fr, Q[105], Q[159], p * 2 - 1, YELLOW)
        _seg(fr, Q[334], Q[386], p * 2 - 1, YELLOW)

    sg = lambda k: singles.get(k)
    return [
        ("Facial Thirds", comps.get("Facial Thirds"), v("thirds_dev"), thirds),
        ("Facial Fifths", comps.get("Facial Fifths"), v("fifths_dev"), fifths),
        ("Symmetry", comps.get("Symmetry"), v("asym"), symmetry),
        ("Canthal Tilt", comps.get("Canthal Tilt"), v("canthal_tilt"), canthal),
        ("Midface Ratio", comps.get("Midface Ratio"), v("midface_ratio"), midface),
        ("fWHR", comps.get("fWHR"), v("fwhr"), fwhr),
        ("Jawline", comps.get("Jawline"), v("jaw_W") + " CBS", jaw),
        ("Cheekbones", comps.get("Cheekbones"), v("tfwhr") + " TFWHR", cheeks),
        ("Nose", sg("nhwr"), v("nhwr") + " NHWR", nose),
        ("Mouth & Chin", comps.get("Chin Projection"), v("mouth_chin") + " M:C", mouth),
        ("Brows & Eyes", comps.get("Eye Area"), v("brow_gap") + " gap", brows),
    ]


def _banner(fr, title, score, value, p):
    h, w = fr.shape[:2]
    ov = fr.copy()
    cv2.rectangle(ov, (0, 0), (w, 92), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.72, fr, 0.28, 0, fr)
    _text(fr, title, (18, 38), 1.0)
    if score is not None:
        s = f"{round(score)}  {scoring.tier(score)}"
        col = _col(score)
        tw = cv2.getTextSize(s, FONT, 1.0, 2)[0][0]
        _text(fr, s, (w - tw - 18, 38), 1.0, col)
        cv2.rectangle(fr, (18, 62), (w - 18, 74), (60, 60, 60), -1)
        cv2.rectangle(fr, (18, 62), (18 + int((w - 36) * score / 100 * min(1, p * 1.6)), 74), col, -1)
    _text(fr, value, (18, 58) if score is None else (18, 58), 0.55, (210, 210, 210), 1)


def scan_video(img, P, raw, res, sex="male", total_sec=10.0):
    """10-секундное видео разметки. -> mp4 bytes"""
    base, Q = _prep(img, P)
    h, w = base.shape[:2]
    steps = _steps(Q, raw, res)
    n = int(total_sec * FPS)
    intro, outro = int(0.9 * FPS), int(1.6 * FPS)
    per = (n - intro - outro) // len(steps)
    acc = np.zeros_like(base)                    # завершённые шаги (тонко, полупрозрачно)
    overall = res["composites"]["Overall"]
    psl = scoring.psl(overall)

    def frames():
        nonlocal acc
        for f in range(intro):                    # intro: линия-сканер
            fr = base.copy()
            y = int(h * f / intro)
            ov = fr.copy()
            cv2.rectangle(ov, (0, max(0, y - 40)), (w, y), CYAN, -1)
            cv2.addWeighted(ov, 0.25, fr, 0.75, 0, fr)
            cv2.line(fr, (0, y), (w, y), CYAN, 2, cv2.LINE_AA)
            _text(fr, "SCANNING...", (18, 40), 1.0, CYAN)
            yield fr
        for i, (title, score, value, draw) in enumerate(steps):
            for f in range(per):
                p = min(1.0, f / (per * 0.55))
                fr = base.copy()
                m = acc.any(axis=2)
                fr[m] = (fr[m] * 0.45 + acc[m] * 0.55).astype(np.uint8)
                draw(fr, p)
                _banner(fr, f"{i + 1}/{len(steps)}  {title}", score, value, p)
                yield fr
            draw(acc, 1.0)
        rest = n - intro - per * len(steps)       # остаток кадров -> outro
        for f in range(max(rest, outro)):
            t = min(1.0, f / (FPS * 0.5))
            fr = base.copy()
            m = acc.any(axis=2)
            fr[m] = (fr[m] * 0.45 + acc[m] * 0.55).astype(np.uint8)
            ov = fr.copy()
            cv2.rectangle(ov, (0, h // 2 - 130), (w, h // 2 + 130), (15, 15, 15), -1)
            cv2.addWeighted(ov, 0.8 * t, fr, 1 - 0.8 * t, 0, fr)
            if t > 0.2:
                _text(fr, "RESULT", (w // 2 - 80, h // 2 - 70), 0.9, (200, 200, 200), 1)
                _text(fr, f"PSL {psl:.1f} / 8", (w // 2 - 190, h // 2 - 10), 1.9, _col(overall), 3)
                _text(fr, f"SCORE {round(overall)}/100   {scoring.tier(overall)}", (w // 2 - 190, h // 2 + 60), 1.0)
            yield fr

    return encode(frames(), w, h)


def morph_video(orig, morph_img, before, after, total_sec=7.0):
    """Оригинал снизу, morph сверху с прозрачностью 0 -> 100 -> 0 %. -> mp4 bytes"""
    h, w = orig.shape[:2]
    s = WIDTH / w
    o = cv2.resize(orig, (WIDTH, int(round(h * s / 2)) * 2), interpolation=cv2.INTER_AREA)
    m = cv2.resize(morph_img, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_AREA)
    H, Wd = o.shape[:2]
    psl0, psl1 = scoring.psl(before["Overall"]), scoring.psl(after["Overall"])
    n = int(total_sec * FPS)
    hold, up, top = int(0.6 * FPS), int(2.8 * FPS), int(0.8 * FPS)
    down = n - 2 * hold - up - top

    def alpha(f):
        if f < hold:
            return 0.0
        f -= hold
        if f < up:
            return f / up
        f -= up
        if f < top:
            return 1.0
        f -= top
        return max(0.0, 1 - f / max(down, 1))

    def frames():
        for f in range(n):
            a = alpha(f)
            a_e = a * a * (3 - 2 * a)            # smoothstep
            fr = cv2.addWeighted(o, 1 - a_e, m, a_e, 0)
            ov = fr.copy()
            cv2.rectangle(ov, (0, 0), (Wd, 92), (20, 20, 20), -1)
            cv2.addWeighted(ov, 0.72, fr, 0.28, 0, fr)
            _text(fr, f"MORPH {round(a_e * 100)}%", (18, 40), 1.0, CYAN)
            cur = psl0 + (psl1 - psl0) * a_e
            s_txt = f"PSL {cur:.1f}"
            tw = cv2.getTextSize(s_txt, FONT, 1.0, 2)[0][0]
            _text(fr, s_txt, (Wd - tw - 18, 40), 1.0, _col(before["Overall"] + (after["Overall"] - before["Overall"]) * a_e))
            cv2.rectangle(fr, (18, 62), (Wd - 18, 74), (60, 60, 60), -1)
            cv2.rectangle(fr, (18, 62), (18 + int((Wd - 36) * a_e), 74), CYAN, -1)
            yield fr

    return encode(frames(), Wd, H)
