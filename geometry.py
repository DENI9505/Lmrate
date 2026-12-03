"""Чистая геометрия: landmarks -> сырые замеры. Без mediapipe и без картинок,
поэтому используется и для анализа, и для morph-оптимизации."""
import math

import numpy as np

# точки, которые участвуют в замерах (их двигает morph)
CONTROL = [10, 152, 234, 454, 105, 334, 107, 336, 46, 276, 468, 473, 33, 133, 263, 362,
           159, 145, 386, 374, 168, 2, 1, 13, 14, 0, 17, 61, 291, 129, 358, 172, 397,
           176, 400, 93, 323, 54, 284]


def angle(v1, v2):
    c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def raw_from_points(P):
    """P: (N,3) landmarks (уже выровненные по крену). -> (raw dict, aux dict)"""
    d = lambda a, b: float(np.linalg.norm(P[a, :2] - P[b, :2]))
    W, H = d(234, 454), d(10, 152)           # H — от точки 10 (не от трихиона) до подбородка
    brow_y = float(P[[105, 334], 1].mean())
    eye_y = float(P[[468, 473], 1].mean())
    ipd = d(468, 473)
    mid = float(P[[10, 168, 2, 152], 0].mean())
    mouth_w, nw, jaw_w, chin_w = d(61, 291), d(129, 358), d(172, 397), d(176, 400)
    ew_r, ew_l = d(33, 133), d(263, 362)
    ew = (ew_r + ew_l) / 2
    eh = (d(159, 145) + d(386, 374)) / 2
    icd = d(133, 362)
    em = float(P[13, 1] - eye_y)

    R = {}
    t = np.array([brow_y - P[10, 1], P[2, 1] - brow_y, P[152, 1] - P[2, 1]])
    t = t / t.sum()
    R["third_upper"], R["third_mid"], R["third_lower"] = map(float, t)
    R["thirds_dev"] = float(np.abs(t - 1 / 3).sum())
    R["lower_split"] = float((P[152, 1] - P[13, 1]) / (P[152, 1] - P[2, 1]))

    xs = np.sort(P[[234, 33, 133, 362, 263, 454], 0])
    f = np.diff(xs)
    f = f / f.sum()
    R["fifths_dev"] = float(np.abs(f - 0.2).sum())

    pairs = [(33, 263), (133, 362), (61, 291), (234, 454), (172, 397), (105, 334), (129, 358), (468, 473)]
    R["asym"] = float(np.mean([(abs((mid - P[a, 0]) - (P[b, 0] - mid)) + abs(P[a, 1] - P[b, 1])) / W
                               for a, b in pairs]))
    R["asym_eyes"] = abs(ew_r - ew_l) / ew
    R["asym_brows"] = float(abs(P[105, 1] - P[334, 1]) / W)
    R["asym_mouth"] = float(abs(P[61, 1] - P[291, 1]) / W)
    R["asym_jaw"] = float(abs((mid - P[172, 0]) - (P[397, 0] - mid)) / W)

    R["eye_aspect"], R["icd_ew"], R["ew_W"], R["ipd_W"] = eh / ew, icd / ew, ew / W, ipd / W
    R["canthal_tilt"] = float(np.mean([
        math.degrees(math.atan2(P[133, 1] - P[33, 1], abs(P[133, 0] - P[33, 0]))),
        math.degrees(math.atan2(P[362, 1] - P[263, 1], abs(P[362, 0] - P[263, 0])))]))
    R["brow_gap"] = (d(105, 159) + d(334, 386)) / 2 / ew
    R["brow_tilt"] = float(np.mean([
        math.degrees(math.atan2(P[107, 1] - P[46, 1], abs(P[107, 0] - P[46, 0]))),
        math.degrees(math.atan2(P[336, 1] - P[276, 1], abs(P[336, 0] - P[276, 0])))]))

    R["midface_ratio"] = ipd / em
    R["compactness"] = em / H
    R["fwhr"] = float(W / (P[0, 1] - brow_y))
    R["tfwhr"] = H / W
    R["forehead_W"] = d(54, 284) / W

    R["jaw_W"] = jaw_w / W
    R["gonial"] = angle(P[93, :2] - P[172, :2], P[152, :2] - P[172, :2])
    R["jaw_taper"] = chin_w / jaw_w
    R["chin_W"] = chin_w / W
    R["chin_proj"] = float(P[17, 2] - P[152, 2]) / H      # z<0 = ближе к камере; на анфасе шумно
    R["mouth_chin"] = mouth_w / chin_w
    R["nosew_chinw"] = nw / chin_w
    R["convexity"] = angle(P[168, 1:] - P[2, 1:], P[152, 1:] - P[2, 1:])   # шумно на анфасе

    R["nw_W"], R["nw_icd"] = nw / W, nw / icd
    R["nhwr"] = d(168, 2) / nw
    R["mouth_W"], R["mouth_ipd"], R["mouth_nose"] = mouth_w / W, mouth_w / ipd, mouth_w / nw
    R["lip_ratio"] = d(14, 17) / max(d(0, 13), 1e-6)
    R["lip_full"] = (d(0, 13) + d(14, 17)) / mouth_w
    R["philtrum"] = d(2, 0) / d(17, 152)
    R["mouth_tilt"] = math.degrees(math.atan2(P[13, 1] - (P[61, 1] + P[291, 1]) / 2, mouth_w / 2))

    yaw = float((P[1, 0] - (P[234, 0] + P[454, 0]) / 2) / W)
    return {k: float(v) for k, v in R.items()}, {"xs": xs, "mid": mid, "brow_y": brow_y, "yaw": yaw}
