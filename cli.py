"""Локальный тест без Telegram: python cli.py photo.jpg male|female
Печатает все замеры и оценки, пишет out.jpg. Удобно для калибровки norms.json."""
import sys

import cv2

import scoring
from analysis import measure

img = cv2.imread(sys.argv[1])
sex = sys.argv[2] if len(sys.argv) > 2 else "male"
raw, vis, warns = measure(img)
res = scoring.rate(raw, sex)
N = scoring.norms()
for k, v in raw.items():
    sc = res["singles"].get(k)
    print(f"{k:<14}{scoring.fmt_raw(k, v):>10}" + (f"   -> {sc:5.1f}" if sc is not None else ""))
print()
for name in N["display_order"]:
    s = res["composites"][name]
    print(f"{name:<22}{s:5.1f} {scoring.tier(s)}")
print(warns)
open("out.jpg", "wb").write(vis)
