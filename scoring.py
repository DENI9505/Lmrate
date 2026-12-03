"""Скоринг по norms.json. Не зависит от mediapipe, код менять почти не нужно."""
import json
import math
import pathlib

import numpy as np

NORMS_PATH = pathlib.Path(__file__).with_name("norms.json")
_norms = None


def gauss(dev, tol):
    return float(100 * math.exp(-0.5 * (dev / tol) ** 2))


def _spec_score(spec, v):
    lo, hi = spec["range"]
    if spec["mode"] == "lin":
        return float(np.clip((v - lo) / (hi - lo), 0, 1) * 100)
    dev = 0 if lo <= v <= hi else (lo - v if v < lo else v - hi)
    return gauss(dev, spec["tol"])


def _split(ref):
    name, _, spec = ref.partition("@")
    return name, (spec or "default")


def _validate(n):
    for k in ("tiers", "display_order", "metrics", "composites"):
        if k not in n:
            raise ValueError(f"нет секции '{k}'")
    for cname, c in n["composites"].items():
        for ref in c.get("parts", {}):
            name, spec = _split(ref)
            if name in n["metrics"]:
                if spec not in n["metrics"][name]["specs"]:
                    raise ValueError(f"{cname}: у метрики {name} нет спеки '{spec}'")
            elif name not in n["composites"]:
                raise ValueError(f"{cname}: неизвестная часть '{ref}'")
    for name in n["display_order"]:
        if name not in n["composites"]:
            raise ValueError(f"display_order: нет композита '{name}'")


def load(path=NORMS_PATH):
    """Читает и проверяет norms.json. При ошибке старые нормы остаются."""
    global _norms
    n = json.loads(pathlib.Path(path).read_text("utf-8"))
    _validate(n)
    _norms = n
    return n


def norms():
    return _norms or load()


def tier(s):
    for t, th in sorted(norms()["tiers"].items(), key=lambda kv: -kv[1]):
        if s >= th:
            return t
    return "T5"


def _metric(name, spec, raw, sex):
    n = norms()["metrics"][name]
    s = n["specs"].get(spec)
    if not s or name not in raw:
        return None
    s = s.get(sex) if ("male" in s or "female" in s) else s.get("both", s)
    return None if not s else _spec_score(s, raw[name])


def rate(raw, sex):
    """raw: {имя_замера: число}. Возвращает dict со всеми оценками."""
    N = norms()
    memo, busy = {}, set()

    def comp(name):
        if name in memo:
            return memo[name]
        if name in busy:
            raise ValueError(f"цикл в композитах: {name}")
        busy.add(name)
        c = N["composites"][name]
        if c.get("special") == "averageness":
            zs = [abs(raw[m] - mu) / sd for m, (mu, sd) in c["norms"].items() if m in raw]
            val = gauss(float(np.mean(zs)), c.get("tol", 1.5)) if zs else None
        else:
            num = den = 0.0
            for ref, w in c["parts"].items():
                nm, sp = _split(ref)
                v = _metric(nm, sp, raw, sex) if nm in N["metrics"] else comp(nm)
                if v is not None:
                    num += v * w
                    den += w
            val = num / den if den else None
        busy.discard(name)
        memo[name] = val
        return val

    comps = {k: comp(k) for k in N["composites"]}
    singles = {}
    for k, v in N["metrics"].items():
        sc = _metric(k, "default", raw, sex)
        if sc is not None:
            singles[k] = sc
    return {"composites": comps, "singles": singles}


def fmt_raw(name, v):
    m = norms()["metrics"][name]
    try:
        return m["fmt"].format(v)
    except Exception:
        return str(v)


def psl(overall):
    """Overall 0-100 -> PSL 0-8 по точкам из norms.json -> psl.points."""
    pts = norms().get("psl", {}).get("points") or [[0, 0.5], [100, 8]]
    return float(np.interp(overall, [p[0] for p in pts], [p[1] for p in pts]))
