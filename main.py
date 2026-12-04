import json
import math
import os
import statistics


def med(xs):
    return statistics.median(xs)


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    logs = [math.log(max(x, 1e-12)) for x in v]

    # Active readings: drop a low inactive floor cluster when the sorted
    # log-values show a clear gap well below the median.
    srt = sorted(logs)
    med_log = med(logs)
    best_gap = 0.0
    best_i = -1
    for i in range(len(srt) - 1):
        if srt[i] > med_log - 0.3:
            continue
        g = srt[i + 1] - srt[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    thr_active = None
    if best_i >= 0 and math.exp(best_gap) >= 1.45:
        frac = (best_i + 1) / len(srt)
        if frac <= 0.65:
            thr_active = (srt[best_i] + srt[best_i + 1]) / 2.0
    A = [(t[i], logs[i]) for i in range(n)
         if thr_active is None or logs[i] > thr_active]

    # Insufficient-data rules A and B take precedence over shape.
    if len(A) < 15:
        return "insufficient_data", None
    if A[-1][0] - A[0][0] < 14.0:
        return "insufficient_data", None

    # Remove isolated glitches: points far from a rolling median.
    al = [a[1] for a in A]
    roll = [med(al[max(0, i - 2):i + 3]) for i in range(len(A))]
    resid = [abs(al[i] - roll[i]) for i in range(len(A))]
    gthr = max(0.8, 10.0 * med(resid))
    C = [A[i] for i in range(len(A)) if resid[i] <= gthr]
    if len(C) < 15:
        C = A
    ct = [c[0] for c in C]
    cl = [c[1] for c in C]
    s = [med(cl[max(0, i - 2):i + 3]) for i in range(len(C))]

    diffs = [abs(cl[i + 1] - cl[i]) for i in range(len(cl) - 1)]
    sigma = med(diffs) * 1.4826 / math.sqrt(2.0) if diffs else 0.05
    thr = min(max(0.14, 4.5 * sigma), 0.4)

    # Scan for a sustained upward departure from the local baseline. The
    # trigger compares against the upper part of the baseline window so
    # recurring operating levels do not count as a departure. A candidate
    # that is neither confirmed nor a tail case is a temporary effect:
    # skip past it and keep scanning.
    j = None
    pre_med = None
    onset = None
    P = None
    ps = None
    i = 3
    while i < len(C) - 1:
        pre = s[max(0, i - 40):i]
        if len(pre) < 4:
            i += 1
            continue
        pm = med(pre)
        pre_hi = sorted(pre)[int(0.7 * (len(pre) - 1))]
        post = s[i:i + 40]
        if len(post) < 2:
            break
        head = post[:max(2, min(len(post), 12))]
        if not (s[i] - pre_hi > thr and med(head) - pre_hi > thr * 0.75
                and sum(1 for x in post[:6] if x > pre_hi + thr * 0.5) >= 2):
            i += 1
            continue

        # Refine the onset index on the smoothed series, then place the
        # onset midway between the bracketing active readings.
        jj = i
        while jj > 0 and s[jj - 1] > pm + thr * 0.65:
            jj -= 1
        prev_t = None
        for a in A:
            if a[0] < ct[jj]:
                prev_t = a[0]
            else:
                break
        on = (prev_t + ct[jj]) / 2.0 if prev_t is not None else ct[jj]
        pre_span = ct[jj - 1] - ct[0] if jj > 0 else 0.0
        confirmed = (len(C) - jj >= 7 and ct[-1] - on >= 14.0
                     and jj >= 6 and pre_span >= 10.0)
        if confirmed:
            j = jj
            pre_med = pm
            onset = on
            P = C[j:]
            ps = s[j:]
            break
        elevated = [k for k in range(jj, len(C))
                    if s[k] > pm + thr * 0.6]
        if 2 <= len(elevated) <= 5:
            fe_t = ct[elevated[0]]
            lp = None
            for a in A:
                if a[0] < fe_t:
                    lp = a[0]
                else:
                    break
            if lp is not None and A[-1][0] - (lp + fe_t) / 2.0 < 7.0:
                return "insufficient_data", None
        # Temporary effect: move past this elevation and keep scanning.
        i = jj + 1
        while i < len(C) - 1 and s[i] > pm + thr * 0.5:
            i += 1
    if j is None:
        return "no_change", None

    k = max(3, len(ps) // 4)
    end_med = med(ps[-k:])
    if len(ps) >= 5:
        peak = max(med(ps[i:i + 5]) for i in range(len(ps) - 4))
    else:
        peak = max(ps)

    # A spike peaks well above the baseline and mostly recovers by the end.
    if peak - pre_med > thr and (peak - end_med) >= 0.5 * (peak - pre_med) \
            and (end_med - pre_med) < 0.55 * (peak - pre_med):
        return "spike_recovery", onset
    if end_med - pre_med <= thr:
        if peak - pre_med > thr:
            return "spike_recovery", onset
        return "no_change", None

    # Sustained rise keeps climbing through the second half; a step levels off.
    m = len(ps)
    t1 = med(ps[:max(3, m // 3)])
    t3 = med(ps[-max(3, m // 3):])
    half = ps[m // 2:]
    h1 = med(half[:max(3, len(half) // 3)])
    h3 = med(half[-max(3, len(half) // 3):])
    if (t3 - t1) > max(0.22, thr) and (h3 - h1) > max(0.1, 0.6 * thr):
        return "sustained_rise", onset
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": round(onset, 4) if onset is not None else None}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
