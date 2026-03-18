#!/usr/bin/env python3
"""
Analyze spec sensitivity experiment results to find patterns in task characteristics
that predict the coordination gap between single-agent and split-agent performance.

Computes:
1. Number of methods (group_a + group_b) per task
2. Gap at each level (single - split)
3. Whether Split ever beats Single
4. Correlation between num_methods and gap
5. Task categories: easy/hard/always-fails coordination
6. Cross-model consistency (Sonnet vs Haiku)
"""

import json
import math
import os
from pathlib import Path


DATA_DIR = Path("/Users/cchac/Workspace/01_Me/Research/semantic-contracts-code-agents/data")
SONNET_DIR = DATA_DIR / "sensitivity_results_sonnet"
HAIKU_DIR = DATA_DIR / "sensitivity_results_haiku"
LEVELS = ["L0", "L1", "L2", "L3"]


# ---------------------------------------------------------------------------
# Statistics helpers (no scipy required)
# ---------------------------------------------------------------------------

def _mean(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _std(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return None
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _rank(vals):
    """Return rank array (1-based, average ties)."""
    sorted_with_idx = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(sorted_with_idx):
        j = i
        # Find extent of tie
        while j + 1 < len(sorted_with_idx) and sorted_with_idx[j + 1][1] == sorted_with_idx[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1  # 1-based
        for k in range(i, j + 1):
            ranks[sorted_with_idx[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs, ys):
    """Pearson correlation and approximate p-value (t-distribution)."""
    n = len(xs)
    if n < 3:
        return None, None
    mx, my = _mean(xs), _mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None, None
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)
    # t-statistic for H0: r=0
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt(n - 2) / math.sqrt(1 - r * r)
    # Approximate p-value using normal approximation (good for n>30)
    # For small n use a rough bound
    import math as _m
    # Two-tailed p-value approximation via Student-t CDF approximation
    # Use the formula: p ≈ 2 * Pr(T > |t|) with df = n-2
    # Rough approximation using regularized incomplete beta function via series
    def _betainc_approx(a, b, x):
        """Approximate regularized incomplete beta I_x(a,b) via continued fraction."""
        # Only valid for x < (a+1)/(a+b+2)
        if x < 0 or x > 1:
            return 0.0
        if x == 0:
            return 0.0
        if x == 1:
            return 1.0
        lbeta = _m.lgamma(a) + _m.lgamma(b) - _m.lgamma(a + b)
        front = _m.exp(_m.log(x) * a + _m.log(1 - x) * b - lbeta) / a
        # Lentz continued fraction
        MAXIT = 200
        EPS = 3e-7
        FPMIN = 1e-30
        qab = a + b
        qap = a + 1
        qam = a - 1
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m2 in range(1, MAXIT + 1):
            m = m2 // 2
            if m2 % 2 == 1:
                aa = (m + 1 - (m2 + 1) // 2) * (-qab + m2 - 1) * x / (qam + 2 * m)
                # Simpler: skip CF and use normal approx below
                break
            h *= d
            if abs(h - 1) < EPS:
                break
        return front * h  # rough, fallback to normal

    # Use normal approximation for p-value since n >= 3
    # Fisher z transform: z = atanh(r), se = 1/sqrt(n-3)
    if n > 3:
        z = 0.5 * math.log((1 + r) / (1 - r)) if abs(r) < 1 else r * 1e9
        se = 1.0 / math.sqrt(n - 3)
        z_stat = z / se
        # Normal CDF approximation (Abramowitz & Stegun)
        def _norm_cdf(z):
            if z < 0:
                return 1 - _norm_cdf(-z)
            t2 = 1 / (1 + 0.2316419 * z)
            poly = t2 * (0.319381530 + t2 * (-0.356563782 + t2 * (1.781477937
                   + t2 * (-1.821255978 + t2 * 1.330274429))))
            return 1 - (1 / math.sqrt(2 * math.pi)) * math.exp(-z * z / 2) * poly
        p = 2 * (1 - _norm_cdf(abs(z_stat)))
    else:
        # For n=3, df=1, rough
        p = 2 / math.pi * math.atan(1 / abs(t)) if t != 0 else 1.0
    return r, p


def spearman_r(xs, ys):
    """Spearman rank correlation."""
    n = len(xs)
    if n < 3:
        return None, None
    rx = _rank(xs)
    ry = _rank(ys)
    return pearson_r(rx, ry)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(results_dir: Path) -> dict:
    results = {}
    for fpath in sorted(results_dir.glob("ClassEval_*.json")):
        task_id = fpath.stem
        with open(fpath) as f:
            results[task_id] = json.load(f)
    return results


# ---------------------------------------------------------------------------
# Per-task analysis
# ---------------------------------------------------------------------------

def analyze_task(result: dict) -> dict:
    task_id = result["task_id"]
    class_name = result.get("class_name", "Unknown")
    num_methods = len(result.get("group_a", [])) + len(result.get("group_b", []))

    gaps = {}
    pass_rates = {}
    for level in LEVELS:
        ld = result.get("levels", {}).get(level, {})
        s = ld.get("single", {}).get("pass_rate")
        sp = ld.get("split", {}).get("pass_rate")
        gaps[level] = (s - sp) if (s is not None and sp is not None) else None
        pass_rates[level] = {"single": s, "split": sp}

    # Split ever beats single?
    split_beats = any(
        pass_rates[lv]["split"] is not None and pass_rates[lv]["single"] is not None
        and pass_rates[lv]["split"] > pass_rates[lv]["single"]
        for lv in LEVELS
    )

    # Category based on L0 gap
    all_splits = [pass_rates[lv]["split"] for lv in LEVELS if pass_rates[lv]["split"] is not None]
    always_fails = all_splits and all(v < 0.10 for v in all_splits)

    l0_gap = gaps.get("L0")
    if always_fails:
        category = "always_fails"
    elif l0_gap is not None and l0_gap < 0.10:
        category = "easy"
    elif l0_gap is not None and l0_gap > 0.50:
        category = "hard"
    else:
        category = "moderate"

    return {
        "task_id": task_id,
        "class_name": class_name,
        "num_methods": num_methods,
        "gaps": gaps,
        "pass_rates": pass_rates,
        "split_beats_single": split_beats,
        "category": category,
    }


def analyze_all(results: dict) -> dict:
    return {tid: analyze_task(r) for tid, r in results.items()}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def fmt(v):
    if v is None:
        return "  N/A "
    return f"{v:+.3f}"


def report_model(tasks: dict, model_name: str):
    print(f"\n{'='*70}")
    print(f"  MODEL: {model_name.upper()}  ({len(tasks)} tasks)")
    print(f"{'='*70}")

    method_counts = [d["num_methods"] for d in tasks.values()]
    print(f"\n  Method count: min={min(method_counts)}, max={max(method_counts)}, "
          f"mean={_mean(method_counts):.2f}, std={_std(method_counts):.2f}")

    # --- Correlation: num_methods vs gap ---
    print("\n  Correlation: num_methods vs coordination gap")
    print(f"  {'Level':<6} {'n':>4} {'Pearson r':>10} {'p':>8} {'Spearman rho':>13} {'p':>8} {'mean gap':>10} {'std gap':>9}")
    for level in LEVELS:
        xs, ys = [], []
        for d in tasks.values():
            g = d["gaps"].get(level)
            if g is not None:
                xs.append(d["num_methods"])
                ys.append(g)
        if len(xs) < 3:
            print(f"  {level:<6} {len(xs):>4}  (insufficient data)")
            continue
        pr, pp = pearson_r(xs, ys)
        sr, sp = spearman_r(xs, ys)
        pr_s = f"{pr:.3f}" if pr is not None else "  N/A"
        pp_s = f"{pp:.3f}" if pp is not None else "  N/A"
        sr_s = f"{sr:.3f}" if sr is not None else "  N/A"
        sp_s = f"{sp:.3f}" if sp is not None else "  N/A"
        print(f"  {level:<6} {len(xs):>4} {pr_s:>10} {pp_s:>8} {sr_s:>13} {sp_s:>8} "
              f"{_mean(ys):>10.3f} {_std(ys):>9.3f}")

    # --- Breakdown by method count bucket ---
    print("\n  Breakdown by method count bucket:")
    buckets = [("2-3 methods", 2, 3), ("4-5 methods", 4, 5), ("6+ methods", 6, 99)]
    for bname, lo, hi in buckets:
        bt = [d for d in tasks.values() if lo <= d["num_methods"] <= hi]
        if not bt:
            continue
        print(f"\n    {bname} (n={len(bt)}):")
        print(f"    {'Level':<6} {'mean_gap':>9} {'mean_single':>12} {'mean_split':>11} {'n':>4}")
        for level in LEVELS:
            ggs = [d["gaps"][level] for d in bt if d["gaps"].get(level) is not None]
            sns = [d["pass_rates"][level]["single"] for d in bt if d["pass_rates"][level]["single"] is not None]
            sps = [d["pass_rates"][level]["split"] for d in bt if d["pass_rates"][level]["split"] is not None]
            if not ggs:
                continue
            print(f"    {level:<6} {_mean(ggs):>9.3f} {_mean(sns):>12.3f} {_mean(sps):>11.3f} {len(ggs):>4}")

    # --- Categories ---
    print("\n  Task categories (based on L0 gap):")
    cats = {}
    for d in tasks.values():
        cats.setdefault(d["category"], []).append(d)

    for cat in ["easy", "hard", "always_fails", "moderate"]:
        tlist = cats.get(cat, [])
        if not tlist:
            continue
        task_ids = sorted(t["task_id"] for t in tlist)
        mnums = [t["num_methods"] for t in tlist]
        l0g = [t["gaps"].get("L0") for t in tlist if t["gaps"].get("L0") is not None]
        l0sn = [t["pass_rates"]["L0"]["single"] for t in tlist if t["pass_rates"]["L0"]["single"] is not None]
        l0sp = [t["pass_rates"]["L0"]["split"] for t in tlist if t["pass_rates"]["L0"]["split"] is not None]
        print(f"\n    {cat.upper()} (n={len(tlist)}, methods {min(mnums)}-{max(mnums)}):")
        print(f"      L0: mean_gap={_mean(l0g):.3f if l0g else 'N/A'}, "
              f"mean_single={_mean(l0sn):.3f if l0sn else 'N/A'}, "
              f"mean_split={_mean(l0sp):.3f if l0sp else 'N/A'}")
        print(f"      Tasks: {', '.join(task_ids)}")

    # --- Split beats single ---
    beats = [d for d in tasks.values() if d["split_beats_single"]]
    print(f"\n  Split beats single at any level: {len(beats)}/{len(tasks)} tasks")
    for d in sorted(beats, key=lambda x: x["task_id"]):
        for lv in LEVELS:
            s = d["pass_rates"][lv]["single"]
            sp = d["pass_rates"][lv]["split"]
            if s is not None and sp is not None and sp > s:
                print(f"    {d['task_id']} ({d['class_name']}): {d['num_methods']} methods "
                      f"| {lv}: single={s:.3f}, split={sp:.3f} (Δ={sp-s:+.3f})")


def cross_model_report(sonnet: dict, haiku: dict):
    print(f"\n{'='*70}")
    print("  CROSS-MODEL ANALYSIS")
    print(f"{'='*70}")

    common = sorted(set(sonnet.keys()) & set(haiku.keys()))
    sonnet_only = sorted(set(sonnet.keys()) - set(haiku.keys()))
    haiku_only = sorted(set(haiku.keys()) - set(sonnet.keys()))

    print(f"\n  Common tasks: {len(common)}")
    print(f"  Sonnet-only:  {len(sonnet_only)}  — {', '.join(sonnet_only)}")
    print(f"  Haiku-only:   {len(haiku_only)}  — {', '.join(haiku_only)}")

    # Category agreement
    agree = {"both_easy": [], "both_hard": [], "both_fails": [], "both_moderate": [], "disagree": []}
    for tid in common:
        sc = sonnet[tid]["category"]
        hc = haiku[tid]["category"]
        if sc == hc:
            key = {"easy": "both_easy", "hard": "both_hard",
                   "always_fails": "both_fails", "moderate": "both_moderate"}[sc]
            agree[key].append(tid)
        else:
            agree["disagree"].append((tid, sc, hc))

    total = len(common)
    n_agree = total - len(agree["disagree"])
    print(f"\n  Category agreement rate: {n_agree}/{total} = {n_agree/total:.1%}")

    for key, label in [("both_easy", "BOTH EASY"), ("both_hard", "BOTH HARD"),
                        ("both_fails", "BOTH ALWAYS_FAILS"), ("both_moderate", "BOTH MODERATE")]:
        tlist = agree[key]
        if not tlist:
            print(f"\n  {label}: 0")
            continue
        print(f"\n  {label}: {len(tlist)}")
        for tid in sorted(tlist):
            s = sonnet[tid]
            h = haiku[tid]
            sg = s["gaps"].get("L0")
            hg = h["gaps"].get("L0")
            print(f"    {tid} ({s['class_name']}): {s['num_methods']} methods "
                  f"| L0 gap: S={sg:.3f if sg is not None else 'N/A'}, "
                  f"H={hg:.3f if hg is not None else 'N/A'}")

    print(f"\n  DISAGREEMENTS: {len(agree['disagree'])}")
    for tid, sc, hc in agree["disagree"]:
        s = sonnet[tid]
        h = haiku[tid]
        sg = s["gaps"].get("L0")
        hg = h["gaps"].get("L0")
        print(f"    {tid} ({s['class_name']}): {s['num_methods']} methods "
              f"| sonnet={sc}, haiku={hc} "
              f"| L0 gap: S={sg:.3f if sg is not None else 'N/A'}, "
              f"H={hg:.3f if hg is not None else 'N/A'}")

    # Per-level cross-model correlation
    print("\n  Cross-model L0 gap correlation:")
    xs = [sonnet[t]["gaps"]["L0"] for t in common if sonnet[t]["gaps"]["L0"] is not None and haiku[t]["gaps"].get("L0") is not None]
    ys = [haiku[t]["gaps"]["L0"] for t in common if sonnet[t]["gaps"]["L0"] is not None and haiku[t]["gaps"].get("L0") is not None]
    if xs:
        pr, pp = pearson_r(xs, ys)
        sr, sp = spearman_r(xs, ys)
        print(f"  L0: Pearson r={pr:.3f} (p={pp:.3f}), Spearman rho={sr:.3f} (p={sp:.3f}) [n={len(xs)}]")
        print(f"  Sonnet mean L0 gap: {_mean(xs):.3f}, Haiku mean L0 gap: {_mean(ys):.3f}")

    print("\n  Per-level cross-model gap correlations:")
    for level in LEVELS:
        xs2, ys2 = [], []
        for tid in common:
            sg = sonnet[tid]["gaps"].get(level)
            hg = haiku[tid]["gaps"].get(level)
            if sg is not None and hg is not None:
                xs2.append(sg)
                ys2.append(hg)
        if len(xs2) < 3:
            continue
        pr, pp = pearson_r(xs2, ys2)
        sr, sp = spearman_r(xs2, ys2)
        print(f"  {level}: Pearson r={pr:.3f} (p={pp:.3f}), Spearman rho={sr:.3f} (p={sp:.3f}) [n={len(xs2)}]")

    # Consistently hard (L0 gap >= 30pp in both models)
    HARD_THRESH = 0.30
    EASY_THRESH = 0.10

    hard_both = []
    for tid in common:
        sg = sonnet[tid]["gaps"].get("L0")
        hg = haiku[tid]["gaps"].get("L0")
        if sg is not None and hg is not None and sg >= HARD_THRESH and hg >= HARD_THRESH:
            hard_both.append((tid, sg, hg, sonnet[tid]["num_methods"], sonnet[tid]["class_name"]))
    hard_both.sort(key=lambda x: -(x[1] + x[2]))

    easy_both = []
    for tid in common:
        sg = sonnet[tid]["gaps"].get("L0")
        hg = haiku[tid]["gaps"].get("L0")
        if sg is not None and hg is not None and sg < EASY_THRESH and hg < EASY_THRESH:
            easy_both.append((tid, sg, hg, sonnet[tid]["num_methods"], sonnet[tid]["class_name"]))
    easy_both.sort(key=lambda x: x[1])

    print(f"\n  Consistently HARD (L0 gap >= {HARD_THRESH:.0%} in both): {len(hard_both)}")
    for tid, sg, hg, nm, cn in hard_both:
        print(f"    {tid} ({cn}): {nm} methods | S={sg:.3f}, H={hg:.3f}")

    print(f"\n  Consistently EASY (L0 gap < {EASY_THRESH:.0%} in both): {len(easy_both)}")
    for tid, sg, hg, nm, cn in easy_both:
        print(f"    {tid} ({cn}): {nm} methods | S={sg:.3f}, H={hg:.3f}")

    return hard_both, easy_both


def summary_table(sonnet: dict, haiku: dict):
    common = sorted(set(sonnet.keys()) & set(haiku.keys()))
    rows = []
    for tid in common:
        s = sonnet[tid]
        h = haiku[tid]
        rows.append({
            "tid": tid, "nm": s["num_methods"], "cn": s["class_name"],
            "s_l0g": s["gaps"].get("L0"), "h_l0g": h["gaps"].get("L0"),
            "s_l0sn": s["pass_rates"]["L0"]["single"], "s_l0sp": s["pass_rates"]["L0"]["split"],
            "h_l0sn": h["pass_rates"]["L0"]["single"], "h_l0sp": h["pass_rates"]["L0"]["split"],
            "s_cat": s["category"], "h_cat": h["category"],
        })
    rows.sort(key=lambda r: -(r["s_l0g"] if r["s_l0g"] is not None else -99))

    print(f"\n{'='*70}")
    print("  SUMMARY TABLE (sorted by Sonnet L0 gap, descending)")
    print(f"{'='*70}")
    hdr = f"  {'Task':<18} {'M':>2} {'S-L0g':>6} {'S-sng':>6} {'S-spl':>6} {'H-L0g':>6} {'H-sng':>6} {'H-spl':>6}  S-cat        H-cat"
    print(hdr)
    print("  " + "-" * 88)
    for r in rows:
        sg = f"{r['s_l0g']:.3f}" if r['s_l0g'] is not None else " N/A "
        hg = f"{r['h_l0g']:.3f}" if r['h_l0g'] is not None else " N/A "
        ssn = f"{r['s_l0sn']:.3f}" if r['s_l0sn'] is not None else " N/A "
        ssp = f"{r['s_l0sp']:.3f}" if r['s_l0sp'] is not None else " N/A "
        hsn = f"{r['h_l0sn']:.3f}" if r['h_l0sn'] is not None else " N/A "
        hsp = f"{r['h_l0sp']:.3f}" if r['h_l0sp'] is not None else " N/A "
        print(f"  {r['tid']:<18} {r['nm']:>2} {sg:>6} {ssn:>6} {ssp:>6} {hg:>6} {hsn:>6} {hsp:>6}  {r['s_cat']:<12} {r['h_cat']:<12}")


def main():
    print("Loading data...")
    sonnet_results = load_results(SONNET_DIR)
    haiku_results = load_results(HAIKU_DIR)
    print(f"  Sonnet: {len(sonnet_results)} tasks | Haiku: {len(haiku_results)} tasks")

    sonnet_tasks = analyze_all(sonnet_results)
    haiku_tasks = analyze_all(haiku_results)

    report_model(sonnet_tasks, "Sonnet")
    report_model(haiku_tasks, "Haiku")

    hard_both, easy_both = cross_model_report(sonnet_tasks, haiku_tasks)
    summary_table(sonnet_tasks, haiku_tasks)

    # Final compact summary
    common = set(sonnet_tasks.keys()) & set(haiku_tasks.keys())
    print(f"\n{'='*70}")
    print("  KEY FINDINGS")
    print(f"{'='*70}")
    print(f"  Sonnet tasks: {len(sonnet_tasks)}, Haiku tasks: {len(haiku_tasks)}, Common: {len(common)}")
    print(f"  Consistently hard (>=30pp L0 gap both models): {len(hard_both)}")
    print(f"  Consistently easy  (<10pp  L0 gap both models): {len(easy_both)}")

    # Sonnet L0 correlation summary
    xs = [d["num_methods"] for d in sonnet_tasks.values() if d["gaps"].get("L0") is not None]
    ys = [d["gaps"]["L0"] for d in sonnet_tasks.values() if d["gaps"].get("L0") is not None]
    pr, pp = pearson_r(xs, ys)
    sr, sp = spearman_r(xs, ys)
    print(f"\n  Sonnet: num_methods vs L0 gap: Pearson r={pr:.3f} (p={pp:.3f}), "
          f"Spearman rho={sr:.3f} (p={sp:.3f}) [n={len(xs)}]")

    xs = [d["num_methods"] for d in haiku_tasks.values() if d["gaps"].get("L0") is not None]
    ys = [d["gaps"]["L0"] for d in haiku_tasks.values() if d["gaps"].get("L0") is not None]
    pr, pp = pearson_r(xs, ys)
    sr, sp = spearman_r(xs, ys)
    print(f"  Haiku:  num_methods vs L0 gap: Pearson r={pr:.3f} (p={pp:.3f}), "
          f"Spearman rho={sr:.3f} (p={sp:.3f}) [n={len(xs)}]")


if __name__ == "__main__":
    main()
