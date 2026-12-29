import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from common import RESULTS, ROOT

OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)

DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
BASE = [
    "random", "conf", "entropy", "margin", "clipfilter",
    "ccs", "mtg", "moderate", "typiclust", "probcover", "herding", "kmeans",
    "actgen", "tada", "libags", "badge",
]
ALL17 = BASE + ["mtg_k"]

GROUPS = [
    (None, [("Random", "random")]),
    (
        "Score and uncertainty",
        [
            ("Classifier confidence", "conf"),
            ("Entropy", "entropy"),
            ("Margin~\\citep{scheffer2001margin}", "margin"),
            ("CLIP ranking~\\citep{radford2021clip}", "clipfilter"),
        ],
    ),
    (
        "Diversity and coverage",
        [
            ("CCS~\\citep{zheng2023ccs}", "ccs"),
            ("$k$-centre~\\citep{sener2018coreset}", "mtg"),
            ("Moderate-DS~\\citep{xia2023moderate}", "moderate"),
            ("TypiClust~\\citep{hacohen2022typiclust}", "typiclust"),
            ("ProbCover~\\citep{yehuda2022probcover}", "probcover"),
            ("Herding~\\citep{welling2009herding}", "herding"),
            ("$k$-means prototypes", "kmeans"),
        ],
    ),
    (
        "Hybrid and adapted generation",
        [
            ("ActGen (adapted)~\\citep{huang2024actgen}", "actgen"),
            ("TADA (adapted)~\\citep{nguyen2025tada}", "tada"),
            ("LiBaGS (adapted)~\\citep{moturu2026libags}", "libags"),
            ("BADGE~\\citep{ash2020badge}", "badge"),
        ],
    ),
]


def q2(v):
    return str(Decimal(str(round(float(v), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def q1(v):
    return str(Decimal(str(round(float(v), 10))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def fmt_val(v, vals, rank=False, star=False):
    fn = q1 if rank else q2
    disp = Decimal(fn(v))
    levels = sorted({Decimal(fn(x)) for x in vals}, reverse=not rank)
    s = str(disp)
    if disp == levels[0]:
        s = f"\\textbf{{{s}}}"
    elif len(levels) > 1 and disp == levels[1]:
        s = f"\\underline{{{s}}}"
    if star:
        s += "\\rlap{$^{*}$}"
    return s


def fmt_paren_delta(v):
    d = Decimal(q2(v))
    if d < 0:
        return f"($-${abs(d):.2f})"
    return f"(+{d:.2f})"


def fmt_signed(v, star=False, zero_sign=False):
    d = Decimal(q2(v))
    if d == 0 and not zero_sign:
        s = "$0.00$"
    elif d < 0:
        s = f"$-{abs(d):.2f}$"
    else:
        s = f"$+{d:.2f}$"
    if star:
        s += "\\rlap{$^{*}$}"
    return s


def holm_p(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    out = np.empty_like(adj)
    out[order] = adj
    return out


WRITTEN = []


def dedup_rows(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required results file: {path}")
    raw = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = {}
    for r in raw:
        seen[(r["method"], r["seed"], r.get("pool", 0), r["budget"])] = r
    return pd.DataFrame(list(seen.values()))


def valid_numeric(series):
    if not series.notna().all():
        return False
    try:
        arr = series.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(arr).all())


def assert_complete_grid(df, path, methods, n_seeds=20, pools=(0, 1), budgets=None):
    exp_seeds = set(range(n_seeds))
    for m in methods:
        sub = df[df.method == m]
        if m == "erm":
            if set(sub.seed.unique()) != exp_seeds or len(sub) != n_seeds or not valid_numeric(sub.acc):
                raise ValueError(f"Incomplete or invalid 'erm' records in {path}: got {len(sub)}, expected {n_seeds}")
        elif m in ("all", "libags_knee"):
            exp_n = n_seeds * len(pools)
            ok_extra = True if m != "libags_knee" else ("n_sel" in sub.columns and valid_numeric(sub.n_sel))
            if (
                set(sub.seed.unique()) != exp_seeds
                or set(sub.pool.unique()) != set(pools)
                or len(sub) != exp_n
                or not valid_numeric(sub.acc)
                or not ok_extra
            ):
                raise ValueError(f"Incomplete or invalid '{m}' records in {path}: got {len(sub)}, expected {exp_n}")
        else:
            exp_n = n_seeds * len(pools) * len(budgets)
            if (
                set(sub.seed.unique()) != exp_seeds
                or set(sub.pool.unique()) != set(pools)
                or set(sub.budget.unique()) != set(budgets)
                or len(sub) != exp_n
                or not valid_numeric(sub.acc)
            ):
                raise ValueError(f"Incomplete or invalid '{m}' records in {path}: got {len(sub)}, expected {exp_n}")


def load_regime(tag):
    per_seed = {d: {} for d in DS}
    erm = {}
    full = {}
    by_budget = {d: {} for d in DS}
    for d in DS:
        path = RESULTS / d / f"{tag}_test.jsonl"
        df = dedup_rows(path)
        budgets = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
        assert_complete_grid(df, path, ALL17 + ["mtg_r", "erm", "all"], n_seeds=20, pools=(0, 1), budgets=budgets)
        erm[d] = float(df[df.method == "erm"].acc.mean() * 100.0)
        full[d] = float(df[df.method == "all"].acc.mean() * 100.0)
        sub = df[df.method.isin(ALL17 + ["mtg_r"])]
        for m, g in sub.groupby("method"):
            per_seed[d][m] = g.groupby("seed").acc.mean().sort_index().to_numpy() * 100.0
            by_budget[d][m] = g.groupby("budget").acc.mean().sort_index().to_dict()
    return per_seed, erm, full, by_budget


def build_main_table(tag, out_name):
    per_seed, erm, full, _ = load_regime(tag)
    means = {m: {d: float(per_seed[d][m].mean()) for d in DS} for m in ALL17}
    mean6 = {m: float(np.mean([means[m][d] for d in DS])) for m in ALL17}
    ranks = {}
    for d in DS:
        arr = np.array([means[m][d] for m in ALL17])
        order = stats.rankdata(-arr, method="average")
        for m, rk in zip(ALL17, order):
            ranks.setdefault(m, []).append(float(rk))
    avg_rank = {m: float(np.mean(ranks[m])) for m in ALL17}

    stars = {}
    for d in DS:
        pvals = []
        diffs = []
        for b in BASE:
            diff = per_seed[d]["mtg_k"] - per_seed[d][b]
            diffs.append(diff.mean())
            pvals.append(stats.ttest_1samp(diff, 0.0).pvalue)
        adj = holm_p(pvals)
        stars[d] = all((df > 0 and ap < 0.05) for df, ap in zip(diffs, adj))

    lines = []
    erm_m = float(np.mean([erm[d] for d in DS]))
    lines.append("Real images only & " + " & ".join(q2(erm[d]) for d in DS) + f" & {q2(erm_m)} & & -- \\\\")
    lines.append("\\midrule")
    for gtitle, items in GROUPS:
        if gtitle is not None:
            lines.append("\\addlinespace[2pt]")
            lines.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{gtitle}}}}} \\\\")
        for label, key in items:
            if tag != "syn5_p0":
                label = label.split("~")[0]
            pref = "\\quad " if gtitle is not None else ""
            cells = [fmt_val(means[key][d], [means[m][d] for m in ALL17]) for d in DS]
            mcell = fmt_val(mean6[key], [mean6[m] for m in ALL17])
            dcell = "" if key == "random" else fmt_paren_delta(mean6[key] - mean6["random"])
            rcell = fmt_val(avg_rank[key], [avg_rank[m] for m in ALL17], rank=True)
            mid_d = f" {dcell} &" if dcell else " &"
            lines.append(f"{pref}{label} & " + " & ".join(cells) + f" & {mcell} &{mid_d} {rcell} \\\\")
    lines.append("\\midrule")
    mtg_cells = [fmt_val(means["mtg_k"][d], [means[m][d] for m in ALL17], star=(stars[d] and tag == "syn5_p0")) for d in DS]
    mtg_m = fmt_val(mean6["mtg_k"], [mean6[m] for m in ALL17])
    mtg_d = fmt_paren_delta(mean6["mtg_k"] - mean6["random"])
    mtg_r = fmt_val(avg_rank["mtg_k"], [avg_rank[m] for m in ALL17], rank=True)
    lines.append("\\textbf{Map-the-Gap (MtG)} & " + " & ".join(mtg_cells) + f" & {mtg_m} & {mtg_d} & {mtg_r} \\\\")
    lines.append("\\midrule")
    full_m = float(np.mean([full[d] for d in DS]))
    lines.append("\\emph{All edits + real images} & " + " & ".join(q2(full[d]) for d in DS) + f" & {q2(full_m)} & & -- \\\\")
    (OUT / out_name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    WRITTEN.append(OUT / out_name)


def build_abl_table():
    ps5, _, _, _ = load_regime("syn5_p0")
    psd, _, _, _ = load_regime("syn_p0")

    def load_abl(tag, req_methods):
        out = {d: {} for d in DS}
        for d in DS:
            p = RESULTS / d / f"{tag}_test.jsonl"
            df = dedup_rows(p)
            budgets = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
            assert_complete_grid(df, p, req_methods, n_seeds=20, pools=(0, 1), budgets=budgets)
            for m, g in df.groupby("method"):
                out[d][m] = g.groupby("seed").acc.mean().sort_index().to_numpy() * 100.0
        return out

    abl5 = load_abl("synabl5", ["kmed_nogap", "kmed_notrim"])
    abld = load_abl("synabl", ["kmed_nogap", "kmed_notrim", "kmed_r", "kmed_c05", "kmed_c20"])

    role_paired = {}
    role_csv = RESULTS / "roles_and_overlap/summary/paired.csv"
    if not role_csv.exists():
        raise FileNotFoundError(f"Missing required role-control summary for Table 2A: {role_csv}")
    rdf = pd.read_csv(role_csv)
    for _, r in rdf[rdf.first_method == "fixed"].iterrows():
        vals_r = [float(r["diff_pp"]), float(r["lower"]), float(r["upper"])]
        if not np.isfinite(vals_r).all():
            raise ValueError(f"Non-finite values in {role_csv}")
        role_paired[(r["dataset"], r["second_method"])] = (vals_r[0], vals_r[1] > 0 or vals_r[2] < 0)
    for d_chk in DS:
        for sec_chk in ("reference", "balanced"):
            if (d_chk, sec_chk) not in role_paired:
                raise ValueError(f"Missing ({d_chk}, {sec_chk}) in {role_csv}")

    def row_from_arrays(label, base_ps, var_dict, key):
        diffs = []
        cells = []
        for d in DS:
            delta = base_ps[d]["mtg_k"] - var_dict[d][key]
            mu = float(delta.mean())
            lo, hi = stats.t.interval(0.95, len(delta) - 1, loc=mu, scale=stats.sem(delta))
            star = bool(lo > 0 or hi < 0)
            diffs.append(mu)
            cells.append(fmt_signed(mu, star=star))
        cells.append(fmt_signed(float(np.mean(diffs))))
        return f"\\quad {label} & " + " & ".join(cells) + " \\\\"

    def row_from_role(label, second):
        diffs = []
        cells = []
        for d in DS:
            mu, star = role_paired[(d, second)]
            diffs.append(mu)
            cells.append(fmt_signed(mu, star=star))
        cells.append(fmt_signed(float(np.mean(diffs))))
        return f"\\quad {label} & " + " & ".join(cells) + " \\\\"

    lines = [
        "\\multicolumn{8}{@{}l}{\\emph{A. Five real images per class (real-image roles and core components)}} \\\\",
        row_from_arrays("Greedy $k$-median without fixed real centres (same PCA and CLIP filter)", ps5, abl5, "kmed_nogap"),
    ]
    if role_paired:
        lines.append(row_from_role("Cover $G_c\\cup R_c$ (equal weight per image)$^\\dagger$", "reference"))
        lines.append(row_from_role("Cover $G_c\\cup R_c$ (equal weight per set)$^\\dagger$", "balanced"))
    lines.extend([
        row_from_arrays("No CLIP filter (fixed real centres retained)", ps5, abl5, "kmed_notrim"),
        row_from_arrays("Farthest-first, no filter ($k$-centre)", ps5, ps5, "mtg"),
        "\\midrule",
        "\\multicolumn{8}{@{}l}{\\emph{B. Default real images (gate sensitivity and objective ablations)}} \\\\",
        row_from_arrays("Greedy $k$-median without fixed real centres (same PCA and CLIP filter)", psd, abld, "kmed_nogap"),
        row_from_arrays("No CLIP filter (fixed real centres retained)", psd, abld, "kmed_notrim"),
        row_from_arrays("Exclude 5\\% (instead of 10\\%)", psd, abld, "kmed_c05"),
        row_from_arrays("Exclude 20\\% (instead of 10\\%)", psd, abld, "kmed_c20"),
        row_from_arrays("CLIP + density filters", psd, abld, "kmed_r"),
        row_from_arrays("Farthest-first, two filters (MtG-max)", psd, psd, "mtg_r"),
        row_from_arrays("Farthest-first, no filter ($k$-centre)", psd, psd, "mtg"),
    ])
    (OUT / "prl_abl.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    WRITTEN.append(OUT / "prl_abl.tex")


def build_air_table():
    rep = RESULTS / "aircraft/report"
    if not (rep / "means.csv").exists() or not (rep / "contrasts.csv").exists():
        raise FileNotFoundError(f"Missing aircraft report CSVs in {rep}")
    means_rows = {r["method"]: r for r in csv.DictReader((rep / "means.csv").read_text(encoding="utf-8").splitlines())}
    con_rows = {r["baseline"]: r for r in csv.DictReader((rep / "contrasts.csv").read_text(encoding="utf-8").splitlines())}
    order = [
        ("random", "Random"),
        ("kmeans10_gate", "Filtered $k$-means (10 starts)"),
        ("kmeans10", "$k$-means (10 starts)"),
        ("herding_gate", "Filtered Herding~\\citep{welling2009herding}"),
        ("no_real", "Greedy $k$-median without fixed real centres (same PCA and CLIP filter)"),
        ("mtg", "\\textbf{Map-the-Gap (MtG)}"),
    ]
    cols = ["B2", "B5", "B10", "B25", "small_pct"]
    for k, _ in order:
        if k not in means_rows:
            raise ValueError(f"Missing aircraft method '{k}' in means.csv")
        for c in cols:
            if not np.isfinite(float(means_rows[k][c])):
                raise ValueError(f"Non-finite aircraft mean for ({k}, {c})")
        if k != "mtg":
            if k not in con_rows:
                raise ValueError(f"Missing aircraft baseline '{k}' in contrasts.csv")
            for c_con in ("mtg_pp", "t_low", "t_high", "p_holm5"):
                v_con = float(con_rows[k][c_con])
                if not np.isfinite(v_con) or (c_con == "p_holm5" and not (0.0 <= v_con <= 1.0)):
                    raise ValueError(f"Invalid aircraft contrast statistic ({k}, {c_con})={v_con}")
    col_vals = {c: [float(means_rows[k][c]) for k, _ in order] for c in cols}
    lines = []
    for k, label in order:
        if k == "mtg":
            lines.append("\\midrule")
        c_cells = [fmt_val(float(means_rows[k][c]), col_vals[c]) for c in cols]
        if k == "mtg":
            tail = "-- & -- & --"
        else:
            cr = con_rows[k]
            d = Decimal(q2(float(cr["mtg_pp"])))
            lo = q2(float(cr["t_low"]))
            hi = q2(float(cr["t_high"]))
            p = float(cr["p_holm5"])
            p_str = "$<0.001$" if p < 0.001 else f"${p:.3f}$"
            d_str = "0.00" if d == 0 else f"{d:+.2f}"
            tail = f"${d_str}$ & $[{lo}, {hi}]$ & {p_str}"
        lines.append(f"{label} & " + " & ".join(c_cells) + f" & {tail} \\\\")
    (OUT / "prl_air.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    WRITTEN.append(OUT / "prl_air.tex")


import make_supp_tables

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    strict = not args.allow_partial
    WRITTEN.clear()
    if strict or any((RESULTS / d / "syn5_p0_test.jsonl").exists() for d in DS):
        build_main_table("syn5_p0", "prl_main.tex")
    if strict or any((RESULTS / d / "syn_p0_test.jsonl").exists() for d in DS):
        build_main_table("syn_p0", "full_default.tex")
    if strict or any((RESULTS / d / "synabl5_test.jsonl").exists() for d in DS) or any((RESULTS / d / "synabl_test.jsonl").exists() for d in DS):
        build_abl_table()
    if strict or (RESULTS / "aircraft/report/means.csv").exists() or (RESULTS / "aircraft/report/contrasts.csv").exists():
        build_air_table()
    if strict and len(WRITTEN) != 4:
        raise RuntimeError(f"Expected 4 tables in {OUT}, generated {len(WRITTEN)}")
    print("Generated", len(WRITTEN), "tables in", OUT, flush=True)
    make_supp_tables.build_all_supplement_tables(strict=strict)
