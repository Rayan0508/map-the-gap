import argparse
import csv
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from common import RESULTS, ROOT

OUT = ROOT / "results/tables_supplement"
DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
NAMES = ["CIFAR-10", "EuroSAT", "Pets", "DTD", "Food-101", "CIFAR-100"]
PAIRS = list(zip(DS, NAMES))
BASE16 = [
    "random", "conf", "entropy", "margin", "clipfilter",
    "ccs", "mtg", "moderate", "typiclust", "probcover", "herding", "kmeans",
    "actgen", "tada", "libags", "badge",
]
ALL17 = BASE16 + ["mtg_k"]
WRITTEN = []
RENAME_FT = {
    "random": "Random",
    "conf": "Classifier confidence",
    "entropy": "Entropy",
    "margin": "Margin",
    "clipfilter": "CLIP ranking",
    "ccs": "CCS",
    "mtg": r"$k$-centre",
    "moderate": "Moderate-DS",
    "typiclust": "TypiClust",
    "probcover": "ProbCover",
    "herding": "Herding",
    "kmeans": r"$k$-means",
    "actgen": "adapted ActGen",
    "tada": "adapted TADA",
    "libags": "adapted LiBaGS",
    "badge": "BADGE",
}
RENAME_GEN = dict(RENAME_FT, kmeans=r"$k$-means prototypes")


def valid_num(series):
    if not series.notna().all():
        return False
    try:
        arr = series.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(arr).all())


def check_complete(df, path, methods, n_seeds=20, pools=(0, 1), budgets=None):
    exp_seeds = set(range(n_seeds))
    for m in methods:
        sub = df[df.method == m]
        if m == "erm":
            if set(sub.seed.unique()) != exp_seeds or len(sub) != n_seeds or not valid_num(sub.acc):
                raise ValueError(f"Incomplete or invalid 'erm' in {path}: got {len(sub)}, expected {n_seeds}")
        elif m in ("all", "libags_knee"):
            exp_n = n_seeds * len(pools)
            ok_nsel = True if m != "libags_knee" else ("n_sel" in sub.columns and valid_num(sub.n_sel))
            if set(sub.seed.unique()) != exp_seeds or set(sub.pool.unique()) != set(pools) or len(sub) != exp_n or not valid_num(sub.acc) or not ok_nsel:
                raise ValueError(f"Incomplete or invalid '{m}' in {path}: got {len(sub)}, expected {exp_n}")
        elif pools is None:
            exp_n = n_seeds * len(budgets)
            if set(sub.seed.unique()) != exp_seeds or set(sub.budget.unique()) != set(budgets) or len(sub) != exp_n or not valid_num(sub.acc):
                raise ValueError(f"Incomplete or invalid '{m}' in {path}: got {len(sub)}, expected {exp_n}")
        else:
            exp_n = n_seeds * len(pools) * len(budgets)
            if set(sub.seed.unique()) != exp_seeds or set(sub.pool.unique()) != set(pools) or set(sub.budget.unique()) != set(budgets) or len(sub) != exp_n or not valid_num(sub.acc):
                raise ValueError(f"Incomplete or invalid '{m}' in {path}: got {len(sub)}, expected {exp_n}")


def write_table(name, align, head, rows, font="small", header=None, tabcolsep=None, sp_nl=False):
    OUT.mkdir(parents=True, exist_ok=True)
    sep = r" \\" if sp_nl else r"\\"

    def fmt(items):
        assert len(items) == len(head), (name, items, head)
        return (" & ".join(str(v) for v in items) + sep).replace("&  &", "& &")

    output = [r"\begingroup" + "\\" + font]
    if tabcolsep is not None:
        output.append(r"\setlength{\tabcolsep}{" + tabcolsep + "}")
    output.extend([
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + align + r"@{}}",
        r"\toprule",
        fmt(head),
        r"\midrule",
    ])
    if header is not None:
        output.insert(len(output) - 2, header)
    for row in rows:
        if isinstance(row, str):
            output.append(row)
        else:
            output.append(fmt(row))
    output.extend([r"\bottomrule", r"\end{tabular*}", r"\par\endgroup"])
    (OUT / f"{name}.tex").write_text("\n".join(output) + "\n", encoding="utf-8", newline="\n")
    WRITTEN.append(OUT / f"{name}.tex")


def group(s, n, sp_nl=False):
    return r"\multicolumn{" + str(n) + r"}{@{}l}{\emph{" + s + r"}}" + (r" \\" if sp_nl else r"\\")


def get(data, /, **fields):
    for key, v in fields.items():
        data = data[data[key] == v]
    assert len(data) == 1, (fields, len(data))
    return data.iloc[0]


def signed(v, n=2, p=None, zero_plus=False, allow_nan=False):
    fv = float(v)
    if math.isnan(fv):
        if allow_nan:
            return "--"
        raise ValueError("Unexpected NaN in signed()")
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite value in signed(): {v}")
    if p is not None and (not math.isfinite(float(p)) or not (0.0 <= float(p) <= 1.0)):
        raise ValueError(f"Invalid p-value in signed(): {p}")
    x = Decimal(str(round(fv, 10)))
    if 0 < abs(x) < Decimal("0.5").scaleb(-n):
        n += 1
    x = x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    if x == 0 and not zero_plus:
        s = f"{abs(x):.{n}f}"
    else:
        s = f"{x:+.{n}f}"
    if p is not None and p < 0.05:
        s += r"^{*}"
    return "$" + s + "$"


def number(v, n=2):
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite value in number(): {v}")
    x = Decimal(str(round(fv, 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    return f"{x:.{n}f}"


def ci(l, h, n=2):
    fl, fh = float(l), float(h)
    if not (math.isfinite(fl) and math.isfinite(fh)):
        raise ValueError(f"Non-finite interval bounds: [{l}, {h}]")
    if 0 < min(abs(fl), abs(fh)) < 0.5 * 10 ** (-n):
        n += 1
    xl = Decimal(str(round(float(l), 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    xh = Decimal(str(round(float(h), 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    return f"$[{xl:.{n}f}, {xh:.{n}f}]$"


def adj(x):
    assert np.isfinite(x) and 0 <= x <= 1
    if x < 0.001:
        return "$<0.001$"
    if 0.0495 < x < 0.0505:
        return number(x, 4)
    return number(x, 3)


def rank_str(x):
    return f"{x:g}"


def load_jsonl_dedup(path):
    xs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = {}
    for r in xs:
        k = (r["method"], r["seed"], r.get("pool", 0), r["budget"])
        seen[k] = r
    return list(seen.values())


def gen_budget_ranks_obj():
    present_main = [(RESULTS / d / f"{tag}_test.jsonl").exists() for d in DS for tag in ("syn_p0", "syn5_p0")]
    if not any(present_main):
        return
    if not all(present_main):
        raise FileNotFoundError("Partial syn_p0/syn5_p0 files found; all 6 tasks are required.")

    b_rows = []
    b_all = []
    for d, n in PAIRS:
        row = [n]
        vals_d = []
        for tag in ("syn_p0", "syn5_p0"):
            p_tag = RESULTS / d / f"{tag}_test.jsonl"
            df = pd.DataFrame(load_jsonl_dedup(p_tag))
            b_exp = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
            check_complete(df, p_tag, ALL17, n_seeds=20, pools=(0, 1), budgets=b_exp)
            sub = df[df.method.isin(ALL17)]
            piv = sub.groupby(["budget", "method"]).acc.mean().unstack() * 100.0
            for b in sorted(piv.index):
                diff = float(piv.loc[b, "mtg_k"] - piv.loc[b, BASE16].max())
                vals_d.append(diff)
                row.append(signed(diff))
        b_all.append(vals_d)
        b_rows.append(row)
    b_rows.append(r"\midrule")
    b_rows.append([r"\emph{Mean}"] + [signed(x) for x in np.mean(b_all, axis=0)])
    write_table(
        "budget",
        "lrrrrrrrr",
        ["Task", "$B_1$", "$B_2$", "$B_3$", "$B_4$", "$B_1$", "$B_2$", "$B_3$", "$B_4$"],
        b_rows,
        header=r" & \multicolumn{4}{c}{Default real images} & \multicolumn{4}{c}{Five real images per class} \\" + "\n" + r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        sp_nl=True,
    )

    r_items = []
    classes_map = dict(zip(DS, (10, 10, 37, 47, 101, 100)))
    for tag, label in [("syn_p0", "Default support"), ("syn5_p0", "Five real images per class")]:
        if r_items:
            r_items.append(r"\midrule")
        r_items.append(group(label, 8))
        extra = ["mtg_r"] + (["auto_cv"] if tag == "syn_p0" else [])
        for d, n in PAIRS:
            p_tag = RESULTS / d / f"{tag}_test.jsonl"
            df = pd.DataFrame(load_jsonl_dedup(p_tag))
            mset = ALL17 + extra
            b_exp = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
            check_complete(df, p_tag, mset + ["libags_knee"], n_seeds=20, pools=(0, 1), budgets=b_exp)
            means = df[df.method.isin(mset)].groupby("method").acc.mean() * 100.0
            mu_base = np.array([means[m] for m in ALL17])
            mu_exp = np.array([means[m] for m in mset])
            rk_main = float(stats.rankdata(-mu_base)[len(ALL17) - 1])
            rk_exp = float(stats.rankdata(-mu_exp)[len(ALL17) - 1])
            vs_max = float(means["mtg_k"] - means["mtg_r"])
            vs_cv = float(means["mtg_k"] - means["auto_cv"]) if "auto_cv" in extra else float("nan")
            ak = df[df.method == "libags_knee"]
            ad_n = float(ak.n_sel.mean() / classes_map[d])
            ad_pct = float(ak.acc.mean() * 100.0)
            r_items.append([
                n, number(means["mtg_k"]), rank_str(rk_main), rank_str(rk_exp),
                signed(vs_max, 3), signed(vs_cv, 3, allow_nan=('auto_cv' not in extra)), number(ad_n), number(ad_pct),
            ])
    write_table(
        "ranks",
        "lrrrrrrr",
        ["Task", r"MtG (\%)", "Main", "Expanded", r"$\Delta$ Max", r"$\Delta$ CV", "Adaptive $n$", r"Adaptive (\%)"],
        r_items,
    )

    present_abl = [(RESULTS / d / f"{tag}_test.jsonl").exists() for d in DS for tag in ("synabl", "synabl5")]
    if any(present_abl) and not all(present_abl):
        raise FileNotFoundError("Partial synabl/synabl5 files found; all 6 tasks are required.")
    if all(present_abl):
        obj_lines = []
        for tag, abl_tag, label in [
            ("syn_p0", "synabl", "Default real images"),
            ("syn5_p0", "synabl5", "Five real images per class"),
        ]:
            diffs = []
            cells = []
            for d in DS:
                p_m = RESULTS / d / f"{tag}_test.jsonl"
                p_a = RESULTS / d / f"{abl_tag}_test.jsonl"
                df_m = pd.DataFrame(load_jsonl_dedup(p_m))
                df_a = pd.DataFrame(load_jsonl_dedup(p_a))
                b_exp = (5, 10, 25, 50) if d in ("cifar10", "eurosat") else (2, 5, 10, 25)
                check_complete(df_a, p_a, ["kmed_notrim"], n_seeds=20, pools=(0, 1), budgets=b_exp)
                km_unfilt = df_a[df_a.method == "kmed_notrim"].acc.mean() * 100.0
                kc_unfilt = df_m[df_m.method == "mtg"].acc.mean() * 100.0
                delta = float(km_unfilt - kc_unfilt)
                diffs.append(delta)
                d_dec = Decimal(str(round(delta, 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                cells.append(f"$-${abs(d_dec):.2f}" if d_dec < 0 else f"+{d_dec:.2f}")
            m_dec = Decimal(str(round(float(np.mean(diffs)), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            m_str = f"$-${abs(m_dec):.2f}" if m_dec < 0 else f"+{m_dec:.2f}"
            obj_lines.append(f"{label} & " + " & ".join(cells) + f" & {m_str} \\\\")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "obj_contrast.tex").write_text("\n".join(obj_lines) + "\n", encoding="utf-8", newline="\n")
        WRITTEN.append(OUT / "obj_contrast.tex")


def gen_starts_transfer_source():
    tr_dir = RESULTS / "transfer_and_source"
    pe_dir = RESULTS / "paired_and_external"

    if (tr_dir / "starts.csv").exists():
        a = pd.read_csv(tr_dir / "starts.csv")
        items = []
        for d, n in PAIRS:
            budgets = [5, 10] if d in ("cifar10", "eurosat") else [2, 5]
            if items:
                items.append(r"\addlinespace[1pt]")
            for i, b in enumerate(budgets):
                left = get(a, comparison="kmeans10", dataset=d, budget=b)
                right = get(a, comparison="kmeans10_gate", dataset=d, budget=b)
                row = [n if i == 0 else "", int(b), number(left.mtg)]
                for r in (left, right):
                    row.extend([signed(r["diff"], p=r.holm_primary), ci(r.lo, r.hi)])
                items.append(row)
        write_table("starts", "lrrrrrr", ["Task", "$B$", r"MtG (\%)", "All (pp)", "Interval", "Filtered (pp)", "Interval"], items)

    if (tr_dir / "transfer_twosample.csv").exists() and (tr_dir / "contrasts.csv").exists() and (tr_dir / "means.csv").exists():
        a = pd.read_csv(tr_dir / "transfer_twosample.csv")
        v = pd.read_csv(tr_dir / "contrasts.csv")
        m_df = pd.read_csv(tr_dir / "means.csv")
        items = []
        for d, n in PAIRS:
            mtg_val = float(get(m_df, dataset=d, encoder="dino")["mtg_k"])
            row = [n, number(mtg_val)]
            for c in ["random", "kmeans"]:
                r = get(a, dataset=d, comparison=c)
                row += [signed(r["diff"]), ci(r.lower, r.upper)]
            for c in ["herding", "clipfilter", "kmed_nogap", "kmed_notrim"]:
                row.append(signed(get(v, dataset=d, encoder="dino", comparison=c)["diff"], 3 if c == "kmed_notrim" else 2))
            items.append(row)
        write_table(
            "dino",
            "lrrrrrrrrr",
            ["Task", r"MtG (\%)", "Random", "Interval", r"$k$-means", "Interval", "Herding", "CLIP", "No centres", "No CLIP"],
            items,
            font="footnotesize",
            tabcolsep="2.2pt",
        )

    if (pe_dir / "paired.csv").exists() and (tr_dir / "contrasts.csv").exists():
        a = pd.read_csv(pe_dir / "paired.csv")
        v = pd.read_csv(tr_dir / "contrasts.csv")
        items = []
        col_means = [[] for _ in range(4)]
        for d, n in PAIRS:
            row = [n]
            for idx_c, c in enumerate(["paired_source", "kmeans_gate", "herding_gate"]):
                r = get(a, baseline=c, data=d)
                sign = -1 if c == "paired_source" else 1
                val = float(r.delta * sign)
                col_means[idx_c].append(val)
                row.append(signed(val, p=r.holm))
                row.append(ci(*sorted([r.low * sign, r.high * sign])))
            far_v = float(get(v, dataset=d, encoder="resnet", comparison="kcenter_gate")["diff"])
            col_means[3].append(far_v)
            row.append(signed(far_v))
            items.append(row)
        items.append(r"\midrule")
        items.append([
            r"\emph{Mean}",
            signed(np.mean(col_means[0])), "",
            signed(np.mean(col_means[1])), "",
            signed(np.mean(col_means[2])), "",
            signed(np.mean(col_means[3])),
        ])
        write_table(
            "source",
            "lrrrrrrr",
            ["Task", "Originals", "Interval", r"$k$-means", "Interval", "Herding", "Interval", "Farthest"],
            items,
            font="footnotesize",
        )

    if (tr_dir / "source_effects.csv").exists() and (tr_dir / "source_means.csv").exists():
        a = pd.read_csv(tr_dir / "source_effects.csv")
        sm = pd.read_csv(tr_dir / "source_means.csv")
        items = []
        for idx_d, (d, n) in enumerate(PAIRS[2:4]):
            if idx_d > 0:
                items.append(r"\addlinespace[2pt]")
            for key, label in [("same", "Same"), ("different", "Other")]:
                rm_acc = float(get(sm, dataset=d, condition=key, method="random")["acc"])
                mtg_acc = float(get(sm, dataset=d, condition=key, method="mtg_k")["acc"])
                row = [n if key == "same" else "", label, number(rm_acc), number(mtg_acc)]
                for c in ["random", "kmeans", "herding", "clipfilter", "kmed_nogap"]:
                    r = get(a, dataset=d, condition=key, target="mtg_minus_" + c)
                    row.append(signed(r["diff"]))
                items.append(row)
        write_table(
            "swap",
            "llrrrrrrr",
            ["Task", "Source", "Random", "MtG", "Random", r"$k$-means", "Herding", "CLIP", "No real centres"],
            items,
            font="footnotesize",
            header=r" & & \multicolumn{2}{c}{Accuracy (\%)} & \multicolumn{5}{c}{MtG minus selector (pp)}\\" + "\n" + r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}",
        )


def gen_roles_and_overlap():
    ro_dir = RESULTS / "roles_and_overlap"
    if (ro_dir / "summary/paired.csv").exists() and (ro_dir / "role_sensitivity.csv").exists():
        a = pd.read_csv(ro_dir / "summary/paired.csv")
        s = pd.read_csv(ro_dir / "role_sensitivity.csv")
        items = []
        for c, tag in [("reference", r"Equal weight per image"), ("balanced", r"Equal total weight for $G_c$ and $R_c$")]:
            if items:
                items.append(r"\midrule")
            items.append(group(tag, 9))
            for d, n in PAIRS:
                r = get(a, dataset=d, first_method="fixed", second_method=c)
                u = get(s, dataset=d, comparison=c)
                items.append([
                    n, signed(r.diff_pp, 3), ci(r.lower, r.upper, 3), adj(r.holm_12),
                    signed(u.screened_mean, 3), ci(u.joint_low, u.joint_high, 3),
                    signed(r.small_pp), signed(r.large_pp), signed(r.B4),
                ])
        write_table(
            "weights",
            "lrrrrrrrr",
            ["Task", r"$\Delta$", r"$t$ interval", r"Holm $p$", "Screened", "Joint interval", "Small", "Large", r"$B_4$"],
            items,
            font="footnotesize",
        )

        items = []
        collected = []
        for d, n in PAIRS:
            z = get(a, dataset=d, first_method="fixed", second_method="synthetic")
            q = get(a, dataset=d, first_method="fixed", second_method="pool_map")
            v = get(a, dataset=d, first_method="reference", second_method="synthetic")
            row = [z.diff_pp, q.diff_pp, v.diff_pp, z.small_pp, z.large_pp]
            collected.append(row)
            items.append([n] + [signed(x, 3) for x in row])
        items.append(r"\midrule")
        items.append([r"\emph{Mean}"] + [signed(x, 3) for x in np.mean(collected, axis=0)])
        write_table("roles", "lrrrrr", ["Task", "Joint PCA", "Pool PCA", r"$G_c\cup R_c$ vs. $G_c$", "Small", "Large"], items)

    if (ro_dir / "near_screen.csv").exists():
        screen = pd.read_csv(ro_dir / "near_screen.csv")
        rows = []
        for d, n in PAIRS:
            r = get(screen, dataset=d)
            rows.append([
                n, f"{int(r.tests):,}", int(r.exact), int(r.ph),
                int(r.dino), int(r.flagged), int(r.shared_aux_support), int(r.draws),
            ])
        write_table("overlap_n", "lrrrrrrr", ["Task", "Test", "Exact", "Hash", "DINOv2", "Union", "Shared", "Draws"], rows)

        rowset = []
        sizes = ["random", "leader", "kmeans10", "kmeans10_gate", "reference", "dino_random", "dino_kmeans"]
        for status, label in [("full", "Full test sets and all 20 draws"), ("screen", "Screened test sets and retained draws")]:
            vals = []
            if rowset:
                rowset.append(r"\midrule")
            rowset.append(group(label, 8))
            for d, n in PAIRS:
                r = get(screen, dataset=d)
                v = [r[status + "_" + key] for key in sizes]
                vals.append(v)
                rowset.append([n] + [signed(t) for t in v])
            rowset.append([r"\emph{Mean}"] + [signed(t) for t in np.mean(vals, axis=0)])
        write_table(
            "overlap_pp",
            "lrrrrrrr",
            ["Task", "Random", "Leader", r"$K_{10}$", r"Filtered $K_{10}$", "Both", "Random", r"$K_1$"],
            rowset,
            header=r"&\multicolumn{5}{c}{ResNet-50}&\multicolumn{2}{c}{DINOv2}\\\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
        )


def gen_mech_finetune_cifar101_air():
    if (RESULTS / "mechanism_syn.json").exists():
        diag = json.loads((RESULTS / "mechanism_syn.json").read_text(encoding="utf-8"))
        body = []
        for title, key in [("Random", "random"), (r"$k$-means prototypes", "kmeans"), (r"$k$-centre", "mtg"), ("MtG-max", "mtg_r"), ("MtG", "mtg_k")]:
            line = [title]
            for field, unit, decimal in [("novelty", 100, 0), ("probe", 1, 2), ("in_removed", 100, 0)]:
                xs = [diag[d][key][field] * unit for d in DS]
                line.append(number(np.mean(xs), decimal) + " (" + number(min(xs), decimal) + "--" + number(max(xs), decimal) + ")")
            body.append(" & ".join(line) + r"\\")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "prl_mech.tex").write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")
        WRITTEN.append(OUT / "prl_mech.tex")

    pe_dir = RESULTS / "paired_and_external"
    if (pe_dir / "cifar101.csv").exists():
        a = pd.read_csv(pe_dir / "cifar101.csv")
        exp_c101 = ["random", "kmeans", "probcover", "kmed_nogap", "kmed_notrim", "erm"]
        if list(a.comparator) != exp_c101:
            raise ValueError(f"Invalid comparator rows in {pe_dir / 'cifar101.csv'}: got {list(a.comparator)}, expected {exp_c101}")
        for col_c in ("pct", "delta", "lower", "upper", "joint_low", "joint_high"):
            if not valid_num(a[col_c]):
                raise ValueError(f"Non-finite values in {pe_dir / 'cifar101.csv'} column {col_c}")
        rename = dict(
            random="Random", kmeans=r"$k$-means", probcover="ProbCover",
            kmed_nogap="No real centres", kmed_notrim="No CLIP filter", erm="Real images only",
        )
        items = []
        for r in a.itertuples():
            items.append([rename[r.comparator], number(r.pct), signed(r.delta), ci(r.lower, r.upper), ci(r.joint_low, r.joint_high)])
        write_table("cifar101", "lrrrr", ["Comparator", r"Accuracy (\%)", r"$\Delta$ (pp)", r"$t$ interval", "Joint interval"], items)

    ft_tasks = ["pets", "dtd", "eurosat", "food101"]
    present_ft = [(RESULTS / d / f"{tag}_test.jsonl").exists() for d in ft_tasks for tag in ("ftsyn_p0", "ftsyn5_p0")]
    if any(present_ft) and not all(present_ft):
        raise FileNotFoundError("Partial fine-tuning files found; all 4 fine-tuning tasks and both support regimes are required.")
    if all(present_ft):
        types = ["random", "clipfilter", "kmeans", "herding", "typiclust", "probcover", "mtg", "mtg_k"]
        rename_ft = RENAME_FT
        rename_gen = RENAME_GEN
        ft_items = []
        gen_rows = []

        present_turbo = [(RESULTS / d / "synturbo_p0_test.jsonl").exists() for d in ("eurosat", "pets", "dtd")]
        if any(present_turbo) and not all(present_turbo):
            raise FileNotFoundError("Partial synturbo_p0 files found; eurosat, pets, and dtd are all required.")
        if all(present_turbo):
            gen_rows.append(group("SD-Turbo editing (default real images, linear head, 20 draws, one pool)", 4, sp_nl=True))
            for d in ("eurosat", "pets", "dtd"):
                p_tb = RESULTS / d / "synturbo_p0_test.jsonl"
                df = pd.DataFrame(load_jsonl_dedup(p_tb))
                b_exp = (5, 10, 25, 50) if d == "eurosat" else (2, 5, 10, 25)
                check_complete(df, p_tb, ALL17, n_seeds=20, pools=(0,), budgets=b_exp)
                means = df[df.method.isin(ALL17)].groupby("method").acc.mean() * 100.0
                best_b = max(BASE16, key=lambda m: means[m])
                b_val, m_val, r_val = float(means[best_b]), float(means["mtg_k"]), float(means["random"])
                b_disp = f"\\textbf{{{number(b_val)}}}" if Decimal(number(b_val)) >= Decimal(number(m_val)) else number(b_val)
                m_disp = f"\\textbf{{{number(m_val)}}}" if Decimal(number(m_val)) >= Decimal(number(b_val)) else number(m_val)
                gen_rows.append([r"\quad " + NAMES[DS.index(d)], number(r_val), f"{b_disp} ({rename_gen[best_b]})", m_disp])

        ord_map = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th"}
        for tag, desc, gdesc in [
            ("ftsyn_p0", "Default support", "ResNet-50 fine-tuning, default real images (10 draws, first pool)"),
            ("ftsyn5_p0", "Five real images per class", "ResNet-50 fine-tuning, five real images per class (10 draws, first pool)"),
        ]:
            if ft_items:
                ft_items.append(r"\midrule")
            ft_items.append(group(desc, 8))
            if gen_rows:
                gen_rows.append(r"\midrule")
            gen_rows.append(group(gdesc, 4, sp_nl=True))
            for d in ft_tasks:
                p_ft = RESULTS / d / f"{tag}_test.jsonl"
                df = pd.DataFrame(load_jsonl_dedup(p_ft))
                b_ft_exp = (25,) if d == "eurosat" else (10,)
                check_complete(df, p_ft, types + ["mtg_r", "erm"], n_seeds=10, pools=None, budgets=b_ft_exp)
                b = df[df.method != "erm"].pivot(index="seed", columns="method", values="acc") * 100.0
                means = b.mean()
                lead = str(means[types[:-1]].idxmax())
                tr_rand = stats.ttest_rel(b["mtg_k"], b["random"])
                lr, hr = tr_rand.confidence_interval()
                tr_lead = stats.ttest_rel(b["mtg_k"], b[lead])
                ll, hl = tr_lead.confidence_interval()
                rk_main = int(means[types].rank(ascending=False)["mtg_k"])
                rk_exp = int(means[types + ["mtg_r"]].rank(ascending=False)["mtg_k"])
                vs_max = float(means["mtg_k"] - means["mtg_r"])
                ft_items.append([
                    NAMES[DS.index(d)],
                    signed((b["mtg_k"] - b["random"]).mean()), ci(lr, hr),
                    rename_ft[lead],
                    signed((b["mtg_k"] - b[lead]).mean()), ci(ll, hl),
                    signed(vs_max), f"{rk_main} / {rk_exp}",
                ])
                b_val, m_val, r_val = float(means[lead]), float(means["mtg_k"]), float(means["random"])
                cross_zero = (ll <= 0 <= hl)
                b_disp = f"\\textbf{{{number(b_val)}}}" if Decimal(number(b_val)) >= Decimal(number(m_val)) else number(b_val)
                m_num = f"\\textbf{{{number(m_val)}}}" if Decimal(number(m_val)) >= Decimal(number(b_val)) else number(m_val)
                if cross_zero:
                    m_num += "$^\\dagger$"
                gen_rows.append([r"\quad " + NAMES[DS.index(d)], number(r_val), f"{b_disp} ({rename_gen[lead]})", f"{m_num} ({ord_map[rk_main]})"])

        write_table("finetune", "lrrlrrrr", ["Task", "Random", "Interval", "Baseline", r"$\Delta$", "Interval", r"$\Delta$ Max", "Ranks"], ft_items)
        if all(present_turbo):
            write_table("general", "lccc", ["Setting", r"Random (\%)", r"Leading baseline (\%)", r"MtG (\%)"], gen_rows, sp_nl=True)

    air_dir = RESULTS / "aircraft"
    if (air_dir / "report/means.csv").exists() and (air_dir / "report/contrasts.csv").exists() and (air_dir / "balanced_accuracy.csv").exists():
        air_names = {
            "mtg": "MtG", "random": "Random", "kmeans10": r"$k$-means",
            "kmeans10_gate": r"Filtered $k$-means", "herding_gate": "Filtered Herding",
            "no_real": "No real centres", "clip": "CLIP ranking",
            "farthest_gate": "Filtered farthest-first", "no_gate": "No CLIP filter",
        }
        a = pd.read_csv(air_dir / "report/means.csv")
        b = pd.read_csv(air_dir / "report/contrasts.csv")
        c = pd.read_csv(air_dir / "balanced_accuracy.csv")
        exp_air_b = ["random", "kmeans10", "kmeans10_gate", "herding_gate", "no_real"]
        if list(b.baseline) != exp_air_b:
            raise ValueError(f"Unexpected aircraft contrasts rows: {list(b.baseline)}")
        items = []
        for k, label in air_names.items():
            r = get(a, method=k)
            items.append([label] + [number(r[col]) for col in ("B2", "B5", "B10", "B25", "small_pct", "large_pct")])
        write_table("air_means", "lrrrrrr", ["Selector", "$B=2$", "5", "10", "25", "Small", "Large"], items)

        items = []
        for k in b.baseline:
            r = get(b, baseline=k)
            t = get(c, method=k)
            items.append([
                air_names[k], signed(r.mtg_pp), ci(r.joint_low, r.joint_high),
                signed(r.pool0_pp), signed(r.pool1_pp), signed(r.screened_pp), signed(t.class_diff_pp),
            ])
        write_table("air_checks", "lrrrrrr", ["Comparator", r"$\Delta$", "Joint interval", "Pool 0", "Pool 1", "Screened", "By class"], items)


EXPECTED_SUPP_17 = {
    "budget.tex", "ranks.tex", "obj_contrast.tex", "starts.tex", "dino.tex",
    "source.tex", "swap.tex", "weights.tex", "roles.tex", "overlap_n.tex",
    "overlap_pp.tex", "prl_mech.tex", "cifar101.tex", "finetune.tex",
    "general.tex", "air_means.tex", "air_checks.tex",
}


def build_all_supplement_tables(strict: bool = True):
    WRITTEN.clear()
    gen_budget_ranks_obj()
    gen_starts_transfer_source()
    gen_roles_and_overlap()
    gen_mech_finetune_cifar101_air()
    got_names = {p.name for p in WRITTEN}
    if strict and got_names != EXPECTED_SUPP_17:
        missing = sorted(EXPECTED_SUPP_17 - got_names)
        raise FileNotFoundError(f"Missing required inputs for supplementary tables: {missing}")
    print("Generated", len(WRITTEN), "supplementary tables in", OUT, flush=True)
    return list(WRITTEN)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    build_all_supplement_tables(strict=not args.allow_partial)
