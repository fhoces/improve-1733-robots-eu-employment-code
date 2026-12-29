"""Tests of the build for study 1733 on made-up files. python3 test/run_tests.py <output file for checks>

Runs from a temporary folder: makes the made-up files, runs code/run_all.py, compares each step with the generator's own
arithmetic, runs an exact variant, and plants errors in a copy of the code that the checks must catch."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = [sys.executable, "-I"]
BETA = -0.0018
LINES = []


def log(name, a, b, ok, note=""):
    LINES.append("%s\t%s\t%s\t%s\t%s" % ("PASSED" if ok else "FAILED", name, a, b, note))
    print(LINES[-1], flush=True)


def gen(folder, mode=None):
    args = PY + [os.path.join(ROOT, "test", "make_madeup.py"), folder + "/in", folder + "/truth", "7"] + ([mode] if mode else [])
    subprocess.run(args, check=True, capture_output=True)


def run(code_dir, inp, out, settings):
    r = subprocess.run(PY + [os.path.join(code_dir, "run_all.py"), inp, out, settings], capture_output=True, text=True)
    return r.returncode == 0, r.stderr[-400:]


def step_checks(out, truth, tag, record=True):
    """Each region variable and each cell rate against the generator's truth. Returns True when all pass."""
    r = pd.read_csv(out + "/regions.csv")
    t = pd.read_csv(truth + "/regions_truth.csv")
    m = r.merge(t, on="geo", suffixes=("", "_t"))
    allok = len(m) == len(t)
    for c in ["d_exposure", "iv_ukdk", "d_ict", "d_imp_cn", "d_imp_us", "rti", "offsh", "pop_mn", "wa_share",
              "edu_share", "manuf_share", "employed_persons"]:
        a, b = m[c].values, m[c + "_t"].values
        same_nan = bool(np.all(np.isnan(a) == np.isnan(b)))
        ok_ = ~np.isnan(a) & ~np.isnan(b)
        rel = float(np.max(np.abs(a[ok_] - b[ok_]) / np.maximum(np.abs(b[ok_]), 1e-12)))
        ok = same_nan and rel < 1e-9
        allok &= ok
        if record:
            log("%s step: %s by region (%d regions)" % (tag, c, ok_.sum()), "max relative gap %.2g" % rel, "tolerance 1e-9", ok,
                "" if same_nan else "blank pattern differs")
    c = pd.read_csv(out + "/cells.csv")
    ct = pd.read_csv(truth + "/cells_truth.csv")
    k = ["geo", "SEX", "age", "edu"]
    mm = c.merge(ct, on=k, how="outer", indicator=True, suffixes=("", "_t"))
    both = mm[mm["_merge"] == "both"]
    same_set = len(both) == len(c) == len(ct)
    gap = float(np.max(np.abs(both["d_emp"] - both["d_emp_t"]))) if len(both) else np.inf
    ok = same_set and gap < 1e-9
    allok &= ok
    if record:
        log("%s step: cells and change in employment rate" % tag, "%d cells ours, gap %.2g" % (len(c), gap),
            "%d cells generator" % len(ct), ok)
    return allok


def two_stage(cells, inst):
    """2SLS by two explicit least squares stages (separate from code/estimate.py)."""
    ctrl = ["north", "pop_mn", "wa_share", "edu_share", "manuf_share", "rti", "offsh", "d_imp_cn", "d_imp_us", "d_ict"]
    df = cells.dropna(subset=["d_emp", "d_exposure"] + ctrl + inst)
    X = np.column_stack([np.ones(len(df))] + [df[v].values for v in ctrl if np.ptp(df[v].values) > 0])
    W = np.column_stack([df[inst].values, X])
    fs, *_ = np.linalg.lstsq(W, df["d_exposure"].values, rcond=None)
    dhat = W @ fs
    b, *_ = np.linalg.lstsq(np.column_stack([dhat, X]), df["d_emp"].values, rcond=None)
    return b[0], len(df), df, X


def main():
    checks_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "checks.txt")
    tmp = tempfile.mkdtemp(prefix="t1733-")
    code = os.path.join(ROOT, "code")
    full = os.path.join(code, "settings.json")
    exact_s = os.path.join(ROOT, "test", "settings-exact.json")

    # 1. normal made-up files, default settings
    gen(tmp + "/n")
    ok, err = run(code, tmp + "/n/in", tmp + "/n/out", full)
    log("normal run completes", "", "", ok, err.replace("\n", " ") if not ok else "")
    step_checks(tmp + "/n/out", tmp + "/n/truth", "normal")
    res = pd.read_csv(tmp + "/n/out/results.tsv", sep="\t").set_index("column")
    cells = pd.read_csv(tmp + "/n/out/cells.csv")
    for col, inst in ((7, ["iv_ukdk", "epl1990"]), (8, ["iv_ukdk", "d_epl"])):
        b2, n2, df, X = two_stage(cells, inst)
        rel = abs(b2 - res.loc[col, "b"]) / abs(b2)
        log("2SLS column %d against two explicit stages" % col, "%.10f" % res.loc[col, "b"], "%.10f" % b2, rel < 1e-10,
            "n %d and %d" % (res.loc[col, "n"], n2))
    import statsmodels.api as sm
    ctrl = ["north", "pop_mn", "wa_share", "edu_share", "manuf_share", "rti", "offsh", "d_imp_cn", "d_imp_us", "d_ict"]
    df = cells.dropna(subset=["d_emp", "d_exposure"] + ctrl)
    Xs = sm.add_constant(df[["d_exposure"] + [v for v in ctrl if np.ptp(df[v].values) > 0]])
    f = sm.OLS(df["d_emp"], Xs).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["country"])[0]})
    log("OLS column 6 against statsmodels: coefficient", "%.10f" % res.loc[6, "b"], "%.10f" % f.params["d_exposure"],
        abs(res.loc[6, "b"] - f.params["d_exposure"]) < 1e-12)
    log("OLS column 6 against statsmodels: cluster standard error", "%.10f" % res.loc[6, "se_cluster"],
        "%.10f" % f.bse["d_exposure"], abs(res.loc[6, "se_cluster"] / f.bse["d_exposure"] - 1) < 1e-8)
    for col in (7, 8):
        b = res.loc[col, "b"]
        log("frozen recovery test, column %d (normal files): within 0.0004 of %g" % (col, BETA), "%.6f" % b, "%g" % BETA,
            abs(b - BETA) < 0.0004, "a test of the made-up design, not of the code; see log/frozen.txt")
        lo, hi = res.loc[col, "wre_lo"], res.loc[col, "wre_hi"]
        log("WRE 90%% interval column %d contains %g" % (col, BETA), "[%.6f, %.6f]" % (lo, hi), "%g" % BETA, lo <= BETA <= hi)
    log("cells by column (normal files; the paper has 1,382 to 1,129 on its data)",
        " ".join("%d" % res.loc[c, "n"] for c in range(1, 9)), "", True, "information")

    # 2. exact variant
    gen(tmp + "/x", "exact")
    ok, err = run(code, tmp + "/x/in", tmp + "/x/out", exact_s)
    log("exact run completes", "", "", ok, err.replace("\n", " ") if not ok else "")
    step_checks(tmp + "/x/out", tmp + "/x/truth", "exact")
    rx = pd.read_csv(tmp + "/x/out/results.tsv", sep="\t").set_index("column")
    for col in (6, 7, 8):
        log("exact test, column %d equals %g within 1e-6" % (col, BETA), "%.9f" % rx.loc[col, "b"], "%g" % BETA,
            abs(rx.loc[col, "b"] - BETA) < 1e-6)

    # 3. the UK and DK factor does not move a 2SLS coefficient; "fitted" runs
    for val in (1.0, "fitted"):
        s = json.load(open(exact_s))
        s["ukdk_factor"]["value"] = val
        sp = tmp + "/s_%s.json" % val
        json.dump(s, open(sp, "w"))
        ok, err = run(code, tmp + "/x/in", tmp + "/x/f%s" % val, sp)
        rf = pd.read_csv(tmp + "/x/f%s/results.tsv" % val, sep="\t").set_index("column")
        cnt = json.load(open(tmp + "/x/f%s/counts.json" % val))
        for col in (7, 8):
            log("factor %s: column %d unchanged" % (val, col), "%.12f" % rf.loc[col, "b"], "%.12f" % rx.loc[col, "b"],
                abs(rf.loc[col, "b"] / rx.loc[col, "b"] - 1) < 1e-9, "factor used %s" % cnt["ukdk_factor"])

    # 4. planted errors in a copy of the code; each must make a check fail
    planted = [
        ("1 wrong filter: 2007 employment shares in equation 5", "build.py",
         'sb = sb[(sb["indic_sb"] == "V16110") & (sb["TIME_PERIOD"] == s["years"][0])].copy()',
         'sb = sb[(sb["indic_sb"] == "V16110") & (sb["TIME_PERIOD"] == s["years"][1])].copy()'),
        ("2 wrong weight: LFS rates without COEFF", "build.py",
         'df["w"] = df["COEFF"].astype(float) if s["lfs_weighted"] else 1.0', 'df["w"] = 1.0'),
        ("3 wrong merge key: cells joined to regions on NUTS1", "build.py",
         'cells = cells.merge(r, on="geo", how="inner")',
         'cells = cells.assign(nuts1=cells["geo"].str[:3]).merge(r.drop(columns=["geo"]).drop_duplicates("nuts1"), on="nuts1", how="inner")'),
        ("4 wrong aggregation: occupation index summed", "build.py",
         'out[geo] = (float((w * x["RTI"]).sum() / w.sum()), float((w * x["OFFSHORABILITY"]).sum() / w.sum()))',
         'out[geo] = (float((w * x["RTI"]).sum()), float((w * x["OFFSHORABILITY"]).sum()))'),
        ("5 unspecified robots dropped", "build.py",
         'cl["robots"] = cl["value"] + np.where(tot > 0, cl["value"] / tot, 0.0) * np.asarray(add, dtype=float)',
         'cl["robots"] = cl["value"]'),
        ("6 wrong filter: unemployed counted as employed", "build.py",
         'df["employed"] = df["ILOSTAT"].isin(s["employed_ilostat"]).astype(float)',
         'df["employed"] = df["ILOSTAT"].isin([1, 2]).astype(float)'),
        ("7 wrong merge key: every region joined to the first country's industry densities (second check)", "build.py",
         'own = {c: dens.xs(c, level="country") for c in s["countries"] if c in dens.index.get_level_values(0)}',
         'own = {c: dens.xs(s["countries"][0], level="country") for c in s["countries"] if c in dens.index.get_level_values(0)}'),
        ("8 wrong base-year weight: 1995 instead of 1990 industry employment in equation 5 (second check)", "build.py",
         'dy = "_%d" % s["denominator_year"]', 'dy = "_%d" % s["years"][0]'),
        ("9 wrong unit: LFS weight read as persons, not thousands (second check)", "build.py",
         'unit = s["lfs_coeff_unit_persons"]', 'unit = 1'),
    ]
    for name, fn, a, b in planted:
        cd = tmp + "/plant%s" % name[0]
        shutil.copytree(code, cd)
        src = open(os.path.join(cd, fn)).read()
        if a not in src:
            log("planted error %s" % name, "", "", False, "text to change not found")
            continue
        open(os.path.join(cd, fn), "w").write(src.replace(a, b))
        ok, err = run(cd, tmp + "/x/in", tmp + "/x/p%s" % name[0], exact_s)
        if not ok:
            log("planted error %s is caught" % name, "run stops", "", True, "the run stops with an error")
            continue
        steps = step_checks(tmp + "/x/p%s" % name[0], tmp + "/x/truth", "plant", record=False)
        rp = pd.read_csv(tmp + "/x/p%s/results.tsv" % name[0], sep="\t").set_index("column")
        exact_ok = all(abs(rp.loc[c, "b"] - BETA) < 1e-6 for c in (6, 7, 8))
        log("planted error %s is caught" % name, "steps %s, exact test %s" % ("pass" if steps else "FAIL", "pass" if exact_ok else "FAIL"),
            "column 7: %.6f" % rp.loc[7, "b"], not (steps and exact_ok))
    shutil.rmtree(tmp)
    with open(checks_file, "w") as f:
        f.write("result\tcheck\tours\tgenerator or other\tnote\n" + "\n".join(LINES) + "\n")
    n_fail = sum(l.startswith("FAILED") for l in LINES)
    print("%d checks, %d failed" % (len(LINES), n_fail))


if __name__ == "__main__":
    main()
