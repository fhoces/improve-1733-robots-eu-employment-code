"""One command: python3 code/run_all.py <inputs folder> [<output folder>] [<settings.json>]

Builds the cell file and estimates Table 2 of Chiacchio, Petropoulos and Pichler (2018), columns 1 to 8, with the choices
in settings.json. Writes results.tsv, cells.csv, regions.csv, counts.json and choices.tsv to the output folder."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import estimate  # noqa: E402

CONTROLS = [
    ("north",),
    ("pop_mn", "wa_share", "edu_share"),
    ("manuf_share",),
    ("rti", "offsh", "d_imp_cn", "d_imp_us"),
    ("d_ict",),
]


EXTRA_CHOICES = [
    ("crosswalk NACE Rev. 1.1 to IFR", "code/crosswalks/nace_r1_to_ifr.csv (ours)", "footnote 13 names SBS; the map is not printed"),
    ("crosswalk EU KLEMS to IFR", "code/crosswalks/klems_to_ifr.csv (ours); a code covering two IFR industries is split by the country's 1995 SBS employment; UK and DK by the pooled sample", "equation 5 denominator; not stated"),
    ("crosswalk HS chapters to IFR", "code/crosswalks/hs2_to_ifr.csv (ours)", "p. 13-14; not stated"),
    ("missing controls", "listwise deletion, column by column", "Table 2 counts 1,382 to 1,129; rule not stated"),
    ("regional SBS has no agriculture", "robots of agriculture get a zero share", "footnote 13"),
    ("a region with no SBS values", "exposure missing, region leaves the regressions", "not stated"),
    ("persons without an education answer", "left out of cells, kept in region totals", "not stated"),
    ("German 1995 controls", "shares of the country level; population from Eurostat 1999; employed = population x adjusted rate", "footnote 16 covers rates only"),
    ("occupations without an index", "left out of the regional mean", "p. 14; not stated"),
    ("ECHP regions coarser than NUTS2", "each NUTS2 region takes the longest matching ECHP region code", "p. 14; not stated"),
]


def spec_controls(col):
    """Columns 1-6 add the blocks of Table 2 one at a time; 7 and 8 use the full set."""
    n = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 8: 5}[col]
    return [v for block in CONTROLS[:n] for v in block]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
    s = build.load_settings(sys.argv[3] if len(sys.argv) > 3 else None)
    os.makedirs(out, exist_ok=True)
    cells, regions, counts = build.build(inp, s)
    countries = sorted(cells["country"].unique())
    rows = []
    for col in range(1, 9):
        ctrl = spec_controls(col)
        need = ["d_emp", "d_exposure"] + ctrl
        if col == 7:
            inst = ["iv_ukdk", "epl1990"]
        elif col == 8:
            inst = ["iv_ukdk", "d_epl"]
        else:
            inst = []
        df = cells.dropna(subset=need + inst).copy()
        if s["cell_fixed_effects"]:
            fe = pd.get_dummies(df["SEX"].astype(str) + df["age"] + df["edu"], drop_first=True).values.astype(float)
        else:
            fe = np.empty((len(df), 0))
        X = np.column_stack([np.ones(len(df))] + [df[c].values.astype(float) for c in ctrl] + [fe])
        # drop columns that are constant zero or collinear with the constant (a control with no variation)
        keep = [0] + [j for j in range(1, X.shape[1]) if np.ptp(X[:, j]) > 0]
        X = X[:, keep]
        gid = pd.factorize(df[s["cluster"]])[0]
        y, d = df["d_emp"].values, df["d_exposure"].values
        w = df["pop_mn"].values if s["regression_weights"] == "pop1995" else None
        row = {"column": col, "n": len(df), "clusters": int(gid.max() + 1)}
        if not inst:
            r = estimate.ols(y, d, X, gid, w)
            row.update(method="OLS", b=r["b"], se_cluster=r["se"], r2=r["r2"],
                       se_wild=estimate.wild_se_ols(y, d, X, gid, s["bootstrap_reps"], s["bootstrap_seed"], w))
        else:
            Z = df[inst].values.astype(float)
            iv = estimate.IV(y, d, X, Z, gid, w)
            b, se, r2 = iv.estimate()
            if np.isfinite(se) and se > 0:
                lo, hi = iv.wre_interval(s["wre_level"], s["bootstrap_reps"], s["bootstrap_seed"])
            else:  # an exact fit (test data without noise): no interval
                lo = hi = float("nan")
            row.update(method="2SLS", b=b, se_cluster=se, r2=r2, wre_lo=lo, wre_hi=hi,
                       first_stage_F=estimate.first_stage_F(d, X, Z, gid), instruments="+".join(inst))
        rows.append(row)
        print("column %d: %s b=%.6f n=%d" % (col, row["method"], row["b"], row["n"]), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "results.tsv"), sep="\t", index=False, float_format="%.12g")
    cells.to_csv(os.path.join(out, "cells.csv"), index=False, float_format="%.15g")
    regions.to_csv(os.path.join(out, "regions.csv"), index=False, float_format="%.15g")
    counts.update({"cells_by_column": {int(r["column"]): int(r["n"]) for r in rows}, "countries": countries})
    with open(os.path.join(out, "counts.json"), "w") as f:
        json.dump(counts, f, indent=1)
    with open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")) as f:
        raw = json.load(f)
    pd.DataFrame([{"choice": k, "value": json.dumps(v["value"]), "place_in_paper": v["where"]}
                  for k, v in raw.items() if not k.startswith("_")]
                 + [{"choice": c, "value": v, "place_in_paper": w} for c, v, w in EXTRA_CHOICES]).to_csv(
        os.path.join(out, "choices.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
