"""Made-up input files in the layout of the real ones, and the generator's own truth, for the build of study 1733.

python3 test/make_madeup.py <inputs out folder> <truth out folder> [seed]

Nothing here is real data. Values are drawn at random. The truth is computed here by separate arithmetic on the latent
arrays, not by the code under test. True coefficient on the change in exposure: BETA below.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BETA = -0.0018
HERE = os.path.dirname(os.path.abspath(__file__))
CW = os.path.join(os.path.dirname(HERE), "code", "crosswalks")

IFR = ["A-B", "C", "10-12", "13-15", "16", "17-18", "19-22", "23", "24", "25", "28", "26-27", "29", "30", "91", "D-E", "F", "90"]
ROBOT_INTENSITY = dict(zip(IFR, [0.02, 0.05, 1.5, 0.4, 0.6, 0.8, 4.0, 1.0, 3.0, 3.5, 2.5, 4.5, 20.0, 3.0, 1.0, 0.05, 0.05, 0.005]))
EMP_SHARE = dict(zip(IFR, [4, 0.5, 2.5, 1.5, 1.0, 1.2, 2.0, 0.8, 0.6, 2.2, 1.8, 1.8, 1.5, 0.5, 1.0, 0.8, 7, 70]))
SAMPLE = {"DE": 39, "FR": 24, "ES": 19, "IT": 21, "FI": 5, "SE": 8}
SIZE = {"DE": 66, "FR": 46, "ES": 32, "IT": 47, "FI": 4.2, "SE": 7.1, "UK": 47, "DK": 4.3}  # millions aged 15+
ISO3 = {"DE": "DEU", "FR": "FRA", "ES": "ESP", "IT": "ITA", "FI": "FIN", "SE": "SWE", "UK": "GBR", "DK": "DNK"}
KLEMS_C = {"DE": "GER", "FR": "FRA", "ES": "ESP", "IT": "ITA", "FI": "FIN", "SE": "SWE", "UK": "UK", "DK": "DNK"}
EPL = {"DE": 2.6, "FR": 2.3, "ES": 3.8, "IT": 2.8, "FI": 2.4, "SE": 2.9, "UK": 1.1, "DK": 1.6}
AGES = {"15-24": [17, 22], "25-54": [27, 32, 37, 42, 47, 52], "55+": [57, 62, 67, 72, 77]}
EDU = ["L", "M", "H"]
N1 = "123456789ABCDEFG"


def region_codes(rng):
    out = []
    for c, n in SAMPLE.items():
        n1count = {"DE": 16, "FR": 8, "ES": 7, "IT": 5, "FI": 1, "SE": 3}[c]
        per = np.full(n1count, n // n1count)
        per[: n % n1count] += 1
        for i, k in enumerate(per):
            for j in range(k):
                second = "123456789ABCD"[j]
                if c == "IT":
                    code = "IT" + "CDEFG"[i] + second
                else:
                    code = c + N1[i] + second
                out.append((code, c, code[:3]))
    return out


def main():
    inp, truth = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    exact = len(sys.argv) > 4 and sys.argv[4] == "exact"  # no noise, no endogeneity, Germany at NUTS2
    rng = np.random.default_rng(seed)
    os.makedirs(inp, exist_ok=True)
    os.makedirs(truth, exist_ok=True)
    regs = region_codes(rng)
    R = len(regs)
    geo = [r[0] for r in regs]
    ctry = np.array([r[1] for r in regs])
    nuts1 = [r[2] for r in regs]
    # Italy and one Finnish region carry old codes in the 1995 files
    old = {}
    for i, g in enumerate([g for g in geo if g.startswith("IT")]):
        old[g] = "IT%d%d" % (1 + i // 9, 1 + i % 9)
    fi = [g for g in geo if g.startswith("FI")]
    old[fi[2]] = "FI16"
    old95 = lambda g: old.get(g, g)  # noqa: E731

    # ---------------- NUTS classification
    rows = [{"NUTS_ID": c, "LEVL_CODE": 0, "CNTR_CODE": c, "NUTS_NAME": "Country " + c} for c in SAMPLE] + \
           [{"NUTS_ID": n, "LEVL_CODE": 1, "CNTR_CODE": n[:2], "NUTS_NAME": "Macro region " + n} for n in sorted(set(nuts1))] + \
           [{"NUTS_ID": g, "LEVL_CODE": 2, "CNTR_CODE": c, "NUTS_NAME": "Region " + g} for g, c, _ in regs]
    rows += [{"NUTS_ID": "UKC1", "LEVL_CODE": 2, "CNTR_CODE": "UK", "NUTS_NAME": "Region UKC1"}]
    pd.DataFrame(rows).to_csv(os.path.join(inp, "nuts2006_regions.csv"), index=False)
    pd.DataFrame({"old": list(old.values()), "new": list(old.keys())}).to_csv(os.path.join(inp, "nuts_changes.csv"), index=False)

    # ---------------- region sizes and industry structure 1995
    popr = np.zeros(R)
    for c in SAMPLE:
        m = ctry == c
        w = rng.gamma(3.0, 1.0, m.sum())
        popr[m] = SIZE[c] * w / w.sum()
    base_share = np.array([EMP_SHARE[j] for j in IFR], float)
    mix = rng.gamma(2.0, 1.0, (R, len(IFR))) * base_share
    mix[:, IFR.index("29")] *= rng.gamma(0.6, 1.5, R)  # car regions
    mix = mix / mix.sum(1, keepdims=True)  # share of region employment by IFR industry (latent)

    # ---------------- LFS 1995 persons and cell rates
    cells = [(sx, a, e) for sx in (1, 2) for a in AGES for e in EDU]
    cell_pop_share = rng.dirichlet(np.full(18, 4.0), R)
    present = {1995: rng.random((R, 18)) < 0.72, 2007: rng.random((R, 18)) < 0.72}
    de = ctry == "DE"
    present[1995][de] = True
    present[2007][de] = True
    p95 = np.clip(rng.normal(0.48, 0.14, (R, 18)) + np.where(np.array([e for _, _, e in cells]) == "H", 0.15, 0)[None, :]
                  - np.where(np.array([a for _, a, _ in cells]) == "55+", 0.25, 0)[None, :], 0.08, 0.92)
    if exact:
        p95 = 0.2 + 0.6 * (p95 - 0.08) / 0.84  # away from 0 and 1, so no 2007 rate is clipped
    manuf_true = mix[:, [IFR.index(j) for j in IFR[2:15]]].sum(1)

    def persons(year, rate, R_idx):
        out = []
        for r in R_idx:
            for k, (sx, a, e) in enumerate(cells):
                if not present[year][r, k]:
                    continue
                n = int(rng.integers(12, 50))
                W = popr[r] * 1000 * cell_pop_share[r, k]  # thousands
                q = rng.uniform(0.25, 0.75)
                ke = int(min(n - 1, max(1, round(n * q))))
                p = rate[r, k]
                we = rng.uniform(0.7, 1.3, ke)
                we = we / we.sum() * p * W
                wn = rng.uniform(0.7, 1.3, n - ke)
                wn = wn / wn.sum() * (1 - p) * W
                for i in range(n):
                    emp = i < ke
                    nace = ("D" if rng.random() < manuf_true[r] / (manuf_true[r] + 0.6) else rng.choice(list("ACEFGHIKLMNO"))) if emp else ""
                    out.append((r, sx, int(rng.choice(AGES[a])), e, 1 if emp else int(rng.choice([2, 3, 3])), nace,
                                we[i] if emp else wn[i - ke]))
            # persons with no education answer (kept in totals, not in cells)
            for i in range(3):
                emp = rng.random() < 0.5
                out.append((r, int(rng.integers(1, 3)), int(rng.choice([27, 37, 47])), "", 1 if emp else 3,
                            "G" if emp else "", float(rng.uniform(0.5, 2.0))))
        P = pd.DataFrame(out, columns=["r", "SEX", "AGE", "HATLEV1D", "ILOSTAT", "NACE1D", "COEFF"])
        P["COEFF"] = np.round(P["COEFF"].values, 6)  # as written to the file
        return P

    P95 = persons(1995, p95, range(R))

    # truth of 1995 region controls (own arithmetic, numpy)
    def region_stats(P):
        r = P["r"].values
        w = P["COEFF"].values
        emp = (P["ILOSTAT"].values == 1)
        edu_known = P["HATLEV1D"].values != ""
        mh = np.isin(P["HATLEV1D"].values, ["M", "H"])
        wa = P["AGE"].values <= 62
        man = P["NACE1D"].values == "D"
        S = lambda v: np.bincount(r, weights=v, minlength=R)  # noqa: E731
        return {"pop": S(w), "emp": S(w * emp), "wa": S(w * wa) / S(w), "edu": S(w * (mh & edu_known)) / S(w * edu_known),
                "man": S(w * (man & emp)) / S(w * emp)}

    st = region_stats(P95)

    # ---------------- robots, employment 1990, instrument
    countries = list(SAMPLE) + ["UK", "DK"]
    emp90 = {c: SIZE[c] * 1000 * 0.5 * base_share / base_share.sum() * rng.uniform(0.7, 1.3, len(IFR)) for c in countries}
    d0 = np.array([ROBOT_INTENSITY[j] for j in IFR])
    ukdk_dd = d0 * rng.uniform(0.8, 2.2, len(IFR)) / 3.6  # change in pooled UK+DK density 1995-2007
    ukdk_d95 = d0 * 0.9 / 3.6
    eta = {c: d0 * rng.normal(0, 0.35, len(IFR)) for c in SAMPLE}
    epl_tilt = d0 * 0.08
    dd = {c: 3.6 * ukdk_dd * rng.uniform(0.6, 1.0) + (EPL[c] - 2.6) * epl_tilt + eta[c] for c in SAMPLE}
    # SBS 1995 numerators (persons) = latent shares x employed persons; three regions confidential (blank)
    employed_persons = st["emp"] * 1000
    # Germany: denominators follow footnote 16 (set below once the Eurostat tables are written)
    blank_regions = set(rng.choice([i for i in range(R) if not de[i]], 3, replace=False))

    # KLEMS: employment 1990 by code; split codes follow country SBS 1995 shares (the pipeline's rule)
    kl = pd.read_csv(os.path.join(CW, "klems_to_ifr.csv"), dtype=str)
    code_of = {}
    for code, g in kl.groupby("code", sort=False):
        for j in g["ifr"]:
            code_of[j] = code
    # 90 has several KLEMS codes: we write it under G (others zero)
    code_of["90"] = "G"

    # ---------------- Eurostat regional tables for Germany (footnote 16)
    P07_cache = {}
    # 2007 targets need exposure and controls first; DE adjustments need 2007 persons. Build exposure first.
    # region industry employment (SBS 1995), persons
    sbs_emp = mix * 0.0  # filled after DE denominators are known

    # ---------------- 2007 cell rates from the structural model
    # Exposure needs shares = SBS / employed persons; we define SBS = mix * employed_persons (non-DE) so shares = mix.
    # For DE, the pipeline's denominator is Eurostat pop x adjusted total rate; we set SBS = mix x that denominator.
    def total_rate(P, idx_mask=None):
        w = P["COEFF"].values
        e = (P["ILOSTAT"].values == 1)
        r = P["r"].values
        return np.bincount(r, weights=w * e, minlength=R) / np.bincount(r, weights=w, minlength=R)

    tr95 = total_rate(P95)
    eu_rows, pop_rows = [], []
    E99 = {}
    de_idx = np.where(de)[0]
    for i in de_idx:
        E99[geo[i]] = round(100 * tr95[i] * rng.uniform(0.99, 1.01), 1)
    wde = P95[P95["r"].isin(de_idx)]
    E99["DE"] = round(100 * (wde["COEFF"] * (wde["ILOSTAT"] == 1)).sum() / wde["COEFF"].sum() * rng.uniform(0.99, 1.01), 1)
    POP99 = {geo[i]: round(st["pop"][i] * rng.uniform(1.0, 1.03), 1) for i in de_idx}  # thousands
    # the pipeline's German 1995 numbers (footnote 16): country shares, Eurostat population, adjusted employed
    de_country = {
        "pop": wde["COEFF"].sum(),
        "emp_rate": (wde["COEFF"] * (wde["ILOSTAT"] == 1)).sum() / wde["COEFF"].sum(),
        "wa": (wde["COEFF"] * (wde["AGE"] <= 62)).sum() / wde["COEFF"].sum(),
        "edu": (wde["COEFF"] * wde["HATLEV1D"].isin(["M", "H"])).sum() / (wde["COEFF"] * (wde["HATLEV1D"] != "")).sum(),
        "man": (wde["COEFF"] * ((wde["NACE1D"] == "D") & (wde["ILOSTAT"] == 1))).sum() / (wde["COEFF"] * (wde["ILOSTAT"] == 1)).sum(),
    }
    ctrl = pd.DataFrame({"geo": geo, "pop_mn": st["pop"] * 1000 / 1e6, "wa_share": st["wa"], "edu_share": st["edu"],
                         "manuf_share": st["man"], "employed_persons": employed_persons})
    for i in (de_idx if not exact else []):
        pop = POP99[geo[i]] * 1000
        ctrl.loc[i, ["pop_mn", "wa_share", "edu_share", "manuf_share", "employed_persons"]] = [
            pop / 1e6, de_country["wa"], de_country["edu"], de_country["man"],
            pop * de_country["emp_rate"] * E99[geo[i]] / E99["DE"]]
    denom = ctrl["employed_persons"].values
    sbs_emp = mix * denom[:, None] * 0.97  # SBS covers slightly less than all employment
    sbs_emp[:, IFR.index("A-B")] = 0.0  # regional SBS has no agriculture
    for i in blank_regions:
        sbs_emp[i] = np.nan
    shares = sbs_emp / denom[:, None]

    # country SBS employment for split weights
    split = {}
    for c in SAMPLE:
        m = (ctry == c)
        split[c] = np.nansum(sbs_emp[m], 0)
    pooled = sum(split.values())
    for c in ("UK", "DK"):
        split[c] = pooled
    # emp90 of split codes: proportional to split weights inside the code (so pipeline's split returns emp90 exactly)
    for c in countries:
        for code, g in kl.groupby("code"):
            js = [IFR.index(j) for j in g["ifr"]]
            if len(js) > 1:
                tot = emp90[c][js].sum()
                wv = split[c][js] / split[c][js].sum()
                emp90[c][js] = tot * wv

    rob95 = {c: d0 * rng.uniform(0.6, 1.4, len(IFR)) * emp90[c] / 1.0 for c in SAMPLE}
    rob07 = {c: rob95[c] + dd[c] * emp90[c] for c in SAMPLE}
    for c in SAMPLE:
        rob07[c] = np.maximum(rob07[c], 0)
    dd_eff = {c: (rob07[c] - rob95[c]) / emp90[c] for c in SAMPLE}
    ukdk_emp = emp90["UK"] + emp90["DK"]
    rob_u95 = ukdk_d95 * ukdk_emp
    rob_u07 = rob_u95 + ukdk_dd * ukdk_emp

    def expo(dens_by_country):
        out = np.full(R, np.nan)
        for i in range(R):
            if i in blank_regions:
                continue
            out[i] = np.sum(shares[i] * dens_by_country[ctry[i]])
        return out

    d_exp = expo(dd_eff)
    iv = expo({c: 3.6 * (rob_u07 - rob_u95) / ukdk_emp for c in SAMPLE})
    endog = expo(eta)

    # ICT capital by KLEMS code (millions of national currency, 2010 prices); Spain blank
    codes = sorted(set(kl["code"]))
    ict = {}
    for c in countries:
        ict[c] = {}
        for code in codes:
            js = [IFR.index(j) for j in kl.loc[kl["code"] == code, "ifr"]]
            e90 = emp90[c][js].sum() if code_of.get(IFR[js[0]]) == code else 0.0
            k95 = rng.uniform(0.2, 1.0) * e90
            k07 = k95 * rng.uniform(1.3, 3.0)
            fx = 9.5373 if c == "SE" else 1.0
            ict[c][code] = (k95 * fx, k07 * fx, e90)
    d_ict = np.full(R, np.nan)
    for i in range(R):
        c = ctry[i]
        if i in blank_regions or c == "ES":
            continue
        tot = 0.0
        for jn, j in enumerate(IFR):
            code = code_of[j]
            k95, k07, e90 = ict[c][code]
            fx = 9.5373 if c == "SE" else 1.0
            if e90 > 0:
                tot += shares[i, jn] * ((k07 - k95) / fx) / e90
        d_ict[i] = tot

    # imports by HS2, then value shares by IFR industry
    hs = pd.read_csv(os.path.join(CW, "hs2_to_ifr.csv"), dtype=str)
    trade = []
    imp_share = {}
    for c in SAMPLE:
        for yr in (1995, 2007):
            for h, j in zip(hs["hs2"], hs["ifr"]):
                wld = rng.uniform(100, 5000) * 1e6
                cn = wld * rng.uniform(0.005, 0.03) * (3.0 if yr == 2007 else 1.0)
                us = wld * rng.uniform(0.03, 0.10) * (0.8 if yr == 2007 else 1.0)
                for pcode, v in (("WLD", wld), ("CHN", cn), ("USA", us)):
                    trade.append({"Classification": "H0", "Year": yr, "Reporter ISO": ISO3[c], "Partner ISO": pcode,
                                  "Commodity Code": h, "Trade Flow": "Import", "Trade Value (US$)": round(v)})
    tr = pd.DataFrame(trade)
    tr = tr.merge(hs.rename(columns={"hs2": "Commodity Code", "ifr": "ifr"}), on="Commodity Code")
    agg = tr.groupby(["Reporter ISO", "ifr", "Partner ISO", "Year"])["Trade Value (US$)"].sum()
    d_imp = {}
    for pc, key in (("CHN", "cn"), ("USA", "us")):
        dens = {}
        for c in SAMPLE:
            v = np.zeros(len(IFR))
            for jn, j in enumerate(IFR):
                try:
                    s07 = agg[(ISO3[c], j, pc, 2007)] / agg[(ISO3[c], j, "WLD", 2007)]
                    s95 = agg[(ISO3[c], j, pc, 1995)] / agg[(ISO3[c], j, "WLD", 1995)]
                    v[jn] = s07 - s95
                except KeyError:
                    v[jn] = 0.0
            dens[c] = v
        d_imp[key] = expo(dens)
    tr.drop(columns=["ifr"]).to_csv(os.path.join(inp, "comtrade_imports.csv"), index=False)

    # ECHP occupations and GMS indices
    isco = ["11", "12", "13", "21", "22", "24", "31", "32", "34", "41", "42", "51", "52", "61", "71", "72", "73", "74", "81", "82", "83", "91", "93"]
    gms = pd.DataFrame({"ISCO2": isco, "RTI": np.round(rng.normal(0, 1, len(isco)), 2),
                        "OFFSHORABILITY": np.round(rng.normal(0, 1, len(isco)), 2)})
    gms.to_csv(os.path.join(inp, "gms_2014_indices.csv"), index=False)
    ech = []
    echp_regions = sorted(set(nuts1)) + ["DE"]
    echp_regions = [n for n in echp_regions if not n.startswith("DE") or n == "DE"]
    for n in echp_regions:
        k = int(rng.integers(60, 200))
        for _ in range(k):
            ech.append({"COUNTRY": n[:2], "REGION": n, "ISCO2": rng.choice(isco), "WEIGHT": round(float(rng.uniform(50, 3000)), 1)})
    ech = pd.DataFrame(ech)
    ech.to_csv(os.path.join(inp, "echp_1995_occupations.csv"), index=False)
    gmap = gms.set_index("ISCO2")
    rti = np.zeros(R)
    off = np.zeros(R)
    for i in range(R):
        n = "DE" if ctry[i] == "DE" else nuts1[i]
        x = ech[ech["REGION"] == n]
        w = x["WEIGHT"].values
        rti[i] = np.dot(w, gmap.loc[x["ISCO2"], "RTI"].values) / w.sum()
        off[i] = np.dot(w, gmap.loc[x["ISCO2"], "OFFSHORABILITY"].values) / w.sum()

    # ---------------- structural model for 2007 rates
    x_ctrl = np.column_stack([np.isin(ctry, ["DE", "FR", "FI", "SE"]).astype(float), ctrl["pop_mn"], ctrl["wa_share"],
                              ctrl["edu_share"], ctrl["manuf_share"], rti, off, d_imp["cn"], d_imp["us"],
                              np.nan_to_num(d_ict)])
    x_ctrl = np.nan_to_num(x_ctrl)  # regions with a blank input: any value, they leave the regressions
    gamma = np.array([0.01, -0.002, 0.05, 0.03, -0.04, -0.004, 0.002, 2.0, -1.0, 0.002])
    k_end, k_noise = (0.0, 0.0) if exact else (0.004, 1.0)
    region_part = 0.02 + BETA * np.nan_to_num(d_exp) + x_ctrl @ gamma + k_end * np.nan_to_num(endog)
    raw07 = p95 + region_part[:, None] + k_noise * rng.normal(0, 0.003, (R, 18))
    p07 = np.clip(raw07, 0.02, 0.98)
    if exact:
        assert np.array_equal(raw07, p07), "exact variant: a 2007 rate was clipped"
    P07 = persons(2007, p07, range(R))
    tr07 = total_rate(P07)

    # Eurostat tables: rates (1999 and 2007) and population (1999) for Germany
    for i in de_idx:
        eu_rows.append((geo[i], 1999, E99[geo[i]]))
        eu_rows.append((geo[i], 2007, round(100 * tr07[i], 1)))
    eu_rows.append(("DE", 1999, E99["DE"]))
    for n in sorted(set(nuts1[i] for i in de_idx)):
        m = [i for i in de_idx if nuts1[i] == n]
        x = P07[P07["r"].isin(m)]
        eu_rows.append((n, 2007, round(100 * (x["COEFF"] * (x["ILOSTAT"] == 1)).sum() / x["COEFF"].sum(), 1)))
    E = {(g, y): v for g, y, v in eu_rows}
    pd.DataFrame([{"DATAFLOW": "ESTAT:LFST_R_LFE2EMPRT(1.0)", "LAST UPDATE": "made up", "freq": "A", "unit": "PC",
                   "sex": "T", "age": "Y_GE15", "geo": g, "TIME_PERIOD": y, "OBS_VALUE": v, "OBS_FLAG": ""}
                  for g, y, v in eu_rows]).to_csv(os.path.join(inp, "eurostat_lfst_r_lfe2emprt.csv"), index=False)
    pd.DataFrame([{"DATAFLOW": "ESTAT:LFST_R_LFSD2POP(1.0)", "LAST UPDATE": "made up", "freq": "A", "unit": "THS_PER",
                   "sex": "T", "age": "Y_GE15", "geo": g, "TIME_PERIOD": 1999, "OBS_VALUE": v, "OBS_FLAG": ""}
                  for g, v in POP99.items()]).to_csv(os.path.join(inp, "eurostat_lfst_r_lfsd2pop.csv"), index=False)

    # ---------------- write LFS files (Germany at country level in 1995, NUTS1 in 2007; old codes in 1995)
    for year, P in ((1995, P95), (2007, P07)):
        g = np.array(geo)[P["r"].values]
        c = ctry[P["r"].values]
        if year == 1995:
            reg = np.array([old95(x)[2:] for x in g])
            if not exact:
                reg[c == "DE"] = "00"
        else:
            reg = np.array([x[2:] for x in g])
            if not exact:
                reg[c == "DE"] = np.array([x[2] + "0" for x in g[c == "DE"]])
        out = pd.DataFrame({"COUNTRY": c, "YEAR": year, "REGION": reg, "SEX": P["SEX"], "AGE": P["AGE"],
                            "HATLEV1D": P["HATLEV1D"], "ILOSTAT": P["ILOSTAT"], "NACE1D": P["NACE1D"],
                            "COEFF": np.round(P["COEFF"].values, 6)})
        out = out.sample(frac=1.0, random_state=seed + year).sort_values(["COUNTRY", "REGION"], kind="stable")
        out.to_csv(os.path.join(inp, "lfs_%d.csv" % year), index=False)

    # ---------------- truth of cell rates (own arithmetic)
    def cell_table(P, keyfun):
        P = P[P["HATLEV1D"] != ""].copy()
        age_of = {code: a for a, codes in AGES.items() for code in codes}
        P["age"] = P["AGE"].map(age_of)
        P["key"] = keyfun(P["r"].values)
        P["we"] = P["COEFF"] * (P["ILOSTAT"] == 1)
        t = P.groupby(["key", "SEX", "age", "HATLEV1D"]).agg(emp=("we", "sum"), pop=("COEFF", "sum"))
        return (t["emp"] / t["pop"]).rename("rate")

    rt = {}
    for year, P in ((1995, P95), (2007, P07)):
        own = cell_table(P, lambda r: np.array(geo)[r])
        hi = cell_table(P, lambda r: np.where(ctry[r] == "DE", "DE" if year == 1995 else np.array(nuts1)[r], "-"))
        rows = []
        for (k, sx, a, e), v in own.items():
            if exact or not k.startswith("DE"):
                rows.append((k, sx, a, e, v))
        for i in (de_idx if not exact else []):
            h = "DE" if year == 1995 else nuts1[i]
            ey = 1999 if year == 1995 else 2007
            ratio = E[(geo[i], ey)] / E[(h, ey)]
            for (k, sx, a, e), v in hi.items():
                if k == h:
                    rows.append((geo[i], sx, a, e, v * ratio))
        rt[year] = pd.DataFrame(rows, columns=["geo", "SEX", "age", "edu", "rate_%d" % year])
    ct = rt[1995].merge(rt[2007], on=["geo", "SEX", "age", "edu"])
    ct["d_emp"] = ct["rate_2007"] - ct["rate_1995"]
    ct.to_csv(os.path.join(truth, "cells_truth.csv"), index=False, float_format="%.12g")

    # ---------------- other input files
    sbs = []
    nc = pd.read_csv(os.path.join(CW, "nace_r1_to_ifr.csv"), dtype=str)
    sbs07 = sbs_emp * rng.uniform(0.6, 1.5, sbs_emp.shape)
    for yr, arr in ((1995, sbs_emp), (2007, sbs07)):
        for i in range(R):
            for jn, j in enumerate(IFR):
                divs = nc.loc[nc["ifr"] == j, "nace_r1"].tolist()
                parts = rng.dirichlet(np.ones(len(divs))) if len(divs) > 1 else np.ones(1)
                for dv, sh in zip(divs, parts):
                    v = arr[i, jn] * sh
                    sbs.append({"DATAFLOW": "ESTAT:SBS_R_NUTS03(1.0)", "LAST UPDATE": "made up", "freq": "A",
                                "indic_sb": "V16110", "nace_r1": dv, "geo": old95(geo[i]) if yr == 1995 else geo[i],
                                "TIME_PERIOD": yr, "OBS_VALUE": "" if np.isnan(v) else repr(float(v)),
                                "OBS_FLAG": "c" if np.isnan(v) else ""})
    pd.DataFrame(sbs).to_csv(os.path.join(inp, "eurostat_sbs_r_nuts03.csv"), index=False)

    ifr = []
    years = list(range(1993, 2015))
    for c in countries:
        for t in years:
            frac = min(max((t - 1995) / 12, -0.2), 1.6)
            if c in SAMPLE:
                stock = rob95[c] + frac * (rob07[c] - rob95[c])
            else:
                share = 0.8 if c == "UK" else 0.2
                stock = share * (rob_u95 + frac * (rob_u07 - rob_u95))
            stock = np.maximum(stock, 0)
            uns = 0.3 * stock.sum()
            for jn, j in enumerate(IFR):
                ifr.append({"country": c, "industry": j, "year": t, "operational_stock": 0.7 * stock[jn],
                            "installations": 0.1 * stock[jn]})
            ifr.append({"country": c, "industry": "99", "year": t, "operational_stock": uns, "installations": 0.1 * uns})
    pd.DataFrame(ifr).to_csv(os.path.join(inp, "ifr_operational_stock.csv"), index=False, float_format="%.10g")

    yrs = ["_%d" % y for y in range(1970, 2008)]
    ke, kc = [], []
    for c in countries:
        for code in codes:
            js = [IFR.index(j) for j in kl.loc[kl["code"] == code, "ifr"] if code_of[j] == code]
            e90 = emp90[c][js].sum() if js else 0.0
            ke.append(dict({"country": KLEMS_C[c], "var": "EMP", "code": code}, **{y: (e90 * (1 + 0.01 * (int(y[1:]) - 1990)) if y != "_1990" else e90) for y in yrs}))
            k95, k07, _ = ict[c][code]
            for var, sh in (("K_IT", 0.6), ("K_CT", 0.4)):
                row = {"country": KLEMS_C[c], "var": var, "code": code}
                for y in yrs:
                    row[y] = ""
                if c != "ES":
                    row["_1995"], row["_2007"] = k95 * sh, k07 * sh
                kc.append(row)
    pd.DataFrame(ke).to_csv(os.path.join(inp, "euklems_emp.csv"), index=False, float_format="%.10g")
    pd.DataFrame(kc).to_csv(os.path.join(inp, "euklems_capital.csv"), index=False, float_format="%.10g")

    epl = []
    for c in countries:
        for t in range(1985, 2014):
            v = EPL[c] + (0.4 if t < 1995 else 0.0) * (1 if c in ("ES", "IT", "SE") else 0.2) - 0.01 * (t - 1985) * (c == "DE")
            epl.append({"COUNTRY": ISO3[c], "Country": c, "SERIES": "EPRC_V1", "Series": "Regular contracts, version 1",
                        "TIME": t, "Time": t, "Value": round(v, 2)})
            epl.append({"COUNTRY": ISO3[c], "Country": c, "SERIES": "EPT_V1", "Series": "Temporary contracts, version 1",
                        "TIME": t, "Time": t, "Value": round(v * 0.7, 2)})
    pd.DataFrame(epl).to_csv(os.path.join(inp, "oecd_epl.csv"), index=False)

    # ---------------- truth of region variables
    pd.DataFrame({"geo": geo, "d_exposure": d_exp, "iv_ukdk": iv, "d_ict": d_ict, "d_imp_cn": d_imp["cn"],
                  "d_imp_us": d_imp["us"], "rti": rti, "offsh": off, "pop_mn": ctrl["pop_mn"],
                  "wa_share": ctrl["wa_share"], "edu_share": ctrl["edu_share"], "manuf_share": ctrl["manuf_share"],
                  "employed_persons": ctrl["employed_persons"]}).to_csv(os.path.join(truth, "regions_truth.csv"),
                                                                       index=False, float_format="%.12g")
    with open(os.path.join(truth, "params.json"), "w") as f:
        json.dump({"beta": BETA, "seed": seed, "regions": R, "blank_regions": sorted(geo[i] for i in blank_regions),
                   "note": "made-up data; not the authors' data"}, f, indent=1)
    print("made-up inputs written:", inp, "regions", R, "persons", len(P95) + len(P07))


if __name__ == "__main__":
    main()
