"""Build the region-by-demographic-cell file of Chiacchio, Petropoulos and Pichler (2018), from the inputs the paper names.

Every step cites its place in the paper. Every open choice is read from settings.json. No number of the paper is used here.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

INPUT_FILES = {
    "regions": "nuts2006_regions.csv",
    "nuts_changes": "nuts_changes.csv",
    "lfs_1995": "lfs_1995.csv",
    "lfs_2007": "lfs_2007.csv",
    "eurostat_rates": "eurostat_lfst_r_lfe2emprt.csv",
    "eurostat_pop": "eurostat_lfst_r_lfsd2pop.csv",
    "sbs": "eurostat_sbs_r_nuts03.csv",
    "ifr": "ifr_operational_stock.csv",
    "klems_emp": "euklems_emp.csv",
    "klems_cap": "euklems_capital.csv",
    "comtrade": "comtrade_imports.csv",
    "epl": "oecd_epl.csv",
    "echp": "echp_1995_occupations.csv",
    "gms": "gms_2014_indices.csv",
}


def load_settings(path=None):
    path = path or os.path.join(HERE, "settings.json")
    with open(path) as f:
        raw = json.load(f)
    return {k: v["value"] for k, v in raw.items() if not k.startswith("_")}


def read_inputs(folder):
    missing = [f for f in INPUT_FILES.values() if not os.path.exists(os.path.join(folder, f))]
    if missing:
        sys.exit("Stop: input files missing in %s: %s" % (folder, ", ".join(missing)))
    dt = {"REGION": str, "HATLEV1D": str, "NACE1D": str, "COUNTRY": str, "geo": str, "nace_r1": str,
          "industry": str, "code": str, "ISCO2": str, "Commodity Code": str, "old": str, "new": str}
    out = {}
    for k, f in INPUT_FILES.items():
        out[k] = pd.read_csv(os.path.join(folder, f), dtype=dt, keep_default_na=False, na_values=[""])
    return out


def crosswalk(name):
    return pd.read_csv(os.path.join(HERE, "crosswalks", name), dtype=str)


# ---------------------------------------------------------------- regions

def sample_regions(d, s):
    """116 NUTS2 regions of six countries (p. 12). Regions listed in settings 'exclude_regions' are left out."""
    r = d["regions"]
    r = r[(r["LEVL_CODE"] == 2) & (r["CNTR_CODE"].isin(s["countries"]))].copy()
    r = r[~r["NUTS_ID"].isin(s.get("exclude_regions", []))]
    r = r.rename(columns={"NUTS_ID": "geo", "CNTR_CODE": "country"})[["geo", "country"]]
    r["nuts1"] = r["geo"].str[:3]
    return r.sort_values("geo").reset_index(drop=True)


def recode(codes, d):
    """NUTS changes between 1995 and 2007 (p. 13): old codes mapped to the codes of the sample."""
    m = dict(zip(d["nuts_changes"]["old"], d["nuts_changes"]["new"]))
    return codes.map(lambda c: m.get(c, c))


# ---------------------------------------------------------------- employment cells (p. 9, p. 13, Table 1 note 1)

def lfs_geo(df, s):
    lev = s["lfs_region_level"]
    out = []
    for c, reg, y in zip(df["COUNTRY"], df["REGION"], df["YEAR"]):
        n = lev.get(c, {}).get(str(y), 2)
        out.append(c + (reg[: n] if n < 2 else reg) if n > 0 else c)
    return pd.Series(out, index=df.index)


def lfs_prepare(df, s, d):
    df = df.copy()
    df["geo"] = lfs_geo(df, s)
    if int(df["YEAR"].iloc[0]) == s["years"][0]:
        df["geo"] = recode(df["geo"], d)
    age_of = {code: g for g, codes in s["age_groups"].items() for code in codes}
    df["age"] = df["AGE"].map(age_of)
    df["edu"] = df["HATLEV1D"].where(df["HATLEV1D"].isin(s["education_codes"]))
    df["employed"] = df["ILOSTAT"].isin(s["employed_ilostat"]).astype(float)
    df["w"] = df["COEFF"].astype(float) if s["lfs_weighted"] else 1.0
    return df


def cell_rates(df):
    """Employment rate of each geo x sex x age x education cell: employed over population, LFS weights."""
    c = df.dropna(subset=["age", "edu"])
    g = c.assign(we=c["w"] * c["employed"]).groupby(["geo", "SEX", "age", "edu"])
    t = g.agg(pop=("w", "sum"), emp=("we", "sum"), n=("w", "size")).reset_index()
    t["rate"] = t["emp"] / t["pop"]
    return t


def eurostat_rate(d, geo, year):
    e = d["eurostat_rates"]
    e = e[(e["sex"] == "T") & (e["age"] == "Y_GE15") & (e["unit"] == "PC")]
    v = e[(e["geo"] == geo) & (e["TIME_PERIOD"] == year)]["OBS_VALUE"]
    return float(v.iloc[0]) if len(v) else np.nan


def employment_cells(d, s, regions):
    """Cell rates for 1995 and 2007 by NUTS2 region; footnote 16 adjustment for Germany."""
    years = s["years"]
    rates = {}
    for y in years:
        lf = lfs_prepare(d["lfs_%d" % y], s, d)
        t = cell_rates(lf)
        parts = [t[t["geo"].isin(regions["geo"])]]
        if s["german_adjust"] == "total_ratio":
            lev = s["lfs_region_level"].get("DE", {}).get(str(y), 2)
            if lev < 2:
                ey = s["german_eurostat_years"][str(y)]
                for geo in regions.loc[regions["country"] == "DE", "geo"]:
                    higher = geo[: 2 + lev]
                    hc = t[t["geo"] == higher].copy()
                    ratio = eurostat_rate(d, geo, ey) / eurostat_rate(d, higher, ey)
                    hc["rate"] = hc["rate"] * ratio
                    hc["geo"] = geo
                    parts.append(hc)
        rates[y] = pd.concat(parts)[["geo", "SEX", "age", "edu", "rate", "n", "pop"]]
    a, b = years
    m = rates[a].merge(rates[b], on=["geo", "SEX", "age", "edu"], suffixes=("_%d" % a, "_%d" % b), how="inner")
    m = m[(m["n_%d" % a] >= s["cell_min_n"]) & (m["n_%d" % b] >= s["cell_min_n"])]
    m["d_emp"] = m["rate_%d" % b] - m["rate_%d" % a]
    return m


# ---------------------------------------------------------------- region controls from LFS 1995 (p. 10, p. 14, Table 1)

def lfs_controls(d, s, regions):
    y = s["years"][0]
    lf = lfs_prepare(d["lfs_%d" % y], s, d)
    lf = lf.dropna(subset=["age"])
    unit = s["lfs_coeff_unit_persons"]
    rows = []
    geos = sorted(set(lf["geo"]))
    for geo in geos:
        x = lf[lf["geo"] == geo]
        w = x["w"]
        known = x["edu"].notna()
        base = x if s["education_share_base"] == "population" else x[x["employed"] == 1]
        bk = base["edu"].notna()
        rows.append({
            "geo": geo,
            "pop_persons": float((x["COEFF"].astype(float)).sum() * unit),
            "employed_persons": float((x["COEFF"].astype(float) * x["employed"]).sum() * unit),
            "wa_share": float(w[x["AGE"].isin(s["working_age_codes"])].sum() / w.sum()),
            "edu_share": float(base["w"][bk & base["edu"].isin(["M", "H"])].sum() / base["w"][bk].sum()),
            "manuf_share": float((x["w"] * x["employed"])[x["NACE1D"].isin(s["manufacturing_nace"])].sum()
                                 / (x["w"] * x["employed"]).sum()),
            "emp_rate_total": float((x["w"] * x["employed"]).sum() / w.sum()),
        })
    c = pd.DataFrame(rows).set_index("geo")
    out = []
    lev = s["lfs_region_level"].get("DE", {}).get(str(y), 2)
    for geo, ctry in zip(regions["geo"], regions["country"]):
        if geo in c.index:
            r = c.loc[geo].to_dict()
        elif ctry == "DE" and lev < 2 and geo[: 2 + lev] in c.index:
            # Germany 1995: shares of the higher level; population of the region from Eurostat (1999, first year
            # published); employed = population x footnote-16 adjusted total rate. Our choice: the paper is silent.
            h = c.loc[geo[: 2 + lev]].to_dict()
            ey = s["german_eurostat_years"][str(y)]
            pe = d["eurostat_pop"]
            pe = pe[(pe["geo"] == geo) & (pe["TIME_PERIOD"] == ey) & (pe["sex"] == "T") & (pe["age"] == "Y_GE15")]
            pop = float(pe["OBS_VALUE"].iloc[0]) * 1000 if len(pe) else np.nan
            ratio = eurostat_rate(d, geo, ey) / eurostat_rate(d, geo[: 2 + lev], ey)
            r = dict(h, pop_persons=pop, employed_persons=pop * h["emp_rate_total"] * ratio)
        else:
            r = {k: np.nan for k in c.columns}
        r["geo"] = geo
        out.append(r)
    o = pd.DataFrame(out)
    o["pop_mn"] = o["pop_persons"] / 1e6
    return o


# ---------------------------------------------------------------- exposure to robots (equation 5, p. 12)

def ifr_robots(d, s):
    """Robots by country, IFR industry and year; unclassified units allocated in proportion to classified ones (p. 12)."""
    f = d["ifr"].copy()
    f["value"] = f[s["robots_measure"]].astype(float)
    un = s["ifr_unspecified_code"]
    cl = f[f["industry"] != un].copy()
    u = f[f["industry"] == un].groupby(["country", "year"])["value"].sum()
    tot = cl.groupby(["country", "year"])["value"].transform("sum")
    add = cl.set_index(["country", "year"]).index.map(lambda k: u.get(k, 0.0))
    cl["robots"] = cl["value"] + np.where(tot > 0, cl["value"] / tot, 0.0) * np.asarray(add, dtype=float)
    return cl[["country", "industry", "year", "robots"]]


def sbs_shares_numerator(d, s, regions):
    """Region x IFR industry employment in 1995 from regional SBS (footnote 13)."""
    sb = d["sbs"]
    sb = sb[(sb["indic_sb"] == "V16110") & (sb["TIME_PERIOD"] == s["years"][0])].copy()
    sb["geo"] = recode(sb["geo"], d)
    cw = crosswalk("nace_r1_to_ifr.csv")
    sb = sb.merge(cw, on="nace_r1", how="inner")
    has = sb.groupby("geo")["OBS_VALUE"].apply(lambda v: v.notna().any())
    sb["OBS_VALUE"] = sb["OBS_VALUE"].fillna(0.0)
    e = sb.groupby(["geo", "ifr"])["OBS_VALUE"].sum().unstack("ifr").reindex(columns=s["ifr_industries"]).fillna(0.0)
    e = e.loc[e.index.isin(has[has].index)]
    return e.reindex(regions["geo"])


def klems_by_ifr(d, s, frame, var_list, year_cols, split_weights):
    """EU KLEMS country x code values mapped to IFR industries; a code covering several IFR industries is split by
    split_weights[country][ifr] (1995 SBS employment of the country)."""
    k = frame[frame["var"].isin(var_list)].copy()
    k["country"] = k["country"].map(s["klems_country"])
    k = k.dropna(subset=["country"])
    cw = crosswalk("klems_to_ifr.csv")
    k = k[k["code"].isin(cw["code"])]  # one row per country, variable and code (no merge: split codes would double)
    out = []
    for (ctry, code), g in k.groupby(["country", "code"]):
        targets = cw.loc[cw["code"] == code, "ifr"].tolist()
        sw = split_weights.get(ctry, {})
        wts = np.array([sw.get(t, 0.0) for t in targets], dtype=float)
        wts = wts / wts.sum() if wts.sum() > 0 else np.ones(len(targets)) / len(targets)
        vals = g.groupby("var")[year_cols].sum(min_count=1).sum(min_count=1)
        for t, w in zip(targets, wts):
            out.append(dict({"country": ctry, "ifr": t}, **{c: vals[c] * w for c in year_cols}))
    return pd.DataFrame(out).groupby(["country", "ifr"])[year_cols].sum(min_count=1)


def exposure(d, s, regions, controls):
    y0, y1 = s["years"]
    dy = "_%d" % s["denominator_year"]
    num = sbs_shares_numerator(d, s, regions)
    if s["region_total_employment"] == "lfs":
        tot = controls.set_index("geo")["employed_persons"].reindex(regions["geo"])
        # Guard (second check): German regions take persons from Eurostat, the others LFS weights times
        # lfs_coeff_unit_persons. A wrong unit puts the two groups on scales a thousand times apart.
        rat = (num.sum(axis=1) / tot).replace([np.inf, -np.inf], np.nan).dropna()
        if len(rat) and not 0.05 <= float(rat.median()) <= 5:
            raise SystemExit("Regional SBS persons over LFS employed persons has median %.3g, far from one. Check the "
                             "unit of the LFS weight COEFF (settings lfs_coeff_unit_persons)." % float(rat.median()))
    else:
        tot = num.sum(axis=1)
    shares = num.div(tot, axis=0)
    # split weights for KLEMS codes that cover several IFR industries: country SBS 1995; UK and DK: pooled sample
    ctry_of = dict(zip(regions["geo"], regions["country"]))
    nb = num.copy()
    nb["country"] = [ctry_of[g] for g in nb.index]
    sw_c = nb.groupby("country").sum()
    split = {c: sw_c.loc[c].to_dict() for c in sw_c.index}
    pooled = sw_c.sum().to_dict()
    for c in s["instrument_countries"]:
        split[c] = pooled
    emp90 = klems_by_ifr(d, s, d["klems_emp"], ["EMP"], [dy], split)[dy]  # thousands of persons
    rb = ifr_robots(d, s).pivot_table(index=["country", "industry"], columns="year", values="robots", aggfunc="sum")
    rb.index.names = ["country", "ifr"]
    dens = (rb[y1] - rb[y0]).div(emp90.reindex(rb.index))  # robots per 1000 workers, change 1995-2007

    def region_exposure(ctry_dens):
        out = {}
        for geo in regions["geo"]:
            c = ctry_of[geo]
            v = ctry_dens.get(c)
            if v is None or shares.loc[geo].isna().all():
                out[geo] = np.nan
                continue
            sh = shares.loc[geo]
            vv = v.reindex(sh.index)
            out[geo] = float((sh * vv).sum(min_count=1)) if vv.notna().any() else np.nan
        return pd.Series(out)

    own = {c: dens.xs(c, level="country") for c in s["countries"] if c in dens.index.get_level_values(0)}
    d_exp = region_exposure(own)

    ic = s["instrument_countries"]
    if s["ukdk_combine"] == "pooled":
        r_u = sum(rb.xs(c, level="country") for c in ic)
        e_u = sum(emp90.xs(c, level="country") for c in ic)
        dens_u = (r_u[y1] - r_u[y0]) / e_u
        lev_u = r_u.div(e_u, axis=0)
    else:
        dens_u = sum(dens.xs(c, level="country") for c in ic) / len(ic)
        lev_u = sum(rb.xs(c, level="country").div(emp90.xs(c, level="country"), axis=0) for c in ic) / len(ic)
    factor = s["ukdk_factor"]
    if factor == "fitted":
        # footnote 10: minimise the sum of absolute deviations of sectoral robot densities 1995-2007
        r_s = sum(rb.xs(c, level="country") for c in s["countries"])
        e_s = sum(emp90.xs(c, level="country") for c in s["countries"])
        lev_s = r_s.div(e_s, axis=0)
        cols = [c for c in lev_s.columns if y0 <= c <= y1]
        a = lev_s[cols].values.ravel()
        b = lev_u.reindex(lev_s.index)[cols].values.ravel()
        ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
        ratio, wts = a[ok] / b[ok], np.abs(b[ok])
        o = np.argsort(ratio)
        cw_ = np.cumsum(wts[o])
        factor = float(ratio[o][np.searchsorted(cw_, cw_[-1] / 2)])
    iv = region_exposure({c: dens_u * factor for c in s["countries"]})

    # ICT capital (equation 6): million 2010 euros per 1000 workers
    ycols = ["_%d" % y0, "_%d" % y1]
    cap = klems_by_ifr(d, s, d["klems_cap"], s["klems_ict_vars"], ycols, split)
    for c, cur in s["ict_currency"].items():
        if cur == "SEK" and c in cap.index.get_level_values(0):
            cap.loc[c] = (cap.loc[c] / s["sek_per_eur_2010"]).values
    dcap = (cap[ycols[1]] - cap[ycols[0]]).div(emp90.reindex(cap.index))
    d_ict = region_exposure({c: dcap.xs(c, level="country") for c in s["countries"]
                             if c in dcap.index.get_level_values(0)})

    # imports (p. 13-14): value share, change 1995-2007, allocated by 1995 employment shares
    ct = d["comtrade"].copy()
    ct = ct[ct["Trade Flow"] == "Import"]
    ct["country"] = ct["Reporter ISO"].map(s["iso3_to_iso2"])
    ct["hs2"] = ct["Commodity Code"].str.zfill(2)
    ct = ct.merge(crosswalk("hs2_to_ifr.csv"), on="hs2", how="inner")
    v = ct.groupby(["country", "ifr", "Partner ISO", "Year"])["Trade Value (US$)"].sum()
    P = s["import_partners"]
    imp = {}
    for key in ("china", "us"):
        p = v.xs(P[key], level="Partner ISO")
        if s["import_measure"] == "bdvr":
            sh = p / v.xs(P["world"], level="Partner ISO").reindex(p.index)
        else:
            sh = p / p.groupby(["country", "Year"]).transform("sum")
        sh = sh.unstack("Year")
        dsh = (sh[y1] - sh[y0])
        imp[key] = region_exposure({c: dsh.xs(c, level="country") for c in s["countries"]
                                    if c in dsh.index.get_level_values(0)})

    reg = pd.DataFrame({"geo": regions["geo"].values,
                        "d_exposure": d_exp.reindex(regions["geo"]).values,
                        "iv_ukdk": iv.reindex(regions["geo"]).values,
                        "d_ict": d_ict.reindex(regions["geo"]).values,
                        "d_imp_cn": imp["china"].reindex(regions["geo"]).values,
                        "d_imp_us": imp["us"].reindex(regions["geo"]).values})
    return reg, shares, factor


# ---------------------------------------------------------------- routine and offshoring indices (p. 14)

def occupation_indices(d, s, regions):
    e = d["echp"].copy()
    e["REGION"] = recode(e["REGION"], d)
    g = d["gms"]
    e = e.merge(g, on="ISCO2", how="inner")
    out = {}
    for geo in regions["geo"]:
        cands = [r for r in set(e["REGION"]) if geo.startswith(r)]
        if not cands:
            out[geo] = (np.nan, np.nan)
            continue
        x = e[e["REGION"] == max(cands, key=len)]
        w = x["WEIGHT"].astype(float)
        if s["occupation_index_weighting"] == "employment_weighted_mean":
            out[geo] = (float((w * x["RTI"]).sum() / w.sum()), float((w * x["OFFSHORABILITY"]).sum() / w.sum()))
        else:
            out[geo] = (float(x["RTI"].mean()), float(x["OFFSHORABILITY"].mean()))
    return pd.DataFrame([{"geo": k, "rti": v[0], "offsh": v[1]} for k, v in out.items()])


# ---------------------------------------------------------------- EPL (p. 11)

def epl(d, s):
    e = d["epl"]
    e = e[e["SERIES"] == s["epl_series"]].copy()
    e["country"] = e["COUNTRY"].map(s["iso3_to_iso2"])
    p = e.pivot_table(index="country", columns="TIME", values="Value")
    a, b = s["epl_change_years"]
    return pd.DataFrame({"country": p.index, "epl1990": p[s["epl_level_year"]].values, "d_epl": (p[b] - p[a]).values})


# ---------------------------------------------------------------- all

def build(folder, s):
    d = read_inputs(folder)
    regions = sample_regions(d, s)
    cells = employment_cells(d, s, regions)
    controls = lfs_controls(d, s, regions)
    reg, shares, factor = exposure(d, s, regions, controls)
    occ = occupation_indices(d, s, regions)
    ep = epl(d, s)
    r = regions.merge(controls, on="geo", how="left").merge(reg, on="geo", how="left").merge(occ, on="geo", how="left")
    r = r.merge(ep, on="country", how="left")
    r["north"] = r["country"].isin(s["north_countries"]).astype(float)
    cells = cells.merge(r, on="geo", how="inner")
    counts = {"regions": len(regions), "possible_cells": len(regions) * 18, "cells_with_outcome": len(cells),
              "regions_with_exposure": int(r["d_exposure"].notna().sum()), "ukdk_factor": factor}
    return cells, r, counts
