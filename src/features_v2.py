"""Feature builder v2. Ideas from public notebook "Breasts and Hope" / "Clinical Cox + Domain Ranks" (Apache-2.0):
timing of diagnosis and prior therapy, baseline vs first follow-up values. New here: clinical endocrine-resistance flags,
line-of-therapy, disease-free interval, ECOG/QoL deterioration flags, and grouping of columns by how stable their meaning is
between registry and trial patients."""
import numpy as np, pandas as pd

DAY = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
VARS = {"VS": ["WEIGHT", "SYSBP", "DIABP", "HRTRATE"], "ECOG": ["ECOG"], "ECG": ["QTCFTIME", "EGHEARTRAT"],
        "QS1": ["SCORE1", "SCORE2", "SCORE3"], "QS2": ["SCORE4", "SCORE5"]}
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")


def _long(df, dcol, vcols, pre):
    out = {}
    df = df.sort_values(["USUBJID", dcol])
    for v in vcols:
        d = df[["USUBJID", dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby("USUBJID")[v]
        out[f"{pre}{v}_first"] = g.first(); out[f"{pre}{v}_last"] = g.last()
        out[f"{pre}{v}_min"] = g.min(); out[f"{pre}{v}_max"] = g.max(); out[f"{pre}{v}_mean"] = g.mean()
        x = d[dcol].astype(float); y = d[v].astype(float)
        S = pd.DataFrame({"USUBJID": d.USUBJID, "x": x, "y": y, "xx": x * x, "xy": x * y}).groupby("USUBJID").agg(
            n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        out[f"{pre}{v}_slope"] = ((S.n * S.sxy - S.sx * S.sy) / den.where(den > 1e-9)) * 30
        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000 + z[dcol]))
        base = early.sort_values(["USUBJID", "k"]).groupby("USUBJID")[v].first()
        late = d[d[dcol] >= 56].groupby("USUBJID")[v].last()
        out[f"{pre}{v}_base"] = base; out[f"{pre}{v}_late"] = late; out[f"{pre}{v}_dlate"] = late - base
    return pd.DataFrame(out)


def build(base, tabs):
    b = base.set_index("USUBJID"); F = pd.DataFrame(index=b.index)
    F["p_age"] = b.AGEGROUP; F["p_meno"] = b.MENOSTAT
    F["p_stageinit"] = b.STAGEINIT; F["p_stagebsl"] = b.STAGEBSL
    F["p_denovo"] = (b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna())
    F["p_dx_days"] = -b.STAGEINITDAY
    F["p_logdx"] = np.log1p(np.clip(-b.STAGEINITDAY, 0, None))
    F["p_meta"] = b.META; F["p_loc"] = b.LOC
    for k in range(1, 7): F[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    F["p_nmeta"] = b[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1, min_count=1)
    for k in range(1, 4): F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD != 99); F["p_grade_unk"] = (b.HISTGRAD == 99).astype(float)
    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float); F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    for k in range(1, 5): F[f"p_ther{k}"] = b[f"THERAPY{k}"]
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"): F[f"rec_{c}"] = b[c]
    sp = [c for c in b.columns if c.startswith(SPARSE)]
    F = pd.concat([F, b[sp].fillna(0).add_prefix("sp_")], axis=1)
    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}
    for t, vs in VARS.items():
        df = tabs[t].copy()
        if not len(df): continue
        if t == "ECG": df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)
        F = F.join(_long(df, DAY[t], [v for v in vs if v in df], pre[t]))
        F[f"n_{t}"] = df.groupby("USUBJID").size().reindex(F.index).fillna(0)
    if len(tabs["VS"]):
        h = tabs["VS"].groupby("USUBJID").HEIGHT.median()
        F["v_bmi"] = F.get("v_WEIGHT_base", F.get("v_WEIGHT_first")) / (h.reindex(F.index) / 100) ** 2
        F["v_wpct"] = 100 * F.v_WEIGHT_dlate / F.v_WEIGHT_base
    if "e_ECOG_last" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())
        F["e_ge2"] = (F.e_ECOG_max >= 2).astype(float).where(F.e_ECOG_max.notna())
    for s, good in (("SCORE1", 1), ("SCORE2", 1), ("SCORE3", -1), ("SCORE4", -1), ("SCORE5", 1)):
        c = f"q_{s}_dlate"
        if c in F:   # clinically meaningful deterioration: >=10 points in the bad direction
            F[f"q_{s}_det10"] = ((good * F[c]) <= -10).astype(float).where(F[c].notna())
    # prior systemic therapy
    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["m_n"] = g.size(); F["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7): F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()
        for k in (1, 2, 3): F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()
        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()
        F["m_resp_pd"] = (m.PTMEDBRESP == 4).groupby(m.USUBJID).sum()
        F["m_resp_best"] = g.PTMEDBRESP.min()
        F["m_last_end"] = -g.PTMEDENDDAY.max(); F["m_first_start"] = -g.PTMEDSTARTDAY.min(); F["m_last_start"] = -g.PTMEDSTARTDAY.max()
        F["m_recent_met"] = ((m.PTMEDSET == 3) & (m.PTMEDSTARTDAY > -730)).groupby(m.USUBJID).sum()
        # NEW: line of therapy in the advanced setting, and endocrine-resistance style flags:
        # progression on, or relapse within 12 months of the end of, adjuvant therapy (ESO-ESMO ABC definition, approximated)
        adj = m[m.PTMEDSET == 1]
        adj_end = adj.groupby("USUBJID").PTMEDENDDAY.max()
        F["m_adj_any"] = (adj.groupby("USUBJID").size() > 0).astype(float)
        F["m_adj_gap"] = (-adj_end).reindex(F.index)                     # days from end of adjuvant to baseline
        F["m_relapse_lt12m"] = (F.m_adj_gap < 365).astype(float).where(F.m_adj_gap.notna())
        F["m_relapse_lt24m"] = (F.m_adj_gap < 730).astype(float).where(F.m_adj_gap.notna())
        F["m_prog_on_adj"] = ((m.PTMEDSET == 1) & (m.PTMEDREAS == 1)).groupby(m.USUBJID).sum()
        F["m_line"] = 1 + (m.PTMEDSET == 3).groupby(m.USUBJID).sum()
    r = tabs["PriorRAD"]
    if len(r):
        g = r.groupby("USUBJID")
        F["r_n"] = g.size(); F["r_last_end"] = -g.RADIOENDDAY.max()
        for k in range(1, 7): F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()
        F["r_recent"] = (r.RADIOENDDAY > -180).groupby(r.USUBJID).sum()
    s = tabs["PriorSUR"]
    if len(s):
        g = s.groupby("USUBJID")
        F["s_n"] = g.size(); F["s_last"] = -g.SURGERYDAY.max(); F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()
    zero = [c for c in F.columns if c.startswith(("m_n", "m_cls", "m_set", "m_reas", "m_resp_pd", "m_recent", "m_prog_on", "m_adj_any",
                                                  "r_n", "r_loc", "r_recent", "s_n", "s_resid"))]
    F[zero] = F[zero].fillna(0)
    if "m_line" in F: F["m_line"] = F.m_line.fillna(1)
    # NEW: disease-free interval proxy = diagnosis to baseline when not de novo
    F["p_dfi"] = F.p_dx_days.where(F.p_denovo == 0)
    return F.astype(float)


def usable(F, min_nonzero=10):
    keep = []
    for c in F.columns:
        x = F[c]
        if x.nunique(dropna=True) <= 1: continue
        if (x.fillna(0) != x.fillna(0).mode().iloc[0]).sum() < min_nonzero: continue
        keep.append(c)
    return keep


def groups(cols):
    return {"schedule": [c for c in cols if c.startswith("n_")],
            "sparse": [c for c in cols if c.startswith("sp_")],
            "recording": [c for c in cols if c.startswith(("sp_", "rec_"))]}
