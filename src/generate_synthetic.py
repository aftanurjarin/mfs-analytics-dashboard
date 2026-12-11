"""
Phase 3: prepare the OFFICIAL data and generate a SYNTHETIC copy (N = 2,500).

Official data: Toma, Syed Idrus & Mahmud (2026), Mendeley Data V1,
DOI 10.17632/hsrjjzj3tx.1  (N = 311 real respondents, Dhaka).

Synthetic data: 2,500 artificial respondents generated FROM the official data.
They are NOT real people. They are used only to demonstrate the dashboard and to
check that the analysis gives stable results. Every synthetic file is labelled.

Method (simple and reproducible, seed = 42):
 1. Demographics: pick an (age group x job) cell with the official cell shares,
    then copy the gender / education / frequency / providers profile of a random
    official respondent from the same cell (10% of the time from the whole sample,
    to add randomness).
 2. Likert items: Gaussian copula.
    - turn each official item into normal scores (rank -> uniform -> z),
    - learn the mean z-score of each cell (shrunk toward 0 for small cells)
      and the covariance of what is left (the residual correlation of items),
    - draw new z-scores = cell mean + multivariate normal noise,
    - turn z back into 1-7 answers using each item's official distribution.
    This keeps each item's 1-7 distribution, the correlations between items, and
    the group differences, while every synthetic row is new.
 3. A raw copy gets a few simple errors (6 gender label variants, 6 blank
    answers, 5 duplicate rows) so the cleaning step can be demonstrated.

Outputs (data/):
  mfs_official_raw.csv            official data, CSV copy of the Excel file
  mfs_synthetic_2500_raw.csv      SYNTHETIC, with injected errors (2,505 rows)
  synthetic_validation.csv        official vs synthetic comparison
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, f_oneway, chi2_contingency

rng = np.random.default_rng(42)
N_SYN = 2500

RAW_XLSX = "data/raw/MFS_Switching_Behavior_Dataset_Bangladesh.xlsx"
RENAME = {
    "Gender": "gender",
    "Age Range": "age_group",
    "Education": "education",
    "Job": "job",
    "Do you use any mobile Banking Service?": "uses_mfs",
    "How frequently have You been using this service?": "frequency",
    "Which mobile banking service(s) do you use?": "providers",
}
CONSTRUCTS = ["IQ", "SQ", "SEQ", "SAT", "EoU", "SI", "TC", "SC", "SWC", "IL", "SWI"]

# ---------------------------------------------------------------- official data
off = pd.read_excel(RAW_XLSX)
off.to_csv("data/mfs_official_raw.csv", index=False, encoding="utf-8")

o = off.rename(columns=RENAME).copy()
o["age_group"] = o["age_group"].str.replace("–", "-").str.replace(" ", "")
o["age_group"] = o["age_group"].replace({"Above32": "Above 32"})
o["job"] = o["job"].str.strip()
items = [c for c in o.columns if c.rstrip("0123456789") in CONSTRUCTS]
print("Official:", o.shape, "| items:", len(items))

# ------------------------------------------------------------ 1. demographics
profile_cols = ["gender", "education", "frequency", "providers"]
cell_counts = o.groupby(["age_group", "job"]).size()
cells = cell_counts.index.tolist()
cell_p = (cell_counts / cell_counts.sum()).values

pick = rng.choice(len(cells), size=N_SYN, p=cell_p)
rows = []
for k in pick:
    age, job = cells[k]
    pool = o[(o.age_group == age) & (o.job == job)]
    if rng.random() < 0.10:          # extra randomness: any respondent
        pool = o
    donor = pool.iloc[rng.integers(len(pool))]
    rows.append({"age_group": age, "job": job,
                 **{c: donor[c] for c in profile_cols}, "uses_mfs": "Yes"})
syn = pd.DataFrame(rows)

# ------------------------------------------------- 2. Likert via Gaussian copula
X = o[items].to_numpy(dtype=float)
n = len(X)
# normal scores (average ranks keep ties together)
U = (pd.DataFrame(X).rank(method="average").to_numpy() - 0.5) / n
Z = norm.ppf(U)

cell_id = o.groupby(["age_group", "job"]).ngroup().to_numpy()
cell_key = o.groupby(["age_group", "job"]).ngroup().index  # unused, keeps clarity
key_of = {c: i for i, c in enumerate(o.groupby(["age_group", "job"]).groups.keys())}

SHRINK = 10                                   # small cells move toward overall mean
mu = {}
resid = np.zeros_like(Z)
for c, i in key_of.items():
    m = cell_id == i
    nc = m.sum()
    mu[c] = Z[m].mean(axis=0) * nc / (nc + SHRINK)
    resid[m] = Z[m] - mu[c]
cov = np.cov(resid, rowvar=False)

syn_mu = np.vstack([mu[(a, j)] for a, j in zip(syn.age_group, syn.job)])
Zs = syn_mu + rng.multivariate_normal(np.zeros(len(items)), cov, size=N_SYN)
# rescale to unit variance so the official marginal distribution is matched
Zs = (Zs - Zs.mean(axis=0)) / Zs.std(axis=0)
Us = norm.cdf(Zs)

for j, col in enumerate(items):
    cdf = o[col].value_counts(normalize=True).sort_index().cumsum()
    levels, cuts = cdf.index.to_numpy(), cdf.to_numpy()
    syn[col] = levels[np.searchsorted(cuts, Us[:, j], side="left").clip(0, len(levels) - 1)]

syn.insert(0, "respondent_id", [f"SYN{i:04d}" for i in range(1, N_SYN + 1)])
syn["data_type"] = "SYNTHETIC"
syn = syn[["respondent_id", "gender", "age_group", "education", "job", "uses_mfs",
           "frequency", "providers"] + items + ["data_type"]]

# ------------------------------------------------------------- 3. validation
def scores(d):
    out = d.copy()
    for k in CONSTRUCTS:
        out[k] = d[[c for c in items if c.rstrip("0123456789") == k]].mean(axis=1)
    return out

os_, ss_ = scores(o), scores(syn)
val = []
for col in ["gender", "age_group", "job", "frequency"]:
    po = os_[col].value_counts(normalize=True)
    ps = ss_[col].value_counts(normalize=True)
    for lvl in po.index:
        val.append(["share", f"{col}={lvl}", po[lvl], ps.get(lvl, 0)])
for k in CONSTRUCTS:
    val.append(["mean", k, os_[k].mean(), ss_[k].mean()])
    val.append(["sd", k, os_[k].std(), ss_[k].std()])
for g in ["age_group", "job"]:
    for k in ["SAT", "SWI"]:
        po = f_oneway(*[d[k] for _, d in os_.groupby(g)]).pvalue
        ps = f_oneway(*[d[k] for _, d in ss_.groupby(g)]).pvalue
        val.append(["anova_p", f"{k} by {g}", po, ps])
    po = chi2_contingency(pd.crosstab(os_[g], os_["frequency"]))[1]
    ps = chi2_contingency(pd.crosstab(ss_[g], ss_["frequency"]))[1]
    val.append(["chi2_p", f"frequency by {g}", po, ps])
co = os_[CONSTRUCTS].corr().to_numpy()
cs = ss_[CONSTRUCTS].corr().to_numpy()
iu = np.triu_indices(len(CONSTRUCTS), 1)
val.append(["corr", "mean |difference| of construct correlations",
            0.0, float(np.abs(co[iu] - cs[iu]).mean())])
val = pd.DataFrame(val, columns=["check", "item", "official", "synthetic"])
val["difference"] = val["synthetic"] - val["official"]
val.round(4).to_csv("data/synthetic_validation.csv", index=False)
print(val.round(3).to_string())

# -------------------------------------------- 4. raw copy with realistic errors
raw = syn.copy()
# error 1: gender written in different ways ("male", "F")
idx = rng.choice(len(raw), 6, replace=False)
raw.loc[idx, "gender"] = raw.loc[idx, "gender"].map({"Male": "male", "Female": "F"})
# error 2: a few blank answers
for col in ["SAT2", "SWI1", "EoU3"]:
    raw.loc[rng.choice(len(raw), 2, replace=False), col] = np.nan
# error 3: 5 duplicate rows (same respondent entered twice)
raw = pd.concat([raw, raw.sample(5, random_state=1)], ignore_index=True)
raw = raw.sample(frac=1, random_state=2).reset_index(drop=True)
raw.to_csv("data/mfs_synthetic_2500_raw.csv", index=False, encoding="utf-8")
print("Synthetic raw:", raw.shape, "| missing cells:", int(raw.isna().sum().sum()),
      "| duplicates:", int(raw.duplicated().sum()))
