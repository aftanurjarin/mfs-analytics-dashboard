#!/usr/bin/env python
# coding: utf-8

# # Mobile Financial Service Use, Satisfaction and Switching Intention by Age Group and Occupation in Dhaka, Bangladesh
# 
# **Course:** Accounting Research Project, Daffodil International University
# **Assignment title:** #53, "Mobile Financial Service Use by Age Group or Occupation"
# 
# **Research question (RQ):** *How do mobile financial service usage frequency, satisfaction and switching intention differ across age groups and occupations in Dhaka?*
# 
# | Supporting question | Test used |
# |---|---|
# | SQ1: Does usage frequency (and the number of providers used) vary by age group and occupation? | Crosstab, chi-square |
# | SQ2: Do satisfaction, ease of use and service quality differ across groups? | One-way ANOVA, Kruskal-Wallis |
# | SQ3: Does switching intention differ across groups, and which perceptions are related to it? | ANOVA, correlation, OLS regression |
# | SQ4: Does the 2,500-row synthetic data reproduce the official patterns? | Side-by-side comparison |
# 
# **Data**
# - **Official (real) data:** Toma, T. R., Syed Idrus, S. Z. S., & Mahmud, I. (2026). *Survey dataset on mobile financial service (MFS) switching behavior in Bangladesh.* Mendeley Data, V1. https://doi.org/10.17632/hsrjjzj3tx.1
#   - 311 MFS users in and around Dhaka, collected by convenience sampling through Google Forms and paper forms; 7-point Likert scale; DIU ERC approval ERC/DoR/20260611.
# - **Synthetic data (N = 2,500):** generated from the official data by `src/generate_synthetic.py` (seed 42). **These are not real people.** They are used only to demonstrate the dashboard and to check that the results are stable. All conclusions come from the official data.
# 
# > Correlation or group difference does not prove causation. The data are cross-sectional and self-reported.
# 
# The notebook follows the six class steps: **1 Data Load → 2 Overview → 3 Cleaning → 4 EDA → 5 Preprocessing & Tests → 6 Visualization.**

# ## Step 1: Data Load

# In[1]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 60)
os.makedirs("figures", exist_ok=True)
os.makedirs("data", exist_ok=True)

# In Colab, the files are read from GitHub; on a local computer, from the data folder.
GITHUB = "https://raw.githubusercontent.com/aftanurjarin/mfs-analytics-dashboard/main/data/"

def load(name):
    local = os.path.join("data", name)
    return pd.read_csv(local) if os.path.exists(local) else pd.read_csv(GITHUB + name)

official_raw = load("mfs_official_raw.csv")
synthetic_raw = load("mfs_synthetic_2500_raw.csv")
print("Official data :", official_raw.shape)
print("Synthetic data:", synthetic_raw.shape)


# ## Step 2: Overview

# In[2]:


official_raw.head()


# In[3]:


official_raw.iloc[:, :7].info()


# In[4]:


demo_cols = ["Gender", "Age Range", "Education", "Job",
             "How frequently have You been using this service?"]
for col in demo_cols:
    print(official_raw[col].value_counts().to_string(), "\n")


# In[5]:


# The 43 Likert items (1 = strongly disagree ... 7 = strongly agree)
official_raw.iloc[:, 7:].describe().T[["mean", "std", "min", "max"]].round(2).head(12)


# **What we see.** The official file has 311 rows and 50 columns: 7 profile/usage questions and 43 Likert items. Column names are long survey questions, the age labels contain a special dash character, and the providers column holds several names in one cell (for example "bKash, Nagad"). These issues are fixed in Step 3.

# ## Step 3: Cleaning

# ### 3.1 Official data

# In[6]:


RENAME = {
    "Gender": "gender",
    "Age Range": "age_group",
    "Education": "education",
    "Job": "job",
    "Do you use any mobile Banking Service?": "uses_mfs",
    "How frequently have You been using this service?": "frequency",
    "Which mobile banking service(s) do you use?": "providers",
}
CONSTRUCTS = {"IQ": "Information quality", "SQ": "System quality",
              "SEQ": "Service encounter quality", "SAT": "Satisfaction",
              "EoU": "Ease of use", "SI": "Social influence",
              "TC": "Transition cost", "SC": "Sunk cost",
              "SWC": "Switching cost", "IL": "Information literacy",
              "SWI": "Switching intention"}

official = official_raw.rename(columns=RENAME)
official["age_group"] = (official["age_group"].str.replace("\u2013", "-")
                         .str.replace(" ", "").replace({"Above32": "Above 32"}))
items = [c for c in official.columns if c.rstrip("0123456789") in CONSTRUCTS]

print("Missing values :", official.isna().sum().sum())
print("Duplicate rows :", official.duplicated().sum())
print("Likert range   :", official[items].min().min(), "to", official[items].max().max())
print("Age groups     :", sorted(official["age_group"].unique()))


# **Reverse-coded items check.** The dataset README says EoU1, IL1 and IL2 are negatively worded and should be reversed (8 − x). If the stored values were still raw, these items would correlate *negatively* with the other items of the same construct.

# In[7]:


print(official[["EoU1", "EoU2", "EoU3", "EoU4"]].corr().round(2).iloc[0])
print("Mean of EoU items as stored:", official[["EoU1","EoU2","EoU3","EoU4"]].mean(axis=1).mean().round(3),
      "| authors' published EoU mean = 5.185")


# EoU1 correlates **positively** with EoU2-EoU4. The stored values also reproduce the authors' published EoU mean (5.185). This shows the shared file already contains the reversed scores, so **we use the items as stored**. Reversing them again would be wrong. This is reported as a limitation.

# ### 3.2 Synthetic data

# In[8]:


synthetic = synthetic_raw.copy()
print("Before cleaning:", synthetic.shape)
print("Gender labels  :", synthetic["gender"].value_counts().to_dict())
print("Missing values :", synthetic.isna().sum()[synthetic.isna().sum() > 0].to_dict())
print("Duplicate rows :", synthetic.duplicated().sum())


# In[9]:


# 1) one spelling for gender
synthetic["gender"] = synthetic["gender"].replace({"male": "Male", "F": "Female"})
# 2) remove duplicate rows (same respondent entered twice)
synthetic = synthetic.drop_duplicates().reset_index(drop=True)
# 3) fill the few blank answers with the item median (a typical answer)
for col in items:
    synthetic[col] = synthetic[col].fillna(synthetic[col].median())

print("After cleaning :", synthetic.shape)
print("Gender labels  :", synthetic["gender"].value_counts().to_dict())
print("Missing values :", synthetic.isna().sum().sum())


# ### 3.3 Provider dummies and construct scores (both datasets)

# In[10]:


AGE_ORDER = ["18-22", "23-27", "28-32", "Above 32"]
JOB_ORDER = ["Student", "Service Holder", "Business", "Others"]
FREQ_ORDER = ["Daily", "Weekly", "Monthly", "Occasionally"]
MAIN_PROVIDERS = ["bKash", "Nagad", "Rocket", "Upay"]

def prepare(df):
    df = df.copy()
    lists = df["providers"].str.split(",").apply(lambda xs: [x.strip() for x in xs])
    for p in MAIN_PROVIDERS:
        df["uses_" + p] = lists.apply(lambda xs: int(p in xs))
    df["n_providers"] = lists.apply(len)
    df["multi_provider"] = (df["n_providers"] > 1).astype(int)
    for k in CONSTRUCTS:
        df[k] = df[[c for c in items if c.rstrip("0123456789") == k]].mean(axis=1)
    df["age_group"] = pd.Categorical(df["age_group"], AGE_ORDER, ordered=True)
    df["job"] = pd.Categorical(df["job"], JOB_ORDER)
    df["frequency"] = pd.Categorical(df["frequency"], FREQ_ORDER, ordered=True)
    return df

official = prepare(official)
synthetic = prepare(synthetic)
official.to_csv("data/mfs_official_clean.csv", index=False)
synthetic.to_csv("data/mfs_synthetic_2500_clean.csv", index=False)
print("Saved clean files:", official.shape, synthetic.shape)
official[["age_group", "job", "frequency", "n_providers"] + list(CONSTRUCTS)].head()


# ## Step 4: Exploratory Data Analysis (official data, N = 311)

# ### 4.1 Reliability of each construct (Cronbach's alpha)

# In[11]:


def cronbach_alpha(block):
    block = block.to_numpy(dtype=float)
    k = block.shape[1]
    return k / (k - 1) * (1 - block.var(axis=0, ddof=1).sum() / block.sum(axis=1).var(ddof=1))

rel = pd.DataFrame({
    "construct": list(CONSTRUCTS.values()),
    "items": [len([c for c in items if c.rstrip("0123456789") == k]) for k in CONSTRUCTS],
    "alpha": [cronbach_alpha(official[[c for c in items if c.rstrip("0123456789") == k]]) for k in CONSTRUCTS],
    "mean": [official[k].mean() for k in CONSTRUCTS],
    "sd": [official[k].std() for k in CONSTRUCTS],
}, index=list(CONSTRUCTS)).round(3)
print(rel.to_string())


# **Interpretation.** Ten of the eleven constructs have Cronbach's alpha above 0.70, the usual cut-off, so their items measure the same idea consistently. Information literacy is just below (0.698), which is acceptable for an exploratory study. Users are clearly positive about MFS: satisfaction averages 5.28 and system quality 5.39 on the 1-7 scale. Switching intention is the lowest score (3.90), which means that on average users lean slightly *against* switching provider.

# ### 4.2 Sample profile

# In[12]:


print(pd.crosstab(official["age_group"], official["job"], margins=True).to_string())


# **Interpretation.** The sample is young and student-heavy: half are 18-22 and 53% are students. Age and occupation overlap strongly. 126 of the 156 respondents aged 18-22 are students, and 44 of the 51 respondents aged 28 or above are service holders. Any age difference may therefore partly be an occupation difference, and vice versa. The groups aged 28-32 (n = 31), above 32 (n = 20) and Others (n = 15) are small, so their results are less precise.

# ### 4.3 Usage frequency by age group and occupation (row %)

# In[13]:


freq_age = pd.crosstab(official["age_group"], official["frequency"], normalize="index").mul(100).round(1)
freq_job = pd.crosstab(official["job"], official["frequency"], normalize="index").mul(100).round(1)
print(freq_age.to_string(), "\n")
print(freq_job.to_string())


# ### 4.4 Providers

# In[14]:


prov = official[["uses_" + p for p in MAIN_PROVIDERS]].mean().mul(100).round(1)
prov.index = MAIN_PROVIDERS
print("Share of users (%):", prov.to_dict())
print("Use more than one provider (%):", round(official["multi_provider"].mean() * 100, 1))
print(official.groupby("job", observed=True)[["n_providers", "multi_provider"]].mean().round(2).to_string())


# ### 4.5 Mean perceptions by age group and occupation

# In[15]:


key = ["SAT", "EoU", "SQ", "SEQ", "SWI", "SC", "SWC", "IL"]
print(official.groupby("age_group", observed=True)[key].mean().round(2).to_string(), "\n")
print(official.groupby("job", observed=True)[key].mean().round(2).to_string())


# **Interpretation.** Satisfaction and ease of use are high (about 5 out of 7) in every group, and the gaps are small. The clearest difference is in **switching intention**. The 28-32 group (3.04) is much lower than the other age groups (about 4.0), and service holders (3.56) are lower than business people (4.33). The 28-32 group also reports the lowest sunk cost and switching cost, so their low switching intention does not come from feeling 'locked in'. It looks like settled loyalty.

# ## Step 5: Preprocessing and Hypothesis Tests (official data)

# - **H1:** usage frequency is associated with age group / occupation (chi-square test of independence).
# - **H2:** satisfaction differs across age groups / occupations (one-way ANOVA; Kruskal-Wallis as a non-parametric check; η² as effect size).
# - **H3:** switching intention differs across age groups / occupations (same tests).
# - **H4:** switching intention is related to perceptions, controlling for age and occupation (OLS regression).
# 
# Significance level: α = 0.05.

# In[16]:


def chi_square(df, group):
    table = pd.crosstab(df[group], df["frequency"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))   # Cramer's V
    return chi2, dof, p, v

def compare_groups(df, var, group):
    samples = [g[var].values for _, g in df.groupby(group, observed=True)]
    F, p = stats.f_oneway(*samples)
    H, p_kw = stats.kruskal(*samples)
    grand = df[var].mean()
    eta2 = sum(len(s) * (s.mean() - grand) ** 2 for s in samples) / ((df[var] - grand) ** 2).sum()
    return F, p, H, p_kw, eta2

def test_table(df):
    rows = []
    for group in ["age_group", "job"]:
        chi2, dof, p, v = chi_square(df, group)
        rows.append(["H1", "Usage frequency", group, f"chi2({dof}) = {chi2:.2f}", p, np.nan, f"V = {v:.2f}"])
        for h, var in [("H2", "SAT"), ("H2", "EoU"), ("H3", "SWI")]:
            F, p, H, p_kw, eta2 = compare_groups(df, var, group)
            rows.append([h, CONSTRUCTS[var], group, f"F = {F:.2f}", p, p_kw, f"eta2 = {eta2:.3f}"])
    out = pd.DataFrame(rows, columns=["H", "variable", "by", "statistic", "p", "p (Kruskal)", "effect size"])
    out["significant (p<.05)"] = np.where(out["p"] < 0.05, "Yes", "No")
    return out

tests_official = test_table(official)
print(tests_official.round(3).to_string(index=False))


# **Interpretation.**
# 
# - **H1 is not supported.** Usage frequency is not significantly associated with age group (p = .198) or occupation (p = .356), and Cramér's V is about 0.10, a very weak effect. MFS is used at a similar rhythm by all groups, mostly weekly.
# - **H2 is not supported.** Satisfaction and ease of use do not differ significantly across age groups (p = .061 and .052, close to the cut-off) or across occupations (p = .32 and .33).
# - **H3 is supported for both grouping variables.** Switching intention differs by age group (F = 3.67, p = .013; Kruskal-Wallis p = .039) and by occupation (F = 2.81, p = .039). The occupation result is borderline under Kruskal-Wallis (p = .057).
# - The effect sizes are small (η² = 0.035 and 0.027). Age group or occupation alone explains only about 3% of the variation in switching intention.

# ### Which groups differ? (post-hoc Tukey HSD for switching intention)

# In[17]:


from statsmodels.stats.multicomp import pairwise_tukeyhsd
for group in ["age_group", "job"]:
    print(pairwise_tukeyhsd(official["SWI"], official[group].astype(str)).summary(), "\n")


# **Interpretation.** For age, the significant pairs are 28-32 vs 18-22 (difference −0.95, p = .008) and 28-32 vs 23-27 (−0.93, p = .016). Users aged 28-32 are about one scale point less willing to switch than younger users. For occupation, no single pair passes the strict Tukey correction. The largest gaps are service holders vs business (−0.77, p = .060) and service holders vs students (−0.45, p = .094). The overall occupation difference therefore comes mainly from service holders being less willing to switch.

# ### H4: What is related to switching intention? (OLS regression)

# In[18]:


print(official[list(CONSTRUCTS)].corr()["SWI"].drop("SWI").sort_values().round(2).to_string())


# In[19]:


ols = smf.ols("SWI ~ SAT + EoU + SI + TC + SC + SWC + IL + C(age_group) + C(job)",
              data=official.assign(age_group=official["age_group"].astype(str),
                                   job=official["job"].astype(str))).fit()
print(ols.summary().tables[0])
print(ols.summary().tables[1])


# **Interpretation (H4: partly supported).** The model explains 38.7% of the variation in switching intention (adjusted R² = 0.36; F = 14.4, p < .001).
# 
# - **Satisfaction** (b = −0.22, p = .039) and **ease of use** (b = −0.24, p = .037) are *negatively* related. Users who are happier and find the app easier are less willing to switch, as theory expects.
# - **Information literacy** (b = +0.76, p < .001) and **sunk cost** (b = +0.37, p < .001) are *positively* related. Users who feel better informed may be more aware of alternatives. The positive sunk-cost link is unexpected and may reflect heavier, more involved users who compare services.
# - **Switching cost, transition cost and social influence** are not significant once the other variables are included.
# - After controlling for perceptions, **service holders** still show lower switching intention than business users (b = −0.59, p = .025). The age differences are no longer significant, which suggests that the 28-32 gap is largely explained by occupation and perceptions.
# 
# These are associations, not causes.

# ### SQ4: Does the synthetic data reproduce the official results?

# In[20]:


tests_synthetic = test_table(synthetic)
compare = tests_official[["H", "variable", "by", "p", "significant (p<.05)"]].copy()
compare["p (synthetic)"] = tests_synthetic["p"].values
compare["significant (synthetic)"] = tests_synthetic["significant (p<.05)"].values
print(compare.round(4).to_string(index=False))

means = pd.DataFrame({"official": official[list(CONSTRUCTS)].mean(),
                      "synthetic": synthetic[list(CONSTRUCTS)].mean()}).round(2)
means["difference"] = (means["synthetic"] - means["official"]).round(2)
print("\n", means.T.to_string())


# **Interpretation (SQ4).** The synthetic data reproduce the official construct means almost exactly (all differences are 0.01 or less). The key official findings also appear in the synthetic data: switching intention differs by age and by occupation, and satisfaction does not differ by age. However, with N = 2,500, several very small differences that were *not* significant in the official data become 'significant' (for example usage frequency, p < .001). This is a sample-size effect, not a new finding. It shows why the synthetic data are used only for the dashboard and the stability check, and why the conclusions rely on the official N = 311 data.

# ## Step 6: Visualization

# Each chart has a title, axis labels and an interpretation. Charts use the official data unless the title says otherwise.

# In[21]:


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
official["age_group"].value_counts().reindex(AGE_ORDER).plot.bar(ax=axes[0], color="#2e75b6")
official["job"].value_counts().reindex(JOB_ORDER).plot.bar(ax=axes[1], color="#2f8f5b")
axes[0].set(title="Respondents by age group", xlabel="Age group (years)", ylabel="Number of respondents")
axes[1].set(title="Respondents by occupation", xlabel="Occupation", ylabel="Number of respondents")
for ax in axes:
    ax.tick_params(axis="x", rotation=0)
    for bar in ax.patches:
        ax.annotate(int(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10)
fig.suptitle("Sample profile of MFS users (official data, N = 311)", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig1_sample_profile.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 1).** Most respondents are young (18-22: 156; 23-27: 104) and students (164) or service holders (99). Respondents above 28 and in business or other jobs are few. Group comparisons are therefore most reliable for students, service holders and the two younger age groups.

# In[22]:


colors = ["#1f4e79", "#2e75b6", "#9dc3e6", "#d9d9d9"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
freq_age.plot.bar(stacked=True, ax=axes[0], color=colors, legend=False)
freq_job.plot.bar(stacked=True, ax=axes[1], color=colors)
axes[0].set(title="By age group", xlabel="Age group (years)", ylabel="Share of respondents (%)")
axes[1].set(title="By occupation", xlabel="Occupation", ylabel="")
for ax in axes:
    ax.tick_params(axis="x", rotation=0)
axes[1].legend(title="Usage frequency", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.suptitle("How often MFS is used, by age group and occupation", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig2_frequency.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 2).** Weekly use is the most common pattern in every group (about 40-58%). Daily use is highest among respondents above 32 (40%), and business owners have the largest 'occasional' share (24%). These visual differences are not statistically significant (chi-square p > .19), so MFS use frequency is broadly similar across age groups and occupations.

# In[23]:


prov_job = official.groupby("job", observed=True)[["uses_" + p for p in MAIN_PROVIDERS]].mean().mul(100)
prov_job.columns = MAIN_PROVIDERS
ax = prov_job.plot.bar(figsize=(10, 4.8), color=["#e2136e", "#f6921e", "#8c3494", "#2e75b6"])
ax.set(title="Share of users of each MFS provider, by occupation",
       xlabel="Occupation", ylabel="Share of respondents using provider (%)")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Provider")
plt.tight_layout(); plt.savefig("figures/fig3_providers.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 3).** bKash dominates in every occupation: about 95% of respondents use it. Nagad (47%) and Rocket (34%) are mainly used *in addition to* bKash, and 55% of users hold more than one MFS. Multi-homing is common across groups, which makes switching easy in practice: the user already has the alternative app.

# In[24]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
sns.barplot(data=official, x="age_group", y="SAT", order=AGE_ORDER, errorbar=("ci", 95),
            color="#2e75b6", ax=axes[0])
sns.barplot(data=official, x="job", y="SAT", order=JOB_ORDER, errorbar=("ci", 95),
            color="#2f8f5b", ax=axes[1])
axes[0].set(title="By age group", xlabel="Age group (years)", ylabel="Mean satisfaction (1-7)")
axes[1].set(title="By occupation", xlabel="Occupation", ylabel="")
for ax in axes:
    ax.set_ylim(1, 7)
    ax.axhline(4, color="grey", ls="--", lw=1)
fig.suptitle("Satisfaction with MFS by age group and occupation (bars = 95% CI)", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig4_satisfaction.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 4).** Mean satisfaction is well above the neutral midpoint (4) in all groups, between 4.9 and 5.5. The 28-32 group and 'Others' are slightly lower, but the 95% confidence intervals overlap. The differences are not significant (age p = .061; occupation p = .320). Satisfaction with MFS is high and broadly shared.

# In[25]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
sns.barplot(data=official, x="age_group", y="SWI", order=AGE_ORDER, errorbar=("ci", 95),
            color="#c55a11", ax=axes[0])
sns.barplot(data=official, x="job", y="SWI", order=JOB_ORDER, errorbar=("ci", 95),
            color="#7030a0", ax=axes[1])
axes[0].set(title="By age group", xlabel="Age group (years)", ylabel="Mean switching intention (1-7)")
axes[1].set(title="By occupation", xlabel="Occupation", ylabel="")
for ax in axes:
    ax.set_ylim(1, 7)
    ax.axhline(4, color="grey", ls="--", lw=1)
fig.suptitle("Intention to switch MFS provider by age group and occupation (bars = 95% CI)", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig5_switching.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 5).** Switching intention is around the neutral midpoint for most groups, but clearly lower for the 28-32 age group (3.04) and for service holders (3.56). Business users show the highest intention (4.33). These differences are statistically significant (age p = .013; occupation p = .039). For MFS providers, the main churn risk lies among younger users and business users rather than salaried users in their late twenties to early thirties.

# In[26]:


corr = official[list(CONSTRUCTS)].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
            cbar_kws={"label": "Pearson r"}, ax=ax, annot_kws={"size": 8})
ax.grid(False)
ax.set(title="Correlation between MFS perception constructs (official data)",
       xlabel="Construct", ylabel="Construct")
plt.tight_layout(); plt.savefig("figures/fig6_correlation.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 6).** The quality constructs (information, system and service quality) correlate strongly with satisfaction and ease of use. Switching intention correlates most with sunk cost (r = .50), information literacy (r = .50) and switching cost (r = .44). It is almost unrelated to system quality (r = −.04). Some predictors are correlated with each other, so the regression (Fig. 7) is needed to see their separate links.

# In[27]:


coef = ols.params.drop("Intercept")
ci = ols.conf_int().drop("Intercept")
labels = [n.replace("C(age_group)[T.", "Age ").replace("C(job)[T.", "Job: ").replace("]", "") for n in coef.index]
labels = [CONSTRUCTS.get(l, l) for l in labels]
order = np.argsort(coef.values)
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#c00000" if p < 0.05 else "#7f7f7f" for p in ols.pvalues.drop("Intercept").values[order]]
ax.hlines(range(len(coef)), ci[0].values[order], ci[1].values[order], color=colors, lw=2)
ax.scatter(coef.values[order], range(len(coef)), color=colors, zorder=3)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(range(len(coef)), [labels[i] for i in order])
ax.set(title="What is related to switching intention? (OLS, 95% CI; red = p < .05)",
       xlabel="Coefficient (change in switching intention, 1-7 scale)", ylabel="Predictor")
plt.tight_layout(); plt.savefig("figures/fig7_regression.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 7).** Red points are significant (p < .05). Information literacy and sunk cost have the largest positive links with switching intention. Satisfaction, ease of use and being a service holder have negative links. All age-group dummies cross zero, so age is not significant once perceptions and occupation are held constant.

# In[28]:


long = pd.concat([
    official.groupby("job", observed=True)["SWI"].mean().rename("Official (N=311)"),
    synthetic.groupby("job", observed=True)["SWI"].mean().rename("Synthetic (N=2,500)")], axis=1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
long.plot.bar(ax=axes[0], color=["#1f4e79", "#9dc3e6"])
axes[0].set(title="Switching intention by occupation", xlabel="Occupation", ylabel="Mean switching intention (1-7)")
axes[0].tick_params(axis="x", rotation=0)
axes[0].set_ylim(1, 7)
means[["official", "synthetic"]].plot.bar(ax=axes[1], color=["#1f4e79", "#9dc3e6"])
axes[1].set(title="Mean of every construct", xlabel="Construct", ylabel="Mean score (1-7)")
axes[1].tick_params(axis="x", rotation=0)
axes[1].set_ylim(1, 7)
axes[1].legend(["Official (N=311)", "Synthetic (N=2,500)"])
fig.suptitle("Official vs synthetic data: the synthetic sample keeps the official patterns", fontweight="bold")
plt.tight_layout(); plt.savefig("figures/fig8_official_vs_synthetic.png", dpi=200, bbox_inches="tight"); plt.show()


# **Interpretation (Fig. 8).** The synthetic sample (N = 2,500) closely follows the official data. Every construct mean matches within 0.01, and the occupation pattern of switching intention (lowest for service holders, highest for business) is preserved, slightly smoothed. This confirms that the synthetic data are suitable for the dashboard demo. They are artificial, however, and are not used as evidence.

# ## Answer to the research question

# **RQ: How do MFS usage frequency, satisfaction and switching intention differ across age groups and occupations in Dhaka?**
# 
# - **Usage frequency (SQ1):** no meaningful difference. Weekly use dominates in every group, bKash is used by about 95% of respondents, and 55% use more than one provider.
# - **Satisfaction and ease of use (SQ2):** high in all groups (about 5 out of 7), with no significant difference by age or occupation.
# - **Switching intention (SQ3):** this is where groups differ. Users aged 28-32 and service holders are the least willing to switch; younger users and business users are the most willing. Within each group, users who are more satisfied and find MFS easier to use are less willing to switch, while users with higher information literacy and sunk cost are more willing.
# - **Synthetic check (SQ4):** the 2,500-row synthetic sample reproduces the official means and main patterns, so the dashboard demo is faithful. Conclusions still rest on the official data.
# 
# **Comparison with earlier studies.**
# 
# | Earlier study | Their finding | Our finding |
# |---|---|---|
# | Hassan et al. 2022 (L3), Dhaka, N = 218 | Effort expectancy was **not** significant for adoption intention | Ease of use **is** significantly related to *switching* intention (b = −0.24): ease matters for keeping users rather than attracting them |
# | Ahmed et al. 2025 (L5), N = 405 | Service quality and reputation drive switching and loyalty | Satisfaction lowers switching intention (b = −0.22), but system quality alone is not related (r = −.04) |
# | Venkatesh et al. 2003 (L7) | Age moderates technology acceptance | Age differences exist but disappear after controlling for occupation and perceptions |
# | Global Findex 2021 (L1) | 29% of Bangladeshi adults hold mobile money | In this urban sample, bKash reaches 95% of users and multi-homing is the norm (55%) |
# 
# **Practical meaning.** MFS providers in Dhaka should focus retention efforts on young users and business users, who are the most willing to switch. Improving ease of use and satisfaction is associated with lower switching intention.

# ## Limitations
# 1. **Convenience sample from Dhaka.** The 311 respondents are not a random sample of Bangladesh, so results may not generalise to rural users or to the whole country.
# 2. **Small groups.** Some groups are small (Above 32: n = 20; Others: n = 15; 28-32: n = 31), so their means have wide confidence intervals.
# 3. **Age and occupation overlap.** Most students are 18-22 and most older respondents are service holders, so the two effects cannot be fully separated.
# 4. **Cross-sectional, self-reported data.** Group differences and correlations do not prove causation.
# 5. **Reverse-coded items.** EoU1, IL1 and IL2 were used as stored because the evidence shows they were already reversed. If they were not, the ease-of-use and information-literacy scores would change slightly.
# 6. **Synthetic data are artificial.** The 2,500 synthetic rows copy the official patterns and add no new information. With N = 2,500, small differences become "significant", so they are not used for conclusions.
