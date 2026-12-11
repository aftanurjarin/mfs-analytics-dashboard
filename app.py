"""
MFS Analytics Dashboard
Mobile Financial Service use, satisfaction and switching intention
by age group and occupation in Dhaka, Bangladesh.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats

st.set_page_config(page_title="MFS Analytics Dashboard", page_icon="📊", layout="wide")

DATA = Path(__file__).parent / "data"
AGE_ORDER = ["18-22", "23-27", "28-32", "Above 32"]
JOB_ORDER = ["Student", "Service Holder", "Business", "Others"]
FREQ_ORDER = ["Daily", "Weekly", "Monthly", "Occasionally"]
PROVIDERS = ["bKash", "Nagad", "Rocket", "Upay"]
CONSTRUCTS = {"SAT": "Satisfaction", "EoU": "Ease of use", "IQ": "Information quality",
              "SQ": "System quality", "SEQ": "Service encounter quality",
              "SI": "Social influence", "TC": "Transition cost", "SC": "Sunk cost",
              "SWC": "Switching cost", "IL": "Information literacy",
              "SWI": "Switching intention"}
GROUPS = {"Age group": "age_group", "Occupation": "job", "Gender": "gender"}

# colours (same family as the report and slides)
NAVY, TEAL, GREY, LIGHT = "#1b2a41", "#0f6e7a", "#6b7280", "#f3f5f8"
FREQ_COLORS = ["#1b2a41", "#2e5e8c", "#8fb3d1", "#d7dce2"]          # ordered: daily -> occasionally
PROVIDER_COLORS = ["#1d6fd6", "#e06a22", "#0a9a7e", "#d19a00"]      # categorical, CVD-checked
FONT = dict(family="Source Sans Pro, Arial, sans-serif", size=13, color="#1f2937")
PLOT_CONFIG = {"displayModeBar": False}

st.markdown("""
<style>
h1 {font-size: 2.1rem !important; line-height: 1.15 !important;}
[data-testid="stMetricValue"] {font-size: 1.9rem;}
[data-testid="stMetricLabel"] p {font-size: 0.9rem; color: #4b5563;}
.finding {background: #f3f5f8; border: 1px solid #d7dce2; border-radius: 10px; padding: 16px 18px; height: 100%;}
.finding h4 {margin: 0 0 6px 0; color: #1b2a41; font-size: 1.05rem;}
.finding p {margin: 0; color: #374151; font-size: 0.95rem;}
.finding .tag {display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 2px 8px;
               border-radius: 10px; margin-bottom: 8px;}
.yes {background: #d9eef0; color: #0f6e7a;} .no {background: #e5e7eb; color: #4b5563;}
.footer {color: #6b7280; font-size: 0.85rem; border-top: 1px solid #e5e7eb; padding-top: 12px; margin-top: 28px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load(name):
    df = pd.read_csv(DATA / name)
    df["age_group"] = pd.Categorical(df["age_group"], AGE_ORDER, ordered=True)
    df["job"] = pd.Categorical(df["job"], JOB_ORDER)
    df["frequency"] = pd.Categorical(df["frequency"], FREQ_ORDER, ordered=True)
    return df


def order_of(col):
    return {"age_group": AGE_ORDER, "job": JOB_ORDER, "gender": ["Male", "Female"]}[col]


def label_of(col):
    return [k for k, v in GROUPS.items() if v == col][0]


def fmt_p(p):
    if p is None or pd.isna(p):
        return "test needs 2+ groups"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def style(fig, height=400):
    fig.update_layout(template="plotly_white", font=FONT, height=height,
                      margin=dict(l=10, r=10, t=50, b=10), title_font=dict(size=15, color=NAVY),
                      hoverlabel=dict(font_size=13))
    return fig


def mean_ci(df, group, var):
    """Mean, 95% confidence interval and n of `var` for each group."""
    g = df.groupby(group, observed=True)[var].agg(["mean", "std", "count"]).reindex(order_of(group))
    g["ci"] = 1.96 * g["std"] / np.sqrt(g["count"])
    return g.dropna(subset=["mean"]).reset_index()


def anova(df, group, var):
    samples = [s[var].values for _, s in df.groupby(group, observed=True) if len(s) > 1]
    if len(samples) < 2:
        return None, None
    return stats.f_oneway(*samples)


def anova_text(df, group, var):
    F, p = anova(df, group, var)
    if F is None:
        return "Not enough groups for a test."
    verdict = "**differs significantly**" if p < 0.05 else "**does not differ significantly**"
    return (f"{CONSTRUCTS[var]} {verdict} by {label_of(group).lower()} "
            f"(one-way ANOVA: F = {F:.2f}, {fmt_p(p)}).")


def bar_with_ci(df, group, var, title, color=TEAL):
    g = mean_ci(df, group, var)
    fig = go.Figure(go.Bar(
        x=g[group].astype(str), y=g["mean"], marker_color=color,
        text=[f"{m:.2f}" for m in g["mean"]], textposition="outside", cliponaxis=False,
        error_y=dict(type="data", array=g["ci"], color="#9ca3af", thickness=1.2, width=4),
        customdata=np.stack([g["ci"], g["count"]], axis=1),
        hovertemplate="%{x}<br>Mean: %{y:.2f}<br>95% CI: ±%{customdata[0]:.2f}"
                      "<br>n = %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=4, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(title=title, yaxis=dict(title=f"Mean {CONSTRUCTS[var].lower()} (1-7)", range=[1, 7.3]),
                      xaxis_title=label_of(group), bargap=0.5)
    return style(fig)


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## MFS Analytics")
st.sidebar.caption("Mobile financial services in Dhaka, Bangladesh")
source = st.sidebar.radio("Dataset", ["Official data (N = 311)", "Synthetic demo (N = 2,500)"])
is_official = source.startswith("Official")
df_all = load("mfs_official_clean.csv" if is_official else "mfs_synthetic_2500_clean.csv")

st.sidebar.markdown("### Filters")
ages = st.sidebar.multiselect("Age group", AGE_ORDER, AGE_ORDER)
jobs = st.sidebar.multiselect("Occupation", JOB_ORDER, JOB_ORDER)
genders = st.sidebar.multiselect("Gender", ["Male", "Female"], ["Male", "Female"])
df = df_all[df_all["age_group"].isin(ages) & df_all["job"].isin(jobs) & df_all["gender"].isin(genders)]

st.sidebar.divider()
st.sidebar.caption(
    "**Data source:** Toma, Syed Idrus & Mahmud (2026), Mendeley Data, "
    "doi:10.17632/hsrjjzj3tx.1 (CC BY 4.0). The synthetic data are generated from it and are "
    "**not real people**.")

# ---------------------------------------------------------------- header
st.title("Mobile Financial Service Use by Age Group and Occupation")
st.markdown("**Research question:** *How do mobile financial service usage frequency, satisfaction "
            "and switching intention differ across age groups and occupations in Dhaka?*")
if is_official:
    st.info("You are viewing the **official** survey data: 311 real MFS users in and around Dhaka (2026).")
else:
    st.warning("You are viewing **SYNTHETIC demo data**: 2,500 artificial respondents generated from the "
               "official data. Use it to explore the dashboard, not as evidence. With N = 2,500, even tiny "
               "differences become statistically significant.")

if len(df) < 10:
    st.error("Too few respondents match the filters. Please select more groups.")
    st.stop()

# ---------------------------------------------------------------- KPI cards
k = st.columns(6)
k[0].metric("Respondents", f"{len(df):,}", border=True)
k[1].metric("Satisfaction", f"{df['SAT'].mean():.2f} / 7", border=True,
            help="Average of 4 satisfaction items (1 = strongly disagree, 7 = strongly agree)")
k[2].metric("Switching", f"{df['SWI'].mean():.2f} / 7", border=True,
            help="Average of 3 items on intention to switch to another MFS provider (higher = more likely to switch)")
k[3].metric("Daily users", f"{(df['frequency'] == 'Daily').mean():.0%}", border=True)
k[4].metric("Use 2+ providers", f"{df['multi_provider'].mean():.0%}", border=True)
k[5].metric("Use bKash", f"{df['uses_bKash'].mean():.0%}", border=True)

tabs = st.tabs(["Key findings", "Usage", "Satisfaction & quality", "Switching intention",
                "What relates to switching", "Data table", "Method & sources"])

# ---------------------------------------------------------------- Key findings
with tabs[0]:
    st.markdown("#### What the data show")
    tests = {}
    for g in ["age_group", "job"]:
        ct = pd.crosstab(df[g], df["frequency"])
        tests[("freq", g)] = stats.chi2_contingency(ct)[1] if min(ct.shape) > 1 else None
        tests[("SAT", g)] = anova(df, g, "SAT")[1]
        tests[("SWI", g)] = anova(df, g, "SWI")[1]

    def tag(ps):
        sig = any(p is not None and p < 0.05 for p in ps)
        return ('<span class="tag yes">Significant difference</span>' if sig
                else '<span class="tag no">No significant difference</span>')

    swi_age = df.groupby("age_group", observed=True)["SWI"].mean()
    swi_job = df.groupby("job", observed=True)["SWI"].mean()
    cards = [
        ("1. How often people use MFS", tag([tests[("freq", "age_group")], tests[("freq", "job")]]),
         f"Most users use MFS weekly ({(df['frequency'] == 'Weekly').mean():.0%}). "
         f"The pattern is similar across age groups ({fmt_p(tests[('freq', 'age_group')])}) "
         f"and occupations ({fmt_p(tests[('freq', 'job')])})."),
        ("2. How satisfied they are", tag([tests[("SAT", "age_group")], tests[("SAT", "job")]]),
         f"Satisfaction is high, {df['SAT'].mean():.2f} out of 7. It is similar by age "
         f"({fmt_p(tests[('SAT', 'age_group')])}) and by occupation ({fmt_p(tests[('SAT', 'job')])})."),
        ("3. How willing they are to switch", tag([tests[("SWI", "age_group")], tests[("SWI", "job")]]),
         f"Switching intention is lowest for age {swi_age.idxmin()} ({swi_age.min():.2f}) and "
         f"{swi_job.idxmin().lower()}s ({swi_job.min():.2f}), and highest for "
         f"{swi_job.idxmax().lower()} users ({swi_job.max():.2f}). "
         f"Age: {fmt_p(tests[('SWI', 'age_group')])}; occupation: {fmt_p(tests[('SWI', 'job')])}."),
    ]
    cols = st.columns(3)
    for c, (h, t, body) in zip(cols, cards):
        c.markdown(f'<div class="finding">{t}<h4>{h}</h4><p>{body}</p></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", "SWI", "Switching intention by age group", NAVY),
                    width="stretch", config=PLOT_CONFIG, key="kf_age")
    c2.plotly_chart(bar_with_ci(df, "job", "SWI", "Switching intention by occupation", NAVY),
                    width="stretch", config=PLOT_CONFIG, key="kf_job")
    st.caption("How to read: a p-value below 0.05 means the difference between groups is unlikely to be due to "
               "chance. Bars show group means; whiskers show the 95% confidence interval; the dotted line is the "
               "neutral point (4). "
               "These are associations, not causes.")

# ---------------------------------------------------------------- Usage
with tabs[1]:
    by_label = st.radio("Compare by", list(GROUPS), horizontal=True, key="usage_by")
    by = GROUPS[by_label]
    c1, c2 = st.columns(2)
    share = (pd.crosstab(df[by], df["frequency"], normalize="index") * 100).reindex(order_of(by)).dropna(how="all")
    long = share.reset_index().melt(id_vars=by, var_name="Frequency", value_name="Share")
    fig = px.bar(long, x=by, y="Share", color="Frequency", category_orders={"Frequency": FREQ_ORDER},
                 color_discrete_sequence=FREQ_COLORS,
                 title=f"How often MFS is used, by {by_label.lower()}",
                 labels={by: by_label, "Share": "Share of respondents (%)"})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
                      marker_line_color="white", marker_line_width=2)
    fig.update_layout(bargap=0.45, legend=dict(title="Frequency", traceorder="normal"))
    c1.plotly_chart(style(fig, 420), width="stretch", config=PLOT_CONFIG)

    prov = df.groupby(by, observed=True)[["uses_" + p for p in PROVIDERS]].mean().mul(100)
    prov.columns = PROVIDERS
    long = prov.reindex(order_of(by)).dropna(how="all").reset_index().melt(
        id_vars=by, var_name="Provider", value_name="Share")
    fig = px.bar(long, x=by, y="Share", color="Provider", barmode="group",
                 color_discrete_sequence=PROVIDER_COLORS,
                 title=f"Share using each MFS provider, by {by_label.lower()}",
                 labels={by: by_label, "Share": "Share of respondents (%)"})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
                      marker_line_color="white", marker_line_width=2)
    c2.plotly_chart(style(fig, 420), width="stretch", config=PLOT_CONFIG)

    table = pd.crosstab(df[by], df["frequency"])
    if min(table.shape) < 2:
        st.info("Select at least two groups to run the chi-square test.")
    else:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        st.info(f"**Chi-square test** (frequency × {by_label.lower()}): χ²({dof}) = {chi2:.2f}, {fmt_p(p)}. "
                + ("Usage frequency is associated with this grouping." if p < 0.05
                   else "No significant association: all groups use MFS at a similar rhythm."))

# ---------------------------------------------------------------- Satisfaction
with tabs[2]:
    var = st.selectbox("Perception", ["SAT", "EoU", "IQ", "SQ", "SEQ"],
                       format_func=lambda v: CONSTRUCTS[v])
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", var, f"{CONSTRUCTS[var]} by age group"),
                    width="stretch", config=PLOT_CONFIG)
    c1.markdown(anova_text(df, "age_group", var))
    c2.plotly_chart(bar_with_ci(df, "job", var, f"{CONSTRUCTS[var]} by occupation"),
                    width="stretch", config=PLOT_CONFIG)
    c2.markdown(anova_text(df, "job", var))
    st.caption("Bars show group means; whiskers show the 95% confidence interval. "
               "The dotted line marks the neutral point (4) of the 1–7 scale.")

# ---------------------------------------------------------------- Switching
with tabs[3]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", "SWI", "Switching intention by age group", NAVY),
                    width="stretch", config=PLOT_CONFIG, key="sw_age")
    c1.markdown(anova_text(df, "age_group", "SWI"))
    c2.plotly_chart(bar_with_ci(df, "job", "SWI", "Switching intention by occupation", NAVY),
                    width="stretch", config=PLOT_CONFIG, key="sw_job")
    c2.markdown(anova_text(df, "job", "SWI"))

    MIN_N = 5
    cell = df.groupby(["age_group", "job"], observed=True)["SWI"].agg(["mean", "count"]).reset_index()
    pivot = cell.pivot(index="age_group", columns="job", values="mean").reindex(index=AGE_ORDER, columns=JOB_ORDER)
    counts = cell.pivot(index="age_group", columns="job", values="count").reindex(index=AGE_ORDER, columns=JOB_ORDER)
    shown = pivot.where(counts >= MIN_N)
    text = [[("–" if pd.isna(n) else (f"n = {int(n)}<br>(too few)" if n < MIN_N else f"<b>{m:.2f}</b><br>n = {int(n)}"))
             for m, n in zip(rm, rn)] for rm, rn in zip(pivot.values, counts.values)]
    fig = go.Figure(go.Heatmap(
        z=shown.values, x=JOB_ORDER, y=AGE_ORDER, text=text, texttemplate="%{text}",
        textfont=dict(size=13, color="#1f2937"),
        colorscale=[[0, "#f3f5f8"], [1, "#4fa3ad"]], zmin=2.5, zmax=5, xgap=3, ygap=3,
        colorbar=dict(title="Mean<br>(1-7)", thickness=12),
        hovertemplate="Age %{y}, %{x}<br>Mean switching intention: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Switching intention by age group × occupation",
                      xaxis_title="Occupation", yaxis_title="Age group")
    st.plotly_chart(style(fig, 430), width="stretch", config=PLOT_CONFIG)
    st.caption(f"Cells with fewer than {MIN_N} respondents are not coloured because their means are unreliable. "
               "Age and occupation overlap: most 18–22 year olds are students and most respondents above 28 "
               "are service holders.")

# ---------------------------------------------------------------- Drivers
with tabs[4]:
    c1, c2 = st.columns(2)
    r = df[list(CONSTRUCTS)].corr()["SWI"].drop("SWI").sort_values()
    fig = go.Figure(go.Bar(
        x=r.values, y=[CONSTRUCTS[i] for i in r.index], orientation="h",
        marker_color=[NAVY if v > 0 else "#9ca3af" for v in r.values],
        text=[f"{v:.2f}" for v in r.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: r = %{x:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation of each perception with switching intention",
                      xaxis=dict(title="Pearson r (−1 to 1)", range=[-0.4, 0.75]), yaxis_title="")
    c1.plotly_chart(style(fig, 470), width="stretch", config=PLOT_CONFIG)

    # same model as the report: perceptions + age group and occupation as controls
    formula = "SWI ~ SAT + EoU + SI + TC + SC + SWC + IL"
    reg = df.assign(age=df["age_group"].astype(str), occ=df["job"].astype(str))
    if reg["age"].nunique() > 1:
        formula += " + C(age)"
    if reg["occ"].nunique() > 1:
        formula += " + C(occ, Treatment('Business'))" if "Business" in set(reg["occ"]) else " + C(occ)"
    model = smf.ols(formula, data=reg).fit()
    keep = [c for c in CONSTRUCTS if c in model.params.index]
    res = pd.DataFrame({"coef": model.params, "low": model.conf_int()[0],
                        "high": model.conf_int()[1], "p": model.pvalues}).loc[keep]
    res = res.sort_values("coef")
    sig = res["p"] < 0.05
    fig = go.Figure(go.Scatter(
        x=res["coef"], y=[CONSTRUCTS[i] for i in res.index], mode="markers",
        marker=dict(size=11, color=np.where(sig, TEAL, "#9ca3af"), line=dict(color="white", width=1.5)),
        error_x=dict(type="data", symmetric=False, array=res["high"] - res["coef"],
                     arrayminus=res["coef"] - res["low"], thickness=2, color="#9ca3af"),
        customdata=res["p"], hovertemplate="%{y}<br>b = %{x:.2f}<br>p = %{customdata:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#4b5563", line_width=1)
    fig.update_layout(title=f"Regression on switching intention (R² = {model.rsquared:.2f})",
                      xaxis_title="Coefficient with 95% CI", yaxis_title="")
    c2.plotly_chart(style(fig, 470), width="stretch", config=PLOT_CONFIG)

    pos = [CONSTRUCTS[i].lower() for i in res.index if res.loc[i, "p"] < 0.05 and res.loc[i, "coef"] > 0]
    neg = [CONSTRUCTS[i].lower() for i in res.index if res.loc[i, "p"] < 0.05 and res.loc[i, "coef"] < 0]
    st.markdown(f"**In plain words:** users with higher {', '.join(neg) or '–'} are *less* willing to switch; "
                f"users with higher {', '.join(pos) or '–'} are *more* willing to switch "
                "(teal points: p < 0.05).")
    st.caption("Associations only, not causes. The regression controls for age group and occupation and uses "
               "the respondents selected in the filters.")

# ---------------------------------------------------------------- Data table
with tabs[5]:
    show = {"respondent_id": "ID", "gender": "Gender", "age_group": "Age group", "education": "Education",
            "job": "Occupation", "frequency": "Frequency", "providers": "Providers",
            "n_providers": "No. of providers", **CONSTRUCTS}
    cols = [c for c in show if c in df.columns]
    table = df[cols].rename(columns=show).round(2)
    st.dataframe(table, width="stretch", height=420, hide_index=True)
    st.download_button("Download filtered data (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=("official" if is_official else "synthetic") + "_mfs_filtered.csv")
    st.markdown("**Summary by age group and occupation**")
    summary = (df.groupby(["age_group", "job"], observed=True)
               .agg(Respondents=("SAT", "size"), Satisfaction=("SAT", "mean"),
                    **{"Switching intention": ("SWI", "mean")},
                    **{"Daily users": ("frequency", lambda s: (s == "Daily").mean())})
               .reset_index().rename(columns={"age_group": "Age group", "job": "Occupation"}))
    st.dataframe(summary, width="stretch", hide_index=True, column_config={
        "Satisfaction": st.column_config.NumberColumn(format="%.2f"),
        "Switching intention": st.column_config.NumberColumn(format="%.2f"),
        "Daily users": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
    })

# ---------------------------------------------------------------- Method
with tabs[6]:
    st.markdown("""
#### Scope
- **Population:** mobile financial service users in urban and peri-urban areas in and around Dhaka, Bangladesh.
- **Official data:** 311 complete responses, collected by convenience sampling through Google Forms and paper forms, on a 7-point Likert scale (1 = strongly disagree, 7 = strongly agree). DIU ERC approval ERC/DoR/20260611.
- **Synthetic data:** 2,500 artificial respondents generated from the official data with a Gaussian copula (seed 42). They keep each item's distribution, the correlations between items and the group means, and are for demonstration only.

#### Method
1. Data load → 2. Overview → 3. Cleaning → 4. EDA → 5. Hypothesis tests (chi-square, ANOVA, Kruskal–Wallis, Tukey, OLS) → 6. Visualisation.
The full analysis is in [`analysis.ipynb`](https://github.com/aftanurjarin/mfs-analytics-dashboard/blob/main/analysis.ipynb) on GitHub.

#### Limitations
Convenience sample from Dhaka only; some groups are small; age and occupation overlap; the data are cross-sectional and self-reported. Differences and correlations do not prove causation.

#### Data source (APA)
Toma, T. R., Syed Idrus, S. Z. S., & Mahmud, I. (2026). *Survey dataset on mobile financial service (MFS) switching behavior in Bangladesh* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/hsrjjzj3tx.1
""")

st.markdown(
    '<div class="footer">Accounting Research Project, Daffodil International University · '
    'Aftanur Jahan Jarin (253-58-031), Department of Accounting · Supervisor: S.K.M Shadekul Islam · '
    '<a href="https://github.com/aftanurjarin/mfs-analytics-dashboard">GitHub</a></div>',
    unsafe_allow_html=True)
