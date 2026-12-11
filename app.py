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

st.set_page_config(page_title="MFS Analytics Dashboard", page_icon="📱", layout="wide")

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

# colours: one blue for single-series bars, a blue ramp for ordered frequency,
# a fixed categorical order for providers
BLUE = "#257de0"
FREQ_COLORS = ["#0b3d91", "#257de0", "#86b6ef", "#d0d7e1"]
PROVIDER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


@st.cache_data
def load(name):
    df = pd.read_csv(DATA / name)
    df["age_group"] = pd.Categorical(df["age_group"], AGE_ORDER, ordered=True)
    df["job"] = pd.Categorical(df["job"], JOB_ORDER)
    df["frequency"] = pd.Categorical(df["frequency"], FREQ_ORDER, ordered=True)
    return df


def order_of(col):
    return {"age_group": AGE_ORDER, "job": JOB_ORDER, "gender": ["Male", "Female"]}[col]


def mean_ci(df, group, var):
    """Mean, 95% confidence interval and n of `var` for each group."""
    g = df.groupby(group, observed=True)[var].agg(["mean", "std", "count"]).reindex(order_of(group))
    g["ci"] = 1.96 * g["std"] / np.sqrt(g["count"])
    return g.dropna(subset=["mean"]).reset_index()


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def anova_text(df, group, var):
    samples = [s[var].values for _, s in df.groupby(group, observed=True) if len(s) > 1]
    if len(samples) < 2:
        return "Not enough groups for a test."
    F, p = stats.f_oneway(*samples)
    verdict = "a significant difference" if p < 0.05 else "no significant difference"
    return f"One-way ANOVA: F = {F:.2f}, {fmt_p(p)}, so there is {verdict} between groups (α = 0.05)."


def bar_with_ci(df, group, var, title, color=BLUE):
    g = mean_ci(df, group, var)
    fig = go.Figure(go.Bar(
        x=g[group].astype(str), y=g["mean"], marker_color=color,
        error_y=dict(type="data", array=g["ci"], color="#555", thickness=1.5),
        customdata=np.stack([g["ci"], g["count"]], axis=1),
        hovertemplate="%{x}<br>Mean: %{y:.2f}<br>95% CI: ±%{customdata[0]:.2f}"
                      "<br>n = %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=4, line_dash="dash", line_color="grey",
                  annotation_text="Neutral (4)", annotation_position="top left")
    fig.update_layout(title=title, yaxis=dict(title=f"Mean {CONSTRUCTS[var].lower()} (1-7)", range=[1, 7]),
                      xaxis_title=[k for k, v in GROUPS.items() if v == group][0],
                      template="plotly_white", height=400, bargap=0.45)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📱 MFS Analytics")
source = st.sidebar.radio("Dataset", ["Official data (N = 311)", "Synthetic demo (N = 2,500)"])
is_official = source.startswith("Official")
df_all = load("mfs_official_clean.csv" if is_official else "mfs_synthetic_2500_clean.csv")

st.sidebar.markdown("### Filters")
ages = st.sidebar.multiselect("Age group", AGE_ORDER, AGE_ORDER)
jobs = st.sidebar.multiselect("Occupation", JOB_ORDER, JOB_ORDER)
genders = st.sidebar.multiselect("Gender", ["Male", "Female"], ["Male", "Female"])
df = df_all[df_all["age_group"].isin(ages) & df_all["job"].isin(jobs) & df_all["gender"].isin(genders)]

st.sidebar.caption(
    "Official data: Toma, Syed Idrus & Mahmud (2026), Mendeley Data, "
    "doi:10.17632/hsrjjzj3tx.1. The synthetic data are generated from it and are **not real people**.")

# ---------------------------------------------------------------- header
st.title("Mobile Financial Service Use by Age Group and Occupation")
st.markdown("**Research question:** *How do mobile financial service usage frequency, satisfaction "
            "and switching intention differ across age groups and occupations in Dhaka?*")
if is_official:
    st.success("Showing the **official** survey data: 311 real MFS users in and around Dhaka (2026).")
else:
    st.warning("Showing **SYNTHETIC demo data** (2,500 artificial respondents generated from the official "
               "data). Use it to explore the dashboard, not as evidence. With N = 2,500, even tiny "
               "differences become 'significant'.")

if len(df) < 10:
    st.error("Too few respondents match the filters. Please select more groups.")
    st.stop()

# ---------------------------------------------------------------- KPI cards
k = st.columns(6)
k[0].metric("Respondents", f"{len(df):,}")
k[1].metric("Mean satisfaction", f"{df['SAT'].mean():.2f} / 7")
k[2].metric("Mean switching intention", f"{df['SWI'].mean():.2f} / 7")
k[3].metric("Daily users", f"{(df['frequency'] == 'Daily').mean():.0%}")
k[4].metric("Use 2+ providers", f"{df['multi_provider'].mean():.0%}")
k[5].metric("Use bKash", f"{df['uses_bKash'].mean():.0%}")

tabs = st.tabs(["📊 Usage", "😊 Satisfaction & quality", "🔄 Switching intention",
                "🔍 What relates to switching?", "📋 Data table", "📚 Method & sources"])

# ---------------------------------------------------------------- Usage
with tabs[0]:
    by_label = st.radio("Compare by", list(GROUPS), horizontal=True, key="usage_by")
    by = GROUPS[by_label]
    c1, c2 = st.columns(2)
    share = (pd.crosstab(df[by], df["frequency"], normalize="index") * 100).reindex(order_of(by)).dropna(how="all")
    long = share.reset_index().melt(id_vars=by, var_name="Frequency", value_name="Share")
    fig = px.bar(long, x=by, y="Share", color="Frequency", category_orders={"Frequency": FREQ_ORDER},
                 color_discrete_sequence=FREQ_COLORS, template="plotly_white",
                 title=f"How often MFS is used, by {by_label.lower()}",
                 labels={by: by_label, "Share": "Share of respondents (%)"})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
                      marker_line_color="white", marker_line_width=2)
    fig.update_layout(height=420, bargap=0.4)
    c1.plotly_chart(fig, width="stretch")

    prov = df.groupby(by, observed=True)[["uses_" + p for p in PROVIDERS]].mean().mul(100)
    prov.columns = PROVIDERS
    long = prov.reindex(order_of(by)).dropna(how="all").reset_index().melt(
        id_vars=by, var_name="Provider", value_name="Share")
    fig = px.bar(long, x=by, y="Share", color="Provider", barmode="group",
                 color_discrete_sequence=PROVIDER_COLORS, template="plotly_white",
                 title=f"Share using each MFS provider, by {by_label.lower()}",
                 labels={by: by_label, "Share": "Share of respondents (%)"})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
                      marker_line_color="white", marker_line_width=2)
    fig.update_layout(height=420)
    c2.plotly_chart(fig, width="stretch")

    table = pd.crosstab(df[by], df["frequency"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    st.info(f"Chi-square test (frequency × {by_label.lower()}): χ²({dof}) = {chi2:.2f}, {fmt_p(p)}. "
            + ("Usage frequency is associated with this grouping." if p < 0.05
               else "No significant association: groups use MFS at a similar rhythm."))

# ---------------------------------------------------------------- Satisfaction
with tabs[1]:
    var = st.selectbox("Perception", ["SAT", "EoU", "IQ", "SQ", "SEQ"],
                       format_func=lambda v: CONSTRUCTS[v])
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", var, f"{CONSTRUCTS[var]} by age group"),
                    width="stretch")
    c1.caption(anova_text(df, "age_group", var))
    c2.plotly_chart(bar_with_ci(df, "job", var, f"{CONSTRUCTS[var]} by occupation"),
                    width="stretch")
    c2.caption(anova_text(df, "job", var))
    st.markdown("Bars show group means; whiskers show the 95% confidence interval. "
                "The dashed line is the neutral point of the 1–7 scale.")

# ---------------------------------------------------------------- Switching
with tabs[2]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", "SWI", "Switching intention by age group", "#f47230"),
                    width="stretch")
    c1.caption(anova_text(df, "age_group", "SWI"))
    c2.plotly_chart(bar_with_ci(df, "job", "SWI", "Switching intention by occupation", "#f47230"),
                    width="stretch")
    c2.caption(anova_text(df, "job", "SWI"))

    cell = df.groupby(["age_group", "job"], observed=True)["SWI"].agg(["mean", "count"]).reset_index()
    pivot = cell.pivot(index="age_group", columns="job", values="mean").reindex(index=AGE_ORDER, columns=JOB_ORDER)
    counts = cell.pivot(index="age_group", columns="job", values="count").reindex(index=AGE_ORDER, columns=JOB_ORDER)
    text = [[("" if pd.isna(m) else f"{m:.2f}<br>n={int(n)}") for m, n in zip(rm, rn)]
            for rm, rn in zip(pivot.values, counts.values)]
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=JOB_ORDER, y=AGE_ORDER, text=text, texttemplate="%{text}",
        colorscale="Blues", zmin=1, zmax=7, colorbar=dict(title="Mean (1-7)"),
        hovertemplate="Age %{y}, %{x}<br>Mean switching intention: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Mean switching intention for each age group × occupation (empty = no respondents)",
                      xaxis_title="Occupation", yaxis_title="Age group", template="plotly_white", height=430)
    st.plotly_chart(fig, width="stretch")
    st.caption("Cells with small n (for example n < 10) are unreliable; read them with care.")

# ---------------------------------------------------------------- Drivers
with tabs[3]:
    c1, c2 = st.columns(2)
    r = df[list(CONSTRUCTS)].corr()["SWI"].drop("SWI").sort_values()
    fig = go.Figure(go.Bar(
        x=r.values, y=[CONSTRUCTS[i] for i in r.index], orientation="h",
        marker_color=["#f47230" if v > 0 else BLUE for v in r.values],
        hovertemplate="%{y}: r = %{x:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation of each perception with switching intention",
                      xaxis=dict(title="Pearson r", range=[-1, 1]), yaxis_title="Perception",
                      template="plotly_white", height=460)
    c1.plotly_chart(fig, width="stretch")

    model = smf.ols("SWI ~ SAT + EoU + SI + TC + SC + SWC + IL",
                    data=df).fit()
    res = pd.DataFrame({"coef": model.params, "low": model.conf_int()[0],
                        "high": model.conf_int()[1], "p": model.pvalues}).drop("Intercept")
    res = res.sort_values("coef")
    sig = res["p"] < 0.05
    fig = go.Figure(go.Scatter(
        x=res["coef"], y=[CONSTRUCTS[i] for i in res.index], mode="markers",
        marker=dict(size=11, color=np.where(sig, "#c00000", "#8c8c8c")),
        error_x=dict(type="data", symmetric=False, array=res["high"] - res["coef"],
                     arrayminus=res["coef"] - res["low"], thickness=2),
        customdata=res["p"], hovertemplate="%{y}<br>b = %{x:.2f}<br>p = %{customdata:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color="black")
    fig.update_layout(title=f"Regression on switching intention (R² = {model.rsquared:.2f}; red = p < .05)",
                      xaxis_title="Coefficient (95% CI)", yaxis_title="Predictor",
                      template="plotly_white", height=460)
    c2.plotly_chart(fig, width="stretch")
    st.caption("Associations only, not causes. The regression uses the respondents selected in the filters.")

# ---------------------------------------------------------------- Data table
with tabs[4]:
    show = ["respondent_id"] if "respondent_id" in df else []
    show += ["gender", "age_group", "education", "job", "frequency", "providers", "n_providers"] + list(CONSTRUCTS)
    st.dataframe(df[show].round(2), width="stretch", height=420)
    st.download_button("Download filtered data (CSV)", df[show].to_csv(index=False).encode("utf-8"),
                       file_name=("official" if is_official else "synthetic") + "_mfs_filtered.csv")
    st.markdown("**Group summary**")
    summary = df.groupby(["age_group", "job"], observed=True).agg(
        n=("SAT", "size"), satisfaction=("SAT", "mean"), switching_intention=("SWI", "mean"),
        daily_share=("frequency", lambda s: (s == "Daily").mean())).round(2)
    st.dataframe(summary, width="stretch")

# ---------------------------------------------------------------- Method
with tabs[5]:
    st.markdown("""
### Scope
- **Population:** mobile financial service users in urban and peri-urban areas in and around Dhaka, Bangladesh.
- **Official data:** 311 complete responses, collected by convenience sampling through Google Forms and paper forms, on a 7-point Likert scale (1 = strongly disagree, 7 = strongly agree). DIU ERC approval ERC/DoR/20260611.
- **Synthetic data:** 2,500 artificial respondents generated from the official data with a Gaussian copula (seed 42). The synthetic data keep each item's distribution, the correlations between items and the group means. They are for demonstration only.

### Method
1. Data load → 2. Overview → 3. Cleaning → 4. EDA → 5. Hypothesis tests (chi-square, ANOVA, Kruskal–Wallis, Tukey, OLS) → 6. Visualisation.
The full analysis is in `analysis.ipynb` on GitHub.

### Limitations
Convenience sample from Dhaka only; some groups are small; age and occupation overlap; the data are cross-sectional and self-reported. Differences and correlations do not prove causation.

### Data source (APA)
Toma, T. R., Syed Idrus, S. Z. S., & Mahmud, I. (2026). *Survey dataset on mobile financial service (MFS) switching behavior in Bangladesh* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/hsrjjzj3tx.1
""")
