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
ITEMS = {
    "IQ1": "MFS provides me with all the useful information", "IQ2": "MFS provides all the complete information I need",
    "IQ3": "MFS provides me with information about transactions", "IQ4": "MFS provides all the current information",
    "SQ1": "The MFS website/app is easy to use", "SQ2": "MFS has a reliable security system",
    "SQ3": "The interface of MFS is designed well", "SQ4": "Transaction processing is quick",
    "SEQ1": "Staff are available to assist the customer", "SEQ2": "MFS provides services for safety",
    "SEQ3": "Questions or complaints are always resolved satisfactorily", "SEQ4": "Service fees are stable and competitive",
    "SAT1": "I'm satisfied with MFS transaction processing", "SAT2": "I made the right decision to use MFS",
    "SAT3": "MFS provides all the services I expected", "SAT4": "Overall, I am satisfied with MFS",
    "EoU1": "MFS is inflexible to interact with (reverse-coded)", "EoU2": "It is easy to get MFS to do what I want",
    "EoU3": "My interaction with MFS is easy to understand", "EoU4": "It is easy to remember how to do tasks in MFS",
    "SI1": "My colleagues and friends think I should use MFS", "SI2": "People I know think using MFS is better",
    "SI3": "People who influence me think I should use other MFS", "SI4": "People important to me think I should use other MFS",
    "TC1": "Switching to a new MFS would take a lot of time and effort", "TC2": "The time and effort to switch are high",
    "TC3": "Switching to a new MFS would be a hassle", "TC4": "Learning an alternative MFS would take considerable effort",
    "SC1": "A lot of energy, time and effort has gone into my MFS", "SC2": "Overall, I have invested a lot in my MFS",
    "SC3": "I have spent a lot of time and effort on my MFS", "SC4": "I have invested much into using my MFS",
    "SWC1": "I have put a lot of effort into mastering my current way", "SWC2": "Switching would take a lot of time and effort",
    "SWC3": "Switching could cause unexpected hassles", "SWC4": "I would lose a lot if I switched",
    "IL1": "I am sometimes unsure how much information I need (reverse-coded)", "IL2": "I am not confident the information is accurate (reverse-coded)",
    "IL3": "I understand how information is organised in my MFS", "IL4": "I can easily get the right information when needed",
    "SWI1": "I am considering switching from my current service", "SWI2": "The likelihood of me switching is high",
    "SWI3": "I am determined to switch to another service",
}
LIKERT_LABELS = ["1 Strongly disagree", "2 Disagree", "3 Somewhat disagree", "4 Neutral",
                 "5 Somewhat agree", "6 Agree", "7 Strongly agree"]
LIKERT_COLORS = ["#8c510a", "#c8955a", "#ead5b0", "#e5e7eb", "#b7dedb", "#4fa3ad", "#0f6e7a"]  # diverging, grey middle

# colours (same family as the report and slides)
NAVY, TEAL, GREY, LIGHT = "#1b2a41", "#0f6e7a", "#6b7280", "#f3f5f8"
FREQ_COLORS = ["#1b2a41", "#2e5e8c", "#8fb3d1", "#d7dce2"]          # ordered: daily -> occasionally
PROVIDER_COLORS = ["#1d6fd6", "#e06a22", "#0a9a7e", "#d19a00"]      # categorical, CVD-checked
FONT = dict(family="Inter, Arial, sans-serif", size=13, color="#1f2937")
PLOT_CONFIG = {"displayModeBar": False}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stCaption, button, input {font-family: 'Inter', sans-serif;}
.block-container {padding-top: 1.6rem; max-width: 1280px;}
/* header band */
.hero {background: #1b2a41; color: #fff; border-radius: 14px; padding: 26px 30px 22px; margin-bottom: 18px;}
.hero .kicker {color: #9fb3c8; font-size: 0.78rem; font-weight: 600; letter-spacing: .06em; margin-bottom: 6px;}
.hero h1 {color: #fff; font-size: 1.85rem !important; line-height: 1.2 !important; margin: 0 0 8px 0; padding: 0;}
.hero .rq {color: #d5dee8; font-size: 1rem; margin: 0 0 14px 0; max-width: 900px;}
.hero .meta {color: #9fb3c8; font-size: 0.85rem;}
.pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 8px;}
.pill.off {background: #d9eef0; color: #0f6e7a;} .pill.syn {background: #f6e7c8; color: #8a5a00;}
/* KPI cards */
.kpi {background: #fff; border: 1px solid #e3e7ec; border-radius: 12px; padding: 14px 16px; height: 100%;
      box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.kpi .lbl {color: #4b5563; font-size: 0.82rem; font-weight: 500;}
.kpi .val {color: #1b2a41; font-size: 1.75rem; font-weight: 700; line-height: 1.25; margin: 2px 0;}
.kpi .sub {color: #6b7280; font-size: 0.76rem; line-height: 1.3;}
/* tabs */
.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid #e3e7ec;}
.stTabs [data-baseweb="tab"] {font-weight: 500; padding: 10px 6px;}
/* question / answer box at the top of each tab */
.qa {background: #f3f5f8; border-radius: 12px; padding: 14px 18px; margin: 6px 0 14px 0;}
.qa .q {color: #6b7280; font-size: 0.8rem; font-weight: 600; letter-spacing: .02em; margin-bottom: 4px;}
.qa .a {color: #1b2a41; font-size: 1.02rem; font-weight: 500;}
/* finding cards */
.finding {background: #fff; border: 1px solid #e3e7ec; border-radius: 12px; padding: 16px 18px; min-height: 205px;
          box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.finding h4 {margin: 0 0 6px 0; color: #1b2a41; font-size: 1.02rem; font-weight: 600;}
.finding p {margin: 0; color: #374151; font-size: 0.93rem; line-height: 1.5;}
.finding .tag {display: inline-block; font-size: 0.72rem; font-weight: 600; padding: 2px 9px;
               border-radius: 999px; margin-bottom: 10px;}
.yes {background: #d9eef0; color: #0f6e7a;} .no {background: #eceef1; color: #4b5563;}
.footer {color: #6b7280; font-size: 0.82rem; border-top: 1px solid #e3e7ec; padding-top: 12px; margin-top: 30px;}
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


def qa(question, answer):
    st.markdown(f'<div class="qa"><div class="q">QUESTION · {question}</div>'
                f'<div class="a">{answer}</div></div>', unsafe_allow_html=True)


def bar_with_ci(df, group, var, title, color=TEAL, highlight=None):
    """Mean with 95% CI per group. highlight='min' or 'max' colours that group teal."""
    g = mean_ci(df, group, var)
    if highlight and len(g) > 1:
        idx = g["mean"].idxmin() if highlight == "min" else g["mean"].idxmax()
        color = [TEAL if i == idx else "#64748b" for i in g.index]   # slate: white labels stay readable (4.8:1)
    # bars start at 1 (the lowest point of the 1-7 scale); the value is printed inside the bar
    fig = go.Figure(go.Bar(
        x=g[group].astype(str), y=g["mean"] - 1, base=1, marker_color=color,
        text=[f"{m:.2f}" for m in g["mean"]], textposition="inside", insidetextanchor="start",
        textfont=dict(color="white", size=14),
        error_y=dict(type="data", array=g["ci"], color="#6b7280", thickness=1.2, width=4),
        customdata=np.stack([g["mean"], g["ci"], g["count"]], axis=1),
        hovertemplate="%{x}<br>Mean: %{customdata[0]:.2f}<br>95% CI: ±%{customdata[1]:.2f}"
                      "<br>n = %{customdata[2]}<extra></extra>"))
    fig.add_hline(y=4, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(title=title, yaxis=dict(title=f"Mean {CONSTRUCTS[var].lower()} (1-7)", range=[1, 7.3],
                                              gridcolor="#eef0f3"),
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
pill = ('<span class="pill off">Official data · N = 311 real respondents</span>' if is_official
        else '<span class="pill syn">Synthetic demo · N = 2,500 artificial records</span>')
st.markdown(f"""
<div class="hero">
  <div class="kicker">ACCOUNTING RESEARCH PROJECT · DAFFODIL INTERNATIONAL UNIVERSITY</div>
  <h1>Mobile Financial Service Use by Age Group and Occupation</h1>
  <p class="rq">How do usage frequency, satisfaction and switching intention differ across age groups and
  occupations of MFS users in Dhaka, Bangladesh?</p>
  <div class="meta">{pill} Survey of MFS users in and around Dhaka, 2026 · Showing {len(df):,} respondents after filters</div>
</div>""", unsafe_allow_html=True)
if not is_official:
    st.warning("**Synthetic demo data:** 2,500 artificial respondents generated from the official data. Use it to "
               "explore the dashboard, not as evidence. With N = 2,500, even tiny differences become significant.")

if len(df) < 10:
    st.error("Too few respondents match the filters. Please select more groups.")
    st.stop()

# ---------------------------------------------------------------- KPI cards
kpis = [
    ("Respondents", f"{len(df):,}", "people in the selected groups"),
    ("Satisfaction", f"{df['SAT'].mean():.2f}", "out of 7 · higher = more satisfied"),
    ("Switching intention", f"{df['SWI'].mean():.2f}", "out of 7 · higher = more likely to switch"),
    ("Daily users", f"{(df['frequency'] == 'Daily').mean():.0%}", "use MFS every day"),
    ("Multi-provider", f"{df['multi_provider'].mean():.0%}", "use two or more MFS apps"),
    ("bKash users", f"{df['uses_bKash'].mean():.0%}", "use bKash (alone or with others)"),
]
for col, (lbl, val, sub) in zip(st.columns(6), kpis):
    col.markdown(f'<div class="kpi"><div class="lbl">{lbl}</div><div class="val">{val}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["Key findings", "Sample profile", "Usage", "Satisfaction & quality", "Switching intention",
                "What relates to switching", "Survey items", "Official vs synthetic", "Data table",
                "Method & sources"])

# ---------------------------------------------------------------- Key findings
with tabs[0]:
    st.markdown("##### The three main findings")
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
    c1.plotly_chart(bar_with_ci(df, "age_group", "SWI", "Switching intention by age group", highlight="min"),
                    width="stretch", config=PLOT_CONFIG, key="kf_age")
    c2.plotly_chart(bar_with_ci(df, "job", "SWI", "Switching intention by occupation", highlight="min"),
                    width="stretch", config=PLOT_CONFIG, key="kf_job")
    st.caption("Teal bar = the most loyal group (lowest switching intention). How to read: a p-value below 0.05 means the difference between groups is unlikely to be due to "
               "chance. Bars show group means; whiskers show the 95% confidence interval; the dotted line is the "
               "neutral point (4). "
               "These are associations, not causes.")

# ---------------------------------------------------------------- Sample profile
with tabs[1]:
    qa("Who answered the survey?",
       f"{len(df):,} MFS users: {(df['gender'] == 'Male').mean():.0%} male, "
       f"{(df['age_group'] == '18-22').mean():.0%} aged 18-22 and {(df['job'] == 'Student').mean():.0%} students. "
       "Older and business respondents are fewer, so their results are less precise.")
    EDU_ORDER = ["HSC", "Graduate", "Postgraduate", "Above Postgraduate"]
    panels = [("gender", "Gender", ["Male", "Female"]), ("age_group", "Age group", AGE_ORDER),
              ("job", "Occupation", JOB_ORDER), ("education", "Education", EDU_ORDER)]
    cols = st.columns(2)
    for k, (col, title, order) in enumerate(panels):
        counts = df[col].astype(str).value_counts()
        order = [o for o in order if o in counts.index] + [o for o in counts.index if o not in order]
        counts = counts.reindex(order)
        share = counts / counts.sum() * 100
        fig = go.Figure(go.Bar(
            x=counts.values, y=counts.index, orientation="h", marker_color=NAVY,
            text=[f"{n:,}  ({s:.0f}%)" for n, s in zip(counts.values, share.values)],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:,} respondents<extra></extra>"))
        fig.update_layout(title=f"Respondents by {title.lower()}",
                          xaxis=dict(title="Number of respondents", range=[0, counts.max() * 1.3]),
                          yaxis=dict(autorange="reversed", title=""))
        cols[k % 2].plotly_chart(style(fig, 300), width="stretch", config=PLOT_CONFIG, key=f"prof_{col}")
    st.caption("Bars show the number of respondents; the share of the selected sample is in brackets.")

# ---------------------------------------------------------------- Usage
with tabs[2]:
    by_label = st.radio("Compare by", list(GROUPS), horizontal=True, key="usage_by")
    by = GROUPS[by_label]
    _ct = pd.crosstab(df[by], df["frequency"])
    _p = stats.chi2_contingency(_ct)[1] if min(_ct.shape) > 1 else None
    qa(f"Do some {by_label.lower()}s use MFS more often than others?",
       (f"Yes, usage frequency differs by {by_label.lower()} ({fmt_p(_p)})." if _p is not None and _p < 0.05 else
        f"No. Every {by_label.lower()} uses MFS at a similar rhythm, mostly weekly ({fmt_p(_p)}). "
        f"bKash is used by {df['uses_bKash'].mean():.0%} of respondents."))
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

    _rank = {p: i for i, p in enumerate(["bKash", "Nagad", "Rocket", "Upay", "CellFin", "NexusPay"])}
    combo = (df["providers"].str.split(",")
             .apply(lambda xs: " + ".join(sorted((x.strip() for x in xs), key=lambda v: (_rank.get(v, 99), v))))
             .value_counts(normalize=True).mul(100).head(8).sort_values())
    fig = go.Figure(go.Bar(x=combo.values, y=combo.index, orientation="h", marker_color=NAVY,
                           text=[f"{v:.1f}%" for v in combo.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}% of respondents<extra></extra>"))
    fig.update_layout(title="Which MFS apps people use together (top 8 combinations)",
                      xaxis=dict(title="Share of respondents (%)", range=[0, combo.max() * 1.18]), yaxis_title="")
    st.plotly_chart(style(fig, 380), width="stretch", config=PLOT_CONFIG)

    table = pd.crosstab(df[by], df["frequency"])
    if min(table.shape) < 2:
        st.info("Select at least two groups to run the chi-square test.")
    else:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        st.info(f"**Chi-square test** (frequency × {by_label.lower()}): χ²({dof}) = {chi2:.2f}, {fmt_p(p)}. "
                + ("Usage frequency is associated with this grouping." if p < 0.05
                   else "No significant association: all groups use MFS at a similar rhythm."))

# ---------------------------------------------------------------- Satisfaction
with tabs[3]:
    var = st.selectbox("Perception", ["SAT", "EoU", "IQ", "SQ", "SEQ"],
                       format_func=lambda v: CONSTRUCTS[v])
    _pa, _pj = anova(df, "age_group", var)[1], anova(df, "job", var)[1]
    _sig = [n for n, pv in (("age group", _pa), ("occupation", _pj)) if pv is not None and pv < 0.05]
    qa(f"Are some groups happier with MFS ({CONSTRUCTS[var].lower()}) than others?",
       (f"{CONSTRUCTS[var]} differs significantly by {' and '.join(_sig)}." if _sig else
        f"No. {CONSTRUCTS[var]} is similar in all groups (average {df[var].mean():.2f} out of 7; "
        f"age {fmt_p(_pa)}, occupation {fmt_p(_pj)})."))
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
with tabs[4]:
    _sa = df.groupby("age_group", observed=True)["SWI"].mean()
    _sj = df.groupby("job", observed=True)["SWI"].mean()
    qa("Which groups are most and least likely to switch to another MFS provider?",
       f"Least likely: age {_sa.idxmin()} ({_sa.min():.2f}) and {_sj.idxmin().lower()}s ({_sj.min():.2f}). "
       f"Most likely: {_sj.idxmax().lower()} users ({_sj.max():.2f}). "
       f"Age {fmt_p(anova(df, 'age_group', 'SWI')[1])}; occupation {fmt_p(anova(df, 'job', 'SWI')[1])}.")
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_with_ci(df, "age_group", "SWI", "Switching intention by age group", highlight="min"),
                    width="stretch", config=PLOT_CONFIG, key="sw_age")
    c1.markdown(anova_text(df, "age_group", "SWI"))
    c2.plotly_chart(bar_with_ci(df, "job", "SWI", "Switching intention by occupation", highlight="min"),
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

    st.markdown("##### How spread out are the answers?")
    b1, b2 = st.columns(2)
    for col, grp in ((b1, "age_group"), (b2, "job")):
        fig = px.box(df, x=grp, y="SWI", category_orders={grp: order_of(grp)}, points="outliers",
                     color_discrete_sequence=[NAVY], labels={grp: label_of(grp), "SWI": "Switching intention (1-7)"},
                     title=f"Distribution of switching intention by {label_of(grp).lower()}")
        fig.update_traces(fillcolor="rgba(15,110,122,0.25)", line_color=NAVY, marker_color=NAVY)
        fig.update_layout(yaxis=dict(range=[0.8, 7.2]))
        col.plotly_chart(style(fig, 400), width="stretch", config=PLOT_CONFIG, key=f"box_{grp}")
    st.caption("The box shows the middle 50% of answers, the line inside is the median, and the whiskers show the "
               "usual range. Wide boxes mean people in that group disagree with each other more.")

# ---------------------------------------------------------------- Drivers
with tabs[5]:
    answer_box = st.container()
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
    with answer_box:
        qa("What goes together with wanting to switch provider?",
           f"Users with higher {', '.join(neg) or '–'} are <b>less</b> willing to switch; users with higher "
           f"{', '.join(pos) or '–'} are <b>more</b> willing to switch (teal points, p &lt; 0.05).")
    st.caption("Associations only, not causes. The regression controls for age group and occupation and uses "
               "the respondents selected in the filters.")

    cm = df[list(CONSTRUCTS)].corr()
    names = [CONSTRUCTS[c] for c in cm.columns]
    fig = go.Figure(go.Heatmap(z=cm.values, x=names, y=names, zmin=-1, zmax=1,
                               colorscale=[[0, "#8c510a"], [0.5, "#f5f5f5"], [1, "#0f6e7a"]],
                               text=np.round(cm.values, 2), texttemplate="%{text:.2f}", textfont=dict(size=10),
                               colorbar=dict(title="r", thickness=12), xgap=1, ygap=1,
                               hovertemplate="%{y} and %{x}: r = %{z:.2f}<extra></extra>"))
    fig.update_layout(title="How the 11 perceptions relate to each other (Pearson r)",
                      xaxis=dict(tickangle=-40), yaxis=dict(autorange="reversed"))
    st.plotly_chart(style(fig, 560), width="stretch", config=PLOT_CONFIG)
    st.caption("Teal = the two perceptions rise together; brown = one rises while the other falls; "
               "white = no relationship.")

# ---------------------------------------------------------------- Survey items
with tabs[6]:
    cvar = st.selectbox("Construct", list(CONSTRUCTS), index=list(CONSTRUCTS).index("SWI"),
                        format_func=lambda v: CONSTRUCTS[v], key="items_construct")
    item_cols = [c for c in ITEMS if c.rstrip("0123456789") == cvar and c in df.columns]
    rows = []
    for c in item_cols:
        dist = df[c].round().clip(1, 7).value_counts(normalize=True).reindex(range(1, 8), fill_value=0) * 100
        rows.append(dist.values)
    dist = pd.DataFrame(rows, index=item_cols, columns=range(1, 8))
    agree = dist[[5, 6, 7]].sum(axis=1)
    disagree = dist[[1, 2, 3]].sum(axis=1)
    qa(f"How did people answer the {CONSTRUCTS[cvar].lower()} questions?",
       f"On average {agree.mean():.0f}% agree (5-7) and {disagree.mean():.0f}% disagree (1-3) with these statements; "
       f"the rest are neutral.")
    import textwrap
    labels = [f"<b>{c}</b>  " + "<br>".join(textwrap.wrap(ITEMS[c], 42)) for c in item_cols]
    fig = go.Figure()
    for lvl, name, colr in zip(range(1, 8), LIKERT_LABELS, LIKERT_COLORS):
        fig.add_trace(go.Bar(
            y=labels, x=dist[lvl].values, name=name, orientation="h", marker_color=colr,
            marker_line=dict(color="white", width=1),
            text=[f"{v:.0f}%" if v >= 7 else "" for v in dist[lvl].values], textposition="inside",
            insidetextanchor="middle", textfont=dict(color="white" if lvl in (1, 2, 6, 7) else "#1f2937", size=11),
            hovertemplate="%{y}<br>" + name + ": %{x:.1f}%<extra></extra>"))
    fig.update_layout(barmode="stack", title=f"Answers to each {CONSTRUCTS[cvar].lower()} item (row %)",
                      xaxis=dict(title="Share of respondents (%)", range=[0, 100]),
                      yaxis=dict(autorange="reversed", title=""),
                      legend=dict(orientation="h", yanchor="top", y=-0.25, x=0, title="", traceorder="normal"))
    st.plotly_chart(style(fig, 170 + 85 * len(item_cols)), width="stretch", config=PLOT_CONFIG)
    st.caption("Brown = disagree, grey = neutral, teal = agree. Items marked 'reverse-coded' are stored so that a "
               "higher answer means the positive side (for example, more flexible).")

# ---------------------------------------------------------------- Official vs synthetic
with tabs[7]:
    off = load("mfs_official_clean.csv")
    syn = load("mfs_synthetic_2500_clean.csv")
    off = off[off["age_group"].isin(ages) & off["job"].isin(jobs) & off["gender"].isin(genders)]
    syn = syn[syn["age_group"].isin(ages) & syn["job"].isin(jobs) & syn["gender"].isin(genders)]
    m = pd.DataFrame({"Official": off[list(CONSTRUCTS)].mean(), "Synthetic": syn[list(CONSTRUCTS)].mean()})
    gap = (m["Synthetic"] - m["Official"]).abs()
    qa("Does the synthetic data look like the real survey?",
       f"Yes. Across the 11 perceptions the synthetic means differ from the official ones by {gap.mean():.2f} points "
       f"on average (largest gap {gap.max():.2f}, for {CONSTRUCTS[gap.idxmax()].lower()}). "
       f"Official N = {len(off):,}; synthetic N = {len(syn):,}.")
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for name, colr in (("Official", NAVY), ("Synthetic", "#9cc0ea")):
        fig.add_trace(go.Bar(x=[CONSTRUCTS[c] for c in m.index], y=m[name], name=f"{name}",
                             marker_color=colr, hovertemplate="%{x}<br>" + name + ": %{y:.2f}<extra></extra>"))
    fig.update_layout(barmode="group", title="Mean of each perception: official vs synthetic",
                      yaxis=dict(title="Mean (1-7)", range=[1, 7]), xaxis=dict(tickangle=-40, title=""),
                      legend=dict(orientation="h", y=1.08, x=0))
    c1.plotly_chart(style(fig, 440), width="stretch", config=PLOT_CONFIG)
    both = pd.concat([off[["SWI"]].assign(Data="Official"), syn[["SWI"]].assign(Data="Synthetic")])
    fig = px.histogram(both, x="SWI", color="Data", histnorm="percent", barmode="group", nbins=7,
                       color_discrete_map={"Official": NAVY, "Synthetic": "#9cc0ea"},
                       labels={"SWI": "Switching intention (1-7)"},
                       title="Spread of switching intention: official vs synthetic")
    fig.update_layout(yaxis_title="Share of respondents (%)", legend=dict(orientation="h", y=1.08, x=0, title=""))
    c2.plotly_chart(style(fig, 440), width="stretch", config=PLOT_CONFIG)
    st.caption("The synthetic records are artificial. They copy the official patterns for the dashboard demo and "
               "add no new information about real users.")

# ---------------------------------------------------------------- Data table
with tabs[8]:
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
with tabs[9]:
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
