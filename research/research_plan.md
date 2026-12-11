# Research Plan: Mobile Financial Service Use by Age Group and Occupation in Dhaka, Bangladesh

Course: Accounting Research Project, Daffodil International University
Assignment title: #53, "Mobile Financial Service Use by Age Group or Occupation"
Refined title: **Mobile Financial Service Use, Satisfaction and Switching Intention by Age Group and Occupation in Dhaka, Bangladesh**

---

## PHASE 1: Literature collection (Google Scholar)

Search strings used (following sir's method):
- `intitle:"bangladesh" AND "mobile financial service"`
- `intitle:"bangladesh" AND (bKash OR "mobile banking") AND (adoption OR switching OR satisfaction)`
- `"mobile financial services" Bangladesh UTAUT age occupation`

Filter: peer-reviewed journals, mostly 2021-2025, plus one classic theory paper (UTAUT) and one official data source (Global Findex).
Each paper was checked on the publisher page, RePEc/IDEAS, DOAJ or the World Bank site. Papers that could not be checked were dropped.
Journal quartile and ABS notes in the matrix are approximate. **Confirm each one with the "Rapid Journal Quality Check" Chrome extension on Google Scholar before submission.**

Full five-point matrix: `research/literature_matrix.csv` (L1-L8).

### Five points per paper (summary)

| ID | Paper | 1. Main dilemma | 2. What they did | 3. How | 4. Data | 5. What is left |
|---|---|---|---|---|---|---|
| L1 | Demirgüç-Kunt et al. 2022, Global Findex (World Bank) | Who owns accounts and mobile money? | Global ownership survey | Descriptive, by country, gender and income | ~1,000 adults per country, 2021 | BD mobile money is 29% at country level only. Nothing on occupation, nothing on Dhaka. |
| L2 | Lee et al. 2021, AEJ: Applied | Does bKash improve migrant family welfare? | bKash training experiment | RCT | Rural NW households and Dhaka migrants | Covers poor migrants only. Nothing on urban users' satisfaction or switching. |
| L3 | Hassan et al. 2022, *Information* | What drives mobile fintech adoption intention? | Extended UTAUT | PLS-SEM | N=218, Dhaka, Google Forms, 7-pt Likert | Dhaka-only sample, small. Authors call for demographic moderators. |
| L4 | Rizvee et al. 2025, *JRFM* | Why do rural users continue MFS? | Expectation Confirmation Model | SEM in R | N=400 rural users | Rural only. No age or occupation comparison. |
| L5 | Ahmed et al. 2025, *SSHO* | Why do MFS customers switch? | Theory of Planned Behaviour switching model | SEM | N=405 BD customers | Explains drivers only. No group comparison by age or occupation. |
| L6 | Hazra 2021, *EJISDC* | What does MFS enable for different users? | Affordance study | Qualitative interviews | 55 interviews, Dhaka | Shows use differs by occupation, but does not measure the difference. |
| L7 | Venkatesh et al. 2003, *MIS Quarterly* | Which factors explain technology acceptance, and for whom? | UTAUT | Field studies with moderators | Employees in 4 organisations | Age moderates acceptance, but this must be tested in each context. |
| L8 | Toma et al. 2026, Mendeley Data (DIU) | Quality, satisfaction, costs and switching intention | Validated 43-item MFS survey | SmartPLS validation | N=311, Dhaka, 7-pt Likert | No analysis yet by age or occupation. Its README suggests multi-group analysis as a reuse. |

---

## PHASE 2: Synthesis

### The main dilemma
MFS (bKash, Nagad, Rocket and others) is now part of daily life in Bangladesh: 29% of adults hold a mobile money account (L1). Using MFS can raise household welfare (L2). Prior work explains **why** people adopt, continue or switch MFS using SEM models (L3, L4, L5). Theory says **age** changes how people accept technology (L7), and interviews show that **occupation** shapes what MFS means to users (L6).

**But no study shows, with numbers, whether usage frequency, satisfaction and switching intention actually differ between age groups and occupations of urban Bangladeshi users.** Providers and policymakers therefore do not know which groups are loyal and which groups are at risk of leaving.

### Contribution (gap we fill)
1. A descriptive and inferential **group comparison** by age and occupation, which the SEM papers do not report.
2. The first secondary analysis of the 2026 DIU MFS dataset (L8).
3. An open **Streamlit analytics dashboard** with an *Official (N=311) / Synthetic (N=2,500)* toggle. The dashboard lets anyone repeat the comparisons.

### Main research question (19 words, active voice)
> **How do mobile financial service usage frequency, satisfaction and switching intention differ across age groups and occupations in Dhaka?**

### Supporting questions
- **SQ1:** How do usage frequency and the number of providers used vary by age group and occupation?
- **SQ2:** Do satisfaction, ease of use and service-quality perceptions differ across age groups and occupations?
- **SQ3:** Does switching intention differ across age groups and occupations? Which perceptions move together with it?
- **SQ4:** Does a synthetic sample of 2,500 respondents, generated from the official data, reproduce the official patterns?

### Hypotheses
- **H1:** Usage frequency is associated with age group and with occupation (chi-square test).
- **H2:** Mean satisfaction differs across age groups and across occupations (one-way ANOVA, with Kruskal-Wallis as a check).
- **H3:** Mean switching intention differs across age groups and across occupations (one-way ANOVA, with Kruskal-Wallis as a check).
- **H4:** Switching intention is associated with satisfaction, ease of use, switching-cost perceptions and information literacy, after controlling for age group and occupation (OLS regression).

> Note: all results show association, not causation. The data are cross-sectional and self-reported.

### Incremental methodology (step by step)

| Step | What | Specific method / tool | Output |
|---|---|---|---|
| 1 | Load data | pandas `read_excel` / `read_csv` from GitHub raw link | DataFrame |
| 2 | Overview | `shape`, `info`, `describe`, `value_counts` | Data profile |
| 3 | Cleaning | Rename columns, strip text, fix the age label's dash, split the multi-provider text into dummies (bKash, Nagad, Rocket and others), check missing values and duplicates, check that Likert values lie in 1-7, check reverse-coded items | Clean dataset |
| 4 | Construct scores | Mean of items per construct (IQ, SQ, SEQ, SAT, EoU, SI, TC, SC, SWC, IL, SWI); reliability with Cronbach's alpha (NumPy formula) | 11 scores |
| 5 | EDA by group | Crosstabs (`pd.crosstab`), group means (`groupby`) | Tables |
| 6 | Tests | Chi-square (H1), ANOVA + Kruskal-Wallis (H2, H3), Pearson correlation and OLS (H4) using SciPy and statsmodels | p-values, effect sizes |
| 7 | Visualisation | Matplotlib/Seaborn: bar, stacked bar, box, heatmap and coefficient plots, each with a title, axis labels and an interpretation | Figures |
| 8 | Synthetic data | Generate 2,500 records from the official data (see protocol below); compare distributions and test results | Synthetic CSV + comparison table |
| 9 | Dashboard | Streamlit + Plotly with an Official/Synthetic toggle, KPI cards, filters and tabs | `app.py` |
| 10 | Deploy and report | GitHub push, Streamlit Community Cloud, IEEE report, slides | Live link, PDF |

Methodology diagram: `figures/fig0_methodology.png`

### Data collection protocol and dataset parameters
**Official dataset (secondary data):**
- Source: Toma, Syed Idrus & Mahmud (2026), Mendeley Data V1, DOI 10.17632/hsrjjzj3tx.1. Licence and attribution must be followed.
- Population: MFS users in urban and peri-urban areas in and around Dhaka.
- Sampling: non-probability convenience sampling, via Google Forms and paper forms.
- Sample: N = 311 valid responses, with no missing values. Careless (flat-line) responses were removed by the authors.
- Ethics: DIU ERC approval ERC/DoR/20260611. The data are anonymised.
- Variables:
  - Gender, Age Range (18-22, 23-27, 28-32, Above 32), Education, Job (Student, Service Holder, Business, Others)
  - Usage frequency (Daily, Weekly, Monthly, Occasionally) and providers used (multi-response)
  - 43 Likert items (1 = strongly disagree … 7 = strongly agree)
- Reverse-coded items: EoU1, IL1 and IL2. The README says to reverse them. However, in the shared file, EoU1 already correlates positively with EoU2-EoU4, and the authors' published EoU mean (5.185) matches the stored values without reversal. **So these items are treated as already reverse-coded and used as stored.** This decision is reported as a limitation.

**Synthetic dataset (N = 2,500, clearly labelled SYNTHETIC):**
- Purpose: the course requires it. It is used to demonstrate the dashboard and to check that the analysis is stable. It is **never** reported as real respondents.
- Method:
  1. Sample demographics (age × job jointly, then gender, education, frequency and providers within each cell) from the official joint frequencies.
  2. Generate Likert items with a Gaussian copula: use the official item correlation matrix and each item's own 1-7 distribution, with the means within each age × job group preserved.
  3. Fixed seed `np.random.default_rng(42)`, so the data are random but reproducible.
- A small, documented share of realistic errors is injected into the raw synthetic copy (duplicates, blank cells, label variants). This lets the cleaning step be demonstrated.
- Validation: compare the official and synthetic data on proportions, construct means, the correlation matrix and the direction of the test results.

### Questionnaire
The full bilingual (English/Bangla) instrument comes with the dataset: `data/raw/Survey_Questionnaire_English_Bengali.pdf`.
`research/questionnaire.md` lists the sections used in this study.

### Expected outputs
- Notebook (`analysis.ipynb`) with the 6 class steps
- Clean official CSV, synthetic CSV and a comparison table
- About 8 figures plus the methodology diagram
- Live Streamlit dashboard and GitHub repository
- IEEE report (PDF), including a table comparing our results with prior studies (L3, L5, L1)
- 14-slide presentation
