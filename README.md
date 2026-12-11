# MFS Analytics Dashboard

**Mobile Financial Service Use, Satisfaction and Switching Intention by Age Group and Occupation in Dhaka, Bangladesh**

Accounting Research Project, Daffodil International University
Author: Aftanur Jahan Jarin (253-58-031), Department of Accounting
Supervisor: S.K.M Shadekul Islam

**Live dashboard:** https://mfs-analytics-dashboard.streamlit.app

## Dashboard
The live dashboard has an **Official (N = 311) / Synthetic (N = 2,500)** toggle, filters for age group, occupation and gender, and ten tabs:
Key findings, Sample profile, Usage (frequency, providers and provider combinations), Satisfaction & quality, Switching intention (group means, heatmap and box plots), What relates to switching (correlation, regression and a correlation heatmap), Survey items (Likert charts for all 43 items), Official vs synthetic, Data table, and Method & sources.

## Research question
*How do mobile financial service usage frequency, satisfaction and switching intention differ across age groups and occupations in Dhaka?*

## Key findings (official data, N = 311)
- Usage frequency does not differ significantly by age group or occupation (chi-square p = 0.198 and p = 0.356). Weekly use is the most common pattern, 95% of respondents use bKash, and 55% use more than one provider.
- Satisfaction is high in every group (about 5.3 out of 7) and does not differ significantly between groups.
- Switching intention does differ, by age group (p = 0.013) and by occupation (p = 0.039). Users aged 28-32 and service holders are the least willing to switch provider; business users are the most willing.
- In the OLS regression (R² = 0.39), satisfaction and ease of use are negatively associated with switching intention, while information literacy and sunk cost are positively associated with it.

These are associations from cross-sectional, self-reported data. They do not show cause and effect.

## Data
| File | Description |
|---|---|
| `data/raw/` | The original dataset package: Excel data, codebook, bilingual questionnaire and README |
| `data/mfs_official_raw.csv` / `_clean.csv` | **Official** data, 311 real respondents |
| `data/mfs_synthetic_2500_raw.csv` / `_clean.csv` | **SYNTHETIC** data, 2,500 artificial records generated from the official data (seed 42); for demonstration only |
| `data/synthetic_validation.csv` | Comparison of the official and synthetic data |

**Official data source (CC BY 4.0):** Toma, T. R., Syed Idrus, S. Z. S., & Mahmud, I. (2026). *Survey dataset on mobile financial service (MFS) switching behavior in Bangladesh* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/hsrjjzj3tx.1

The synthetic records are **not real people**. They keep the official item distributions, correlations and group means, and are used only for the dashboard demo and as a stability check.

## Project structure
```
app.py                    Streamlit + Plotly dashboard (Official / Synthetic toggle)
analysis.ipynb            Full analysis: Load, Overview, Cleaning, EDA, Tests, Visualization
src/generate_synthetic.py Builds the 2,500-record synthetic dataset
src/make_diagram.py       Draws the methodology diagram
research/                 Literature matrix (5 points), research plan, questionnaire
figures/                  Charts used in the report
report/                   IEEE conference paper (DOCX + PDF)
slides/                   14-slide presentation
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To run the notebook in Google Colab, open `analysis.ipynb`. The data files load automatically from this repository.
