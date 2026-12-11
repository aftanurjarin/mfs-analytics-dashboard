README_MFS_Dataset.txt

Dataset Title
Survey Dataset on Mobile Financial Service (MFS) Switching Behavior in Bangladesh

Authors
Tapushe Rabaya Toma
Syed Zulkarnain Syed Idrus
Imran Mahmud

Corresponding Author
Tapushe Rabaya Toma
Assistant Professor, Department of Software Engineering
Daffodil International University, Bangladesh
Email: toma.swe@diu.edu.bd

Dataset Description
This dataset contains survey responses collected from mobile financial service (MFS) users in Bangladesh. The dataset was developed to support research on MFS switching behavior, user perception, satisfaction, switching-related costs, and switching intention. The survey instrument includes validated constructs adapted from prior studies and modified for the MFS context.

The dataset can be used for behavioral research, financial technology (FinTech) adoption studies, customer retention analysis, service-switching research, and comparative studies in emerging economy contexts.

Context and Scope
Country: Bangladesh
Data source location: Urban and peri-urban areas in and around Dhaka, Bangladesh
Target respondents: Mobile financial service users who use MFS at least occasionally
Sample size: 311 valid responses
Sampling method: Non-probability convenience sampling
Data collection mode: Online survey using Google Forms and offline paper-based survey
Measurement scale: 7-point Likert scale
Scale anchors: 1 = Strongly Disagree; 7 = Strongly Agree

Dataset Structure
The final dataset includes 311 observations and 50 dataset columns:
- 7 demographic and MFS usage-related variables
- 43 reflective measurement indicators

Each row represents one respondent. Each column represents either a demographic/service-use variable or a measurement item.

Main Variable Groups
1. Demographic and service-use variables
   - Gender
   - Age Range
   - Education
   - Occupation / Job
   - MFS use status
   - Usage frequency
   - MFS provider used

2. Measurement constructs
   - Ease of Use (EoU)
   - Information Literacy (IL)
   - Information Quality (IQ)
   - Satisfaction (SAT)
   - Sunk Cost (SC)
   - Service Encounter Quality (SEQ)
   - Social Influence (SI)
   - System Quality (SQ)
   - Switching Cost (SWC)
   - Switching Intention (SWI)
   - Transition Cost (TC)

Measurement Items
The dataset includes 43 reflective measurement indicators. Items are coded using construct abbreviations and item numbers, for example:
- IQ1-IQ4
- SQ1-SQ4
- SEQ1-SEQ4
- SAT1-SAT4
- EoU1-EoU4
- SI1-SI4
- TC1-TC4
- SC1-SC4
- SWC1-SWC4
- IL1-IL4
- SWI1-SWI3

Reverse-Coded Items
The following items were reverse-coded before analysis:
- EoU1
- IL1
- IL2

EoU1, IL1, and IL2 should be reverse-coded before computing construct-level scores using the following formula:
Reversed score = 8 - Raw score

For example, if a respondent selected 2 for a reverse-coded item, the reversed score becomes 6.

Recommended Files in the Dataset Package
The complete dataset package should include:
1. MFS_Switching_Behavior_Dataset_Bangladesh.xlsx
   - Contains anonymized row-level survey responses.
2. Codebook_MFS_Switching_Behavior_Bangladesh.xlsx
   - Provides variable names, descriptions, response coding, scale type, and measurement sources.
3. Survey_Questionnaire_English_Bengali.pdf
   - Contains the survey questionnaire in English and Bengali.
4. Analysis_Output_Summary.xlsx
   - Contains descriptive statistics, reliability estimates, validity matrices, HTMT values, and VIF diagnostics.
5. README_MFS_Dataset.txt
   - Provides documentation and reuse guidance for the dataset.
6. Ethical_Approval_DIU.pdf
   - Optional supporting document if the authors choose to make the approval letter publicly available.

Data Cleaning and Missing Data Handling
The dataset was screened for completeness and consistency before analysis. Responses with unanswered measurement indicators were excluded. Responses showing flat response patterns, where the same rating value was selected across all measurement items, were also excluded as possible careless responses. Listwise deletion was applied, and no missing value imputation was performed. The final dataset contains 311 complete responses with no missing data points in the measurement variables.

Analysis Software
The following tools were used:
- Google Forms: Online survey data collection
- Microsoft Excel: Data cleaning, tabulation, and dataset preparation
- SmartPLS 3: Reliability, convergent validity, discriminant validity, HTMT, and VIF analysis

Suggested Analytical Uses
Researchers may use this dataset for:
- PLS-SEM analysis
- CB-SEM analysis
- Regression analysis
- Measurement model validation
- Multi-group analysis using demographic variables
- Comparative FinTech studies
- MFS adoption, retention, and switching behavior research
- Emerging economy digital financial service research

Recommended Statistical Checks Before Reuse
Future users are advised to perform the following checks before conducting structural analysis:
- Descriptive statistics
- Reliability analysis
- Convergent validity using AVE
- Discriminant validity using Fornell-Larcker and HTMT
- Multicollinearity assessment using VIF
- Common method bias assessment
- Measurement invariance testing if conducting cross-group or cross-country comparisons

Ethical Approval
This study was reviewed and approved by the Ethical Review Committee (ERC), Division of Research (DoR), Daffodil International University, Bangladesh.
Approval Reference: ERC/DoR/20260611

Participation was voluntary, informed consent was obtained prior to data collection, and respondents were informed about their right to withdraw at any stage. No personally identifiable information was collected. The dataset was anonymized before analysis and sharing.

Privacy and Data Protection
The dataset does not include names, phone numbers, email addresses, financial account numbers, passwords, transaction histories, or any personally identifiable information. The data are intended for academic and research purposes only.

Limitations
Users of this dataset should consider the following limitations:
- The data are cross-sectional and collected at one point in time.
- The data are self-reported and may be subject to social desirability or recall bias.
- The sample was collected using non-probability convenience sampling.
- The field data were collected mainly from urban and peri-urban areas in and around Dhaka, Bangladesh.
- Students represent a large portion of the sample, which may influence generalizability.
- The dataset is specific to the Bangladeshi MFS context and should be validated before use in other countries or service contexts.

Suggested Citation
After the dataset is published in Mendeley Data, please cite it as follows:

Toma, T. R., Syed Idrus, S. Z. S., & Mahmud, I. (2026). Survey dataset on mobile financial service (MFS) switching behavior in Bangladesh. Mendeley Data, V1. https://doi.org/[insert DOI]

Data Availability
The dataset is intended to be deposited in Mendeley Data. The DOI should be added after the dataset is published.

License
Please specify the license selected in Mendeley Data. Recommended: CC BY 4.0, if the authors agree to allow reuse with proper attribution.

Contact
For questions about the dataset, contact:
Tapushe Rabaya Toma
Email: toma.swe@diu.edu.bd
