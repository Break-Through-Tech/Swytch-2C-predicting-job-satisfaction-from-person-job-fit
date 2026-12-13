# Predicting Job Satisfaction from Person-Job Fit — Break Through Tech x Swytch Careers

This repository contains the machine learning pipeline, exploratory analysis, evaluation scripts, and prototype web application built for **Swytch** as part of the Break Through Tech AI Studio program (Fall 2026). We combined workforce survey data—the National Survey of College Graduates (NSCG), General Social Survey (GSS), and American Job Quality (AJQ) study—with **O\*NET** occupational profiles to test whether person-job fit and personal work values predict job satisfaction beyond baseline job and demographic traits. Our scope covered data cleaning and crosswalk construction, nested feature engineering (`A0` → `A1` → `A2`), model training and evaluation, and an interactive web app (`app/`). We selected **Logistic Regression** as the final model for coefficient-level explainability while retaining **HistGradientBoosting** as a higher-performing benchmark in NSCG + O\*NET experiments. Because job satisfaction shapes retention, engagement, and well-being—yet career matching often relies heavily on pay, credentials, or static titles—quantifying how values and role traits relate to satisfaction gives Swytch practical evidence and a working prototype for role matching.

---

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution |
|------------------|---------------|----------------------------------|
| Jenna Hunte             | @jehunte      | Break Through Tech Coach  |
| Oluwafunmilayo Oshebeyo | @Dee-24r      | Conducted initial EDA on datasets, trained Decision Tree and HistGradientBoosting models, Hyperparameter Tuning, and summarized key findings for the project README. |
| Aaron Ashby             | @aaronashby   | Conducted NSCG research, merged GSS and NSCG surveys with O*NET, conducted EDA and trained logistic regression and HistGradientBoosting models on NSCG + O*NET, and developed FastAPI-based backend |
| Coco Gao                | @Koicoco      | O*NET–GSS crosswalk, fit scoring research, baseline evaluation, and Random Forest modeling |
| Nadia Alexander         | @nalexa3      | Dataset research (FEVS), EDA on FEVS, dataset integration feasibility analysis, UI/UX design and prototyping in Figma, frontend development (React/TypeScript), assessment form development, application testing, and final presentation redesign. |
| Bianca Udeogu           | @biancaudeogu | Cleaned GSS/O*NET data, Trained Logistic Regression and KNN Models on GSS/O*NET, and model evaluation. |
| Roselyn Ojo             | @R0sie-cyber  | Dataset research (FEVS), EDA on FEVS, dataset integration feasibility analysis, UI/UX design and prototyping in Figma, frontend development (React/TypeScript), assessment form development, application testing, and final presentation redesign. |

---

## 🎯 Project Highlights

- Compared Logistic Regression, Decision Trees, neural networks, and HistGradientBoosting across nested feature sets (`A0` → `A1` → `A2`) to predict whether workers are "very satisfied" at work, ultimately selecting Logistic Regression for its coefficient-level interpretability despite HistGradientBoosting achieving stronger performance on the NSCG + O\*NET experiments.
- Built an interactive web application in [app](https://github.com/Break-Through-Tech/Swytch-2C-predicting-job-satisfaction-from-person-job-fit/tree/main/app) connected to the trained model so users can enter profile and work-value details for real-time job satisfaction predictions.
- Reached a test ROC-AUC of **0.71** (up from **0.66** on baseline/O\*NET features alone across **79,800** NSCG + O\*NET records), showing that personal values and person-job fit add signal beyond job basics and occupational profiles.
- Found that pay, work arrangement/context, career stage, and personal work values drive satisfaction more than occupation labels alone, and that satisfaction is multifactorial.

---

## 👩🏽‍💻 Setup and Installation

### 1. Clone the Repository

```bash
git clone [https://github.com/Break-Through-Tech/Swytch-2C-predicting-job-satisfaction-from-person-job-fit.git](https://github.com/Break-Through-Tech/Swytch-2C-predicting-job-satisfaction-from-person-job-fit.git)

cd Swytch-2C-predicting-job-satisfaction-from-person-job-fit

```

### 2. Set Up the Environment & Install Dependencies

Requires **Python 3** (and **Node 20.19+** or **22.12+** for the frontend). Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

```

To run Jupyter notebooks in VS Code, open a notebook, click **Select Kernel** in the top right, and choose `.venv`. Activate `.venv` (`source .venv/bin/activate`) whenever you open a new terminal.

### 3. Datasets & Crosswalks

Survey and occupational files live under `data/`:

* `data/raw/` — Original source files (`gss/`, `onet/`, `ajq/`, `nscg/`, `fevs/`, and downloaded `crosswalks/`). See `docs/` for source details and data access notes.
* `data/interim/` — Cleaned intermediate tables and generated crosswalks (including pre-cleaned O*NET files such as `formatted_work_values.csv` and `formatted_job_zones.csv`).
* `data/processed/` — Analysis-ready merged datasets for training and evaluation.

### 4. Build the Merged Dataset

Run both scripts from the repo root. Crosswalks write to `data/interim/crosswalks/` and the merged dataset to `data/processed/`.

```bash
python src/gss/build_gss_onet_crosswalk.py   # -> data/interim/crosswalks/gss_occ10_work_values.csv
python src/gss/merge_gss_onet.py             # -> data/processed/gss2024_onet_merged.csv

```

1. `build_gss_onet_crosswalk.py` maps each Census 2010 occupation code to O*NET Work Values and Job Zone (one row per code).
2. `merge_gss_onet.py` left-joins GSS 2024 respondents to that crosswalk on `occ10` and prints match rates.

The O*NET inputs (`data/interim/formatted_work_values.csv` and `formatted_job_zones.csv`) are already committed; rerun `notebooks/onet/` only if the source files in `data/raw/onet/` change. See `docs/gss/merge_notes.md` for match rates, flags, and limitations.

### 5. Run Notebooks & the App

* **Explore & train models:** Run the notebooks in `notebooks/` (`nscg/`, `gss/`, `ajq/`, `onet/`, and `models/`) and scripts in `src/` to reproduce data prep, nested feature set comparisons (`A0` → `A1` → `A2`), and evaluation outputs under `results/`.
* **Run the app:** Requires **Python 3** and **Node 20.19+** (or **22.12+**). Trained models and the occupation table are already committed, so NSCG raw data is not required.

```bash
git fetch origin
git checkout feat/53-occupation-recommender

```

**Backend** (terminal 1, from repo root):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r app/backend/requirements.txt
cd app/backend
uvicorn main:app --reload            # [http://127.0.0.1:8000](http://127.0.0.1:8000) (API docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
```

**Frontend** (terminal 2, from repo root):

```bash
cd app/frontend
npm ci
npm run dev                          # open http://localhost:5173

```

The frontend expects the backend at `http://127.0.0.1:8000` (override with `VITE_API_URL`). If the form cannot reach the server, confirm terminal 1 is still running.

---

### Repository Structure

```
├── .vscode/                VS Code workspace settings
├── app/                    Application code and UI components
├── data/
│   ├── raw/                original source files, never edited
│   │   ├── gss/ onet/ ajq/ nscg/ fevs/
│   │   └── crosswalks/     downloaded crosswalks (Census/SOC/NCSES/NSF)
│   ├── interim/            intermediate files produced by our code
│   │   └── crosswalks/     crosswalks generated by scripts in src/
│   └── processed/          analysis-ready datasets
├── docs/                   project documentation, grouped by dataset (see docs/README.md)
│   ├── nscg/ ajq/ gss/ fevs/   data access, cleaning, merge and model notes per dataset
│   ├── project/            challenge overview and getting-started guide
│   └── archive/            superseded plans
├── notebooks/              exploration and modeling, one folder per dataset (gss/, onet/, nscg/, ajq/)
├── results/                model outputs and figures (nscg/ with eda/, rf/ (GSS random forest), ajq/)
├── src/                    reusable, runnable code (gss/, nscg/, fevs/, models/)
├── .gitignore
├── README.md
└── requirements.txt

```

## 🏗️ Project Overview

Built for **Swytch** through Break Through Tech AI Studio (Fall 2026), this project examines whether person-job fit and personal work values predict job satisfaction more effectively than baseline job and demographic traits alone. Using the National Survey of College Graduates (NSCG), General Social Survey (GSS), and American Job Quality (AJQ) study linked to **O*NET** occupational profiles, we handled data cleaning, crosswalk construction, nested feature engineering (`A0` → `A1` → `A2`), model evaluation, and a prototype web app (`app/`). We selected **Logistic Regression** as the final model to prioritize explainability, while keeping **HistGradientBoosting** as a higher-performing benchmark in NSCG + O*NET experiments. Because job satisfaction drives retention, engagement, and well-being—yet matching often leans on pay, credentials, or static job titles—quantifying how values and role traits relate to satisfaction gives Swytch empirical grounding and a prototype for matching workers to roles where they thrive.

---

## 📊 Data Exploration

### Datasets Used

We linked individual survey data with **O*NET** occupational profiles to compare job traits, work values, and person-job fit across worker groups:

* **National Survey of College Graduates (NSCG, 2023):** College-educated U.S. workforce survey (`epcg23.csv`, 94,606 raw rows and 1,096 columns; 79,800 employed respondents with `LFSTAT == 1`), covering work context, employer traits, and personal importance ratings (`FAC*`).
* **General Social Survey (GSS, 2024):** Nationally representative U.S. adult survey (~3,986 starting rows across 48 columns), providing demographic, socioeconomic, and job-satisfaction data (`satjob`) mapped via Census `occ10` codes.
* **American Job Quality Study (AJQ):** Survey data (~18,381 valid respondents) capturing workplace experience and job-quality ratings (`Q4` satisfaction scale) mapped from 2-digit SOC occupation groups (plus healthcare technicians `29-2`).
* **O*NET Database:** Occupational profiles providing six **Work Values** (*Achievement, Independence, Recognition, Relationships, Support, Working Conditions* on a 1–7 Extent scale across 874 O*NET-SOC roles) and **Job Zone** (1–5 preparation/complexity level). We also explored **FEVS** and **ESCO** during discovery and crosswalk planning.

### Data Exploration & Preprocessing

* **Target Binarization ("Top-Boxing"):** Converted multi-point satisfaction scales into binary targets (`1` = high/very satisfied vs. `0` otherwise) and dropped rows with missing target values before training.
* **Crosswalk & Merge Logic:** Built crosswalks linking survey occupation codes to O*NET Work Values and Job Zone, keeping unmapped or non-matching records (such as software developers without O*NET Work Values in NSCG or unmapped groups in AJQ) as `NaN` rather than dropping them.
* **Missingness & Outlier Handling:** Separated structural skips and nonresponse codes from genuine missingness, applied `log1p` transforms/clipping to skewed salary/income fields, and excluded satisfaction sub-facets (`SAT*` in NSCG) from baseline predictors to avoid leakage.

### Key EDA Insights & Challenges

* **Work & Values Outweigh Occupation Alone:** Pay, work arrangement/context, career stage, and personal value ratings carry more signal than occupation labels or O*NET traits alone.
* **Sample & Scope Limits:** NSCG covers only college-educated workers, GSS has right-skewed income and smaller post-filter sample sizes, and coarse occupational groupings (like AJQ 2-digit SOC codes) lose role-level detail when joined to O*NET.
* **Class Imbalance & Non-Causal Scope:** Satisfaction targets are imbalanced (~42–44% positive in primary setups), and survey relationships are correlational rather than causal.

### Selected EDA Visuals (NSCG + O*NET)

**No single feature tracks satisfaction strongly.** Spearman correlation (a rank-based correlation from −1 to 1) between each feature and "very satisfied" tops out at about 0.17. The satisfaction facet items (e.g., satisfaction with responsibility) reach 0.50, which is why we excluded `SAT*` columns from the predictors to avoid leakage.

![Spearman correlation of each NSCG feature and satisfaction facet with "very satisfied"](results/nscg/eda/nscg_feature_correlations.png)

**Personal values matter more than what an occupation offers.** Respondents who rate a factor as very important are more often very satisfied than those who rate it less important, and the gap is widest for Independence, Responsibility, Challenge, and Contribution to society. Moving from a low-offer to a high-offer occupation (on the matching O*NET Work Value) shifts satisfaction by a smaller amount.

![Weighted share very satisfied by personal importance rating and matching O*NET Work Value](results/nscg/eda/nscg_fit_preview.png)

**What people value barely relates to what their occupation offers.** Correlations between personal importance ratings and O*NET Work Values are near zero (the largest is 0.21, Contribution to society vs. Relationships). This is consistent with the modeling results: adding O*NET traits alone (`A1`) lifted ROC-AUC by only +0.003, while adding personal ratings and fit features (`A2`) lifted it by +0.043.

![Spearman correlation between personal importance ratings and O*NET Work Values](results/nscg/eda/nscg_values_vs_onet.png)

---

## 🧠 Model Development

### Models Explored & Primary Model

We evaluated **Logistic Regression**, **Decision Trees**, **Keras neural networks**, and **HistGradientBoosting (`HistGradientBoostingClassifier`)** across datasets and feature sets. We selected **Logistic Regression** as the final model for explainability because its coefficients show how features associate with predicted job satisfaction. **HistGradientBoosting** achieved stronger predictive performance in NSCG + O*NET experiments, so we report it as a benchmark rather than the selected model. Specify the final production/demo configuration here: `[dataset, feature set, target definition, and evaluation split]`.

### Feature Selection & Engineering (`A0` → `A1` → `A2`)

We used three nested feature sets to isolate sources of predictive signal:

* **`A0` (Baseline — 28 raw columns):** Demographics (`AGE`, `SEX_2023`, `RACETHM`, `CTZN`, `MARSTA`, `DGRDG`, `NDGMEMG`), job and work context (`log_salary`, `HRSWK`, `WKSWK`, `tenure_years`, `TELEC`, `TELEFR`, `EMSIZE`, `NEDTP`, `occ_group`, `OCEDRLP`), benefit/expertise flags, and data-quality flags.
* **`A1` (`A0` + O*NET — 35 raw columns):** Adds **O*NET** occupational traits—six Work Values (*Achievement, Independence, Recognition, Relationships, Support, Working Conditions*) and `job_zone`.
* **`A2` (`A1` + Personal Ratings & Person-Job Fit — 44 raw columns + 10 fit features):** Adds nine personal importance ratings (`FACADV`, `FACBEN`, `FACCHAL`, `FACIND`, `FACLOC`, `FACRESP`, `FACSAL`, `FACSEC`, `FACSOC`) and ten `FitFeatures` terms (z-score alignment products plus absolute/signed gaps across five pairs of personal `FAC*` ratings and O*NET Work Values).

### Training Setup & Hyperparameter Tuning

* **Leakage-Free Preprocessing:** Nominal categorical features used `OrdinalEncoder` (passing `NaN` natively to tree/boosting models with `categorical_features` enabled), and `FitFeatures` z-scores were computed strictly within training splits/folds. Unmapped roles (such as software developers without O*NET Work Values) stayed as `NaN`.
* **Tuning & Evaluation Protocol:** We used `class_weight="balanced"`, early stopping (`max_iter=500`, `n_iter_no_change=15`, `validation_fraction=0.1`), and 5-fold cross-validation (`GridSearchCV` over 144 hyperparameter combinations per feature set) optimizing **ROC-AUC**. Classification thresholds maximizing F1 were chosen from inner out-of-fold training predictions, and test sets were evaluated using **ROC-AUC** (with 1,000-sample stratified bootstrap 95% CIs), **PR-AUC**, **F1**, and **Brier score**, alongside paired comparisons against Logistic Regression.

---

## 📈 Results & Key Findings

### HistGradientBoosting Benchmark (NSCG + O*NET)

**HistGradientBoosting** achieved the strongest predictive performance in our NSCG + O*NET experiments and serves as our performance benchmark; **Logistic Regression** was selected as the final model for explainability.

Across the 79,800-respondent NSCG + O*NET dataset (`JOBSATIS == 1` vs. other), tuned `HistGradientBoostingClassifier` benchmark runs improved once personal value ratings and person-job fit features were added:

| Feature Set | Test ROC-AUC (95% CI) | PR-AUC | F1 (Very Satisfied) | Brier Score |
| --- | --- | --- | --- | --- |
| **`A0` (Baseline — 28 raw cols)** | `0.659` [0.651, 0.667] | 0.598 | 0.627 | 0.230 |
| **`A1` (+ O*NET — 35 raw cols)** | `0.662` [0.654, 0.671] | 0.602 | 0.629 | 0.229 |
| **`A2` (+ Ratings & Fit — 44 raw + 10 fit)** | **`0.705`** [0.698, 0.714] | **0.645** | **0.646** | **0.218** |

* Adding **O*NET** traits alone (`A1` vs. `A0`) yielded a small lift (`+0.003` test ROC-AUC), whereas adding personal work-value ratings and fit terms (`A2` vs. `A1`) gained `+0.043` test ROC-AUC (95% CI `[0.037, 0.049]`) and improved calibration and F1.
* Across other experiments, **GSS + O*NET** (~0.62 ROC-AUC with logistic regression) gave broader national coverage without personal importance ratings, while **AJQ (+ O*NET)** reached ~0.84 ROC-AUC (~77% accuracy with logistic regression), driven largely by workplace-experience items closely tied to satisfaction and coarse 2-digit SOC groupings.

### Key Findings & Fairness / Scope Insights

* **Work Context & Values Outweigh Occupation Labels:** Pay (`log_salary` ranked highest in `A2` permutation importance), work arrangement/context, career stage/tenure, and personal value ratings (`FAC*`) provided more signal than occupation codes or O*NET traits alone.
* **Satisfaction Is Multifactorial:** Combining job context, personal values, and fit features beat single-layer baselines, but survey features still omit day-to-day team dynamics, manager support, and company culture.
* **Fairness, Representation & Coverage Caveats:** Because NSCG covers college-educated workers only, some occupations (such as software developers) lack **O*NET** Work Values (`NaN`), and targets are imbalanced (~42–44% positive in primary setups), audit performance across demographic slices, occupation groups, and thresholds before treating scores as career advice.

---

## 🚀 Next Steps

* **Model & Data Limitations:** NSCG-trained models reflect college-educated U.S. respondents, limiting generalization to non-college-educated workers. Some roles (such as software developers) lack **O*NET** Work Values (`NaN`), self-reported satisfaction is correlational rather than causal, and broad groupings (like 2-digit SOC codes in AJQ) lose granular role nuance.
* **Handoff & Next Iterations:** Keep job context, pay, and work-value/fit features central; expand subgroup fairness audits across slices and thresholds; and validate predictions against behavioral outcomes like retention, tenure, and career progression rather than self-reported satisfaction alone.
* **Additional Data & Modeling:** Add company- and team-level signals (manager support, team culture, growth opportunities), test additional workforce surveys, and retrain periodically as Swytch's matching product evolves.

---

## 📝 License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT), subject to Challenge Advisor approval and underlying dataset terms.

---

## 📄 References

* **O*NET Resource Center:** Occupational profiles, Work Values, Job Zones, and crosswalks ([onetcenter.org/crosswalks.html](https://www.onetcenter.org/crosswalks.html)).
* **National Survey of College Graduates (NSCG):** National Center for Science and Engineering Statistics (NCSES), National Science Foundation — college-educated workforce survey (`epcg23.csv`) and documentation ([ncses.nsf.gov](https://ncses.nsf.gov/surveys/national-survey-college-graduates)).
* **General Social Survey (GSS):** NORC at the University of Chicago — nationally representative U.S. adult survey (`GSS2024r3`, `occ10` occupation codes, and job satisfaction items; [gss.norc.org](https://gss.norc.org/get-the-data.html)).
* **American Job Quality Study (AJQ):** Jobs for the Future (JFF), Gallup, Families & Workers Fund, and W.E. Upjohn Institute — survey data on workplace experience, job quality, and satisfaction across occupations ([jff.org](https://www.jff.org/idea/the-american-job-quality-study/)).
* **Additional Frameworks Explored:**
    * **Federal Employee Viewpoint Survey (FEVS):** U.S. Office of Personnel Management ([opm.gov/fevs](https://www.opm.gov/fevs/)). Evaluated for an O*NET merge and ruled out because the 2024 file has no occupation identifier (see `docs/fevs/onet_feasibility.md`).
    * **European Social Survey (ESS) and ESCO:** European Social Survey ([europeansocialsurvey.org](https://www.europeansocialsurvey.org/)) and the European Commission's skills/occupations classification ([esco.ec.europa.eu](https://esco.ec.europa.eu/)). Considered during merge-feasibility scoring but not analyzed or used.
    * **International Social Survey Programme (ISSP):** Work-orientation module, the source of the GSS job-value items (`jobinc`, `jobsec`, `jobpromo`, `jobmeans`) that are absent from the GSS 2024 file ([issp.org](https://issp.org/)).

---

## 🙏 Acknowledgements

Thanks to **Swytch** for hosting this challenge and sharing domain insight on person-job fit and career matching; to our Challenge Advisors, **Jim Thompson** and **Tim Liu**, for technical guidance; to our AI Studio Coach, **Jenna Hunte**, for mentorship; and to the **Break Through Tech AI Studio** team for program support and resources.
