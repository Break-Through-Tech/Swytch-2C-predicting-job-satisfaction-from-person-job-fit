# Documentation Index

Project documentation, grouped by dataset. The top-level [README](../README.md) covers the project overview and setup.

## In `docs/`

| Folder | What lives there |
|---|---|
| [`nscg/`](nscg/) | NSCG (the dataset behind the app's model): [raw data access](nscg/data_access.md) |
| [`ajq/`](ajq/) | American Job Quality (supporting dataset): [O*NET merge and EDA notes](ajq/onet_project_documentation.md), [logistic regression report](ajq/logistic_regression_progress_report.md), [neural network report](ajq/neural_network_progress_report.md) |
| [`gss/`](gss/) | GSS 2024 + O*NET: [data cleaning](gss/data_cleaning.md), [data dictionary](gss/data_dictionary.md), [merge notes](gss/merge_notes.md) |
| [`fevs/`](fevs/) | FEVS + O*NET: [merge feasibility](fevs/onet_feasibility.md) (ruled out) |
| [`project/`](project/) | Program onboarding and the challenge overview from Break Through Tech and Swytch |
| [`archive/`](archive/) | Superseded plans, e.g. the [agentic career coach plan](archive/agentic_career_coach_plan.md) |

## Elsewhere in the repo

Docs that stay next to the code or results they describe:

- [`app/backend/README.md`](../app/backend/README.md): backend setup and API
- [`app/frontend/README.md`](../app/frontend/README.md): frontend setup
- [`results/nscg/nscg_fit_check_summary.md`](../results/nscg/nscg_fit_check_summary.md): NSCG model fit-check results
