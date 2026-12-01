"""Occupation recommender: scores every occupation for one person and groups the results.

The person's answers stay fixed while each occupation supplies its O*NET Work Values, Job Zone and typical salary,
hours, weeks and benefits. Person-only answers add the same amount to every occupation's score, so only the fit terms
(the person's ratings combined with the occupation's Work Values) change the order from one person to the next.
"""
import numpy as np
import pandas as pd

from contracts import PredictRequest
from inputs import build_model_row, fit_details
from schema import IMPORTANCE

MODEL = "A2"  # A1 has no importance ratings, so it would rank occupations the same way for everyone

# O*NET Job Zone a degree usually prepares someone for: zone 4 typically needs a bachelor's, zone 5 a graduate degree
DEGREE_JOB_ZONE = {"Bachelor's": 4, "Master's": 5, "Doctorate": 5, "Professional": 5}
# Job Zones here are averages over the O*NET occupations an NCSES code covers, so they are often fractional
ABOVE_MARGIN = 0.5  # "above" when job_zone >= degree zone + 0.5, i.e. it rounds to a higher zone
BELOW_JOB_ZONE = 3.5  # "below" when job_zone < 3.5: rounds to zone 3 or lower, typically no bachelor's needed

TYPICAL_JOB = ["typical_salary", "typical_hours", "typical_weeks",
               "share_health_insurance", "share_pension", "share_profit_sharing", "share_paid_leave"]
BENEFITS = {"offers_health_insurance": "share_health_insurance", "offers_pension": "share_pension",
            "offers_profit_sharing": "share_profit_sharing", "offers_paid_leave": "share_paid_leave"}
RATING_NAME = {column: api_name for api_name, column, *_ in IMPORTANCE}  # "FACIND" -> "independence"
BANDS = ("strong", "moderate", "weak")

NOTES = [
    "Matches are based on patterns in a national survey of college graduates (NSCG 2023), not guarantees of how "
    "satisfied you would be.",
    "Each occupation is scored with its typical salary, hours and benefits (medians among survey respondents in "
    "that occupation), not your current job's.",
    "Bands are relative to your answers: the top third of occupations are strong matches, the middle third "
    "moderate and the bottom third weak.",
]


def is_scorable(occupation):
    return bool(occupation["has_work_values"]) and occupation["job_zone"] is not None


def not_scored_reason(occupation):
    if not occupation["has_work_values"]:
        return "O*NET has no Work Values for this occupation, so its fit with your values can't be measured."
    return "O*NET has no Job Zone for this occupation, so it can't be compared with your degree."


def tier(job_zone, degree_zone):
    if job_zone >= degree_zone + ABOVE_MARGIN:
        return "above"
    if job_zone < BELOW_JOB_ZONE:
        return "below"
    return "within"


def bands(scores):
    """Top / middle / bottom third of the scores by rank."""
    out = np.empty(len(scores), dtype=object)
    for rank, i in enumerate(np.argsort(-scores, kind="stable")):
        out[i] = BANDS[3 * rank // len(scores)]
    return out


def occupation_request(req, occupation):
    """The person's answers plus the occupation's typical job, as a /predict request for that occupation."""
    return PredictRequest(
        occupation_code=occupation["code"],
        highest_degree=req.highest_degree,
        importance=req.importance.model_dump(),
        salary=occupation["typical_salary"],
        hours_per_week=occupation["typical_hours"],
        weeks_per_year=occupation["typical_weeks"],
        # the model was trained on yes/no answers, so a benefit counts as offered when most respondents had it
        **{flag: None if occupation[share] is None else occupation[share] >= 0.5 for flag, share in BENEFITS.items()},
    )


def occupation_values(pipeline, row, occupation):
    """How the occupation compares with the typical job on each Work Value, and which ratings it pairs with."""
    return [dict(work_value=pair["work_value"],
                 related_ratings=[RATING_NAME[column] for column in pair["person_items"]],
                 level_vs_typical_job=pair["J_z"])
            for pair in fit_details(pipeline, row, occupation)["pairs"]]


def recommend(req, store):
    """req: RecommendRequest (current_occupation_code already checked), store: ModelStore."""
    bundle = store.models[MODEL]
    pipeline, columns = bundle["pipeline"], bundle["columns"]
    degree_zone = DEGREE_JOB_ZONE[req.highest_degree]

    scorable = [o for o in store.occupations if is_scorable(o)]
    rows = [build_model_row(occupation_request(req, o), o, columns) for o in scorable]
    scores = pipeline.predict_proba(pd.concat(rows, ignore_index=True))[:, 1]

    # bands are set across every scorable occupation, the current one included, so a band means the same in each tier
    results = [dict(code=o["code"], label=o["label"], job_zone=o["job_zone"], tier=tier(o["job_zone"], degree_zone),
                    band=band, score=float(score), typical_job={key: o[key] for key in TYPICAL_JOB},
                    n_respondents=o["n_respondents"], values=occupation_values(pipeline, row, o))
               for o, row, score, band in zip(scorable, rows, scores, bands(scores))]
    results.sort(key=lambda r: r["score"], reverse=True)

    current = next((r for r in results if r["code"] == req.current_occupation_code), None)
    notes = list(NOTES)
    if req.current_occupation_code is not None and current is None:
        occupation = store.occupation_by_code[req.current_occupation_code]
        notes.append(f"Your current occupation couldn't be scored: {not_scored_reason(occupation)}")

    return dict(
        degree_job_zone=degree_zone,
        occupations=[r for r in results if r is not current],
        current=current,
        not_scored=[dict(code=o["code"], label=o["label"], reason=not_scored_reason(o))
                    for o in store.occupations if not is_scorable(o)],
        notes=notes,
    )
