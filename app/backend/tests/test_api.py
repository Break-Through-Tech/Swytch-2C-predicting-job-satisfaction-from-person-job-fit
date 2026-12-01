import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from contracts import RecommendRequest
from inputs import build_model_row, salary_to_features
from main import app
from nscg_features import CATEGORICAL
from recommend import TYPICAL_JOB, occupation_request, tier
from schema import CATEGORICAL as CATEGORICAL_FIELDS, IMPORTANCE

warnings.filterwarnings("ignore")

CLEAN_CSV = Path(__file__).resolve().parents[3] / "data" / "processed" / "nscg2023_onet_clean.csv"
CIVIL_ENGINEERS = "530860"

SAMPLE = {
    "occupation_code": CIVIL_ENGINEERS, "salary": 85000, "hours_per_week": 40, "age": 35, "tenure_years": 4,
    "importance": {"advancement": 3, "benefits": 4, "challenge": 4, "independence": 3, "location": 2,
                   "responsibility": 3, "salary": 4, "security": 4, "society": 2},
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"A1", "A2"}


def test_schema_options_match_the_trained_encoder(client):
    names = {f["name"] for f in client.get("/schema").json()["fields"]}
    assert "occupation_code" in names and "importance.salary" in names
    encoder = app.state.store.models["A2"]["pipeline"].named_steps["pre"].named_transformers_["cat"] \
        .named_steps["onehot"]
    trained = dict(zip(CATEGORICAL, encoder.categories_))
    for _api_name, (column, _label, options) in CATEGORICAL_FIELDS.items():
        assert {o["value"] for o in options} == set(trained[column]), column


def test_schema_importance_questions_have_short_labels(client):
    fields = {f["name"]: f for f in client.get("/schema").json()["fields"]}
    assert fields["importance.salary"]["label"] == "How important is: Salary?"
    assert fields["importance.salary"]["short_label"] == "Salary"
    assert all(f["short_label"] for name, f in fields.items() if name.startswith("importance."))
    assert fields["occupation_code"]["short_label"] is None


def test_occupations(client):
    occupations = client.get("/occupations").json()
    assert len(occupations) == 129
    labels = [o["label"] for o in occupations]
    assert labels == sorted(labels)
    assert any(not o["has_work_values"] for o in occupations)


def test_predict_known_input(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["A2"]["probability"] == pytest.approx(0.5212117, abs=1e-6)
    assert body["A1"]["probability"] == pytest.approx(0.5371163, abs=1e-6)
    assert body["A2"]["predicted_very_satisfied"] is True
    assert body["fit"]["available"] is True
    assert [p["work_value"] for p in body["fit"]["pairs"]] == [
        "Achievement", "Independence", "Recognition", "Relationships", "Working Conditions"]
    independence = body["fit"]["pairs"][1]
    assert independence["person_items"] == ["FACIND", "FACRESP"] and independence["P"] == 3.0


def test_predict_only_occupation_required(client):
    assert client.post("/predict", json={"occupation_code": CIVIL_ENGINEERS}).status_code == 200


@pytest.mark.parametrize("change", [
    {"importance": {"salary": 7}},
    {"salary": -5},
    {"hours_per_week": 120},
    {"sex": "unknown"},
    {"occupation_code": "not-a-code"},
    {"made_up_field": 1},
])
def test_predict_rejects_invalid_input(client, change):
    r = client.post("/predict", json={**SAMPLE, **change})
    assert r.status_code == 422
    assert r.json()["detail"][0]["field"] and r.json()["detail"][0]["message"]


def test_predict_without_work_values_still_predicts(client):
    code = next(o["code"] for o in client.get("/occupations").json() if not o["has_work_values"])
    r = client.post("/predict", json={**SAMPLE, "occupation_code": code})
    assert r.status_code == 200
    body = r.json()
    assert body["fit"]["available"] is False and body["fit"]["reason"]
    assert body["fit"]["pairs"][0]["J"] is None
    assert 0 <= body["A2"]["probability"] <= 1


def test_insights(client):
    insights = client.get("/insights").json()
    assert insights["A2"]["ROC-AUC"]["value"] == pytest.approx(0.693, abs=1e-3)


def test_cors_allows_local_frontend(client):
    r = client.options("/predict", headers={"Origin": "http://localhost:5173",
                                            "Access-Control-Request-Method": "POST"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_salary_features():
    zero = salary_to_features(0)
    assert zero["salary_zero"] == 1 and np.isnan(zero["log_salary"])
    low = salary_to_features(500)
    assert low["salary_low"] == 1 and low["log_salary"] == pytest.approx(np.log(1000))
    top = salary_to_features(650_000)
    assert top["salary_topcoded"] == 1 and top["log_salary"] == pytest.approx(np.log(976_934))
    normal = salary_to_features(85_000)
    assert (normal["salary_zero"], normal["salary_low"], normal["salary_topcoded"]) == (0, 0, 0)


@pytest.mark.skipif(not CLEAN_CSV.exists(), reason="cleaned NSCG data is gitignored; rebuild it to run this")
def test_form_answers_reproduce_training_rows():
    """Rebuild respondents' form answers from the cleaned data and check we get their training features back."""
    df = pd.read_csv(CLEAN_CSV, dtype=str)
    df = df[(df.salary_topcoded == "False") & (df.hours_topcoded == "False")].head(300)
    store = app.state.store
    columns = store.models["A2"]["columns"]
    expected_all = pd.read_csv(CLEAN_CSV, dtype=str).loc[df.index]

    def num(value):
        return None if pd.isna(value) else float(value)

    def flag(value):
        return None if pd.isna(value) else value in ("True", "1", "1.0")

    from contracts import PredictRequest
    for idx, r in df.iterrows():
        req = PredictRequest(
            occupation_code=r.N3OCPR, salary=num(r.SALARY), hours_per_week=num(r.HRSWK), weeks_per_year=num(r.WKSWK),
            tenure_years=num(r.tenure_years), age=num(r.AGE),
            employer_size=None if pd.isna(r.EMSIZE) else int(r.EMSIZE),
            degree_relatedness=None if pd.isna(r.OCEDRLP) else int(r.OCEDRLP),
            telework_days=None if pd.isna(r.TELEFR) else int(float(r.TELEFR)),
            sex=r.SEX_2023 if pd.notna(r.SEX_2023) else None,
            race_ethnicity=r.RACETHM if pd.notna(r.RACETHM) else None,
            citizenship=r.CTZN if pd.notna(r.CTZN) else None,
            marital_status=r.MARSTA if pd.notna(r.MARSTA) else None,
            highest_degree=r.DGRDG if pd.notna(r.DGRDG) else None,
            degree_field=r.NDGMEMG if pd.notna(r.NDGMEMG) else None,
            employer_type=r.NEDTP if pd.notna(r.NEDTP) else None,
            telework=r.TELEC if pd.notna(r.TELEC) else None,
            offers_health_insurance=flag(r.JOBINS), offers_pension=flag(r.JOBPENS),
            offers_profit_sharing=flag(r.JOBPROFT), offers_paid_leave=flag(r.JOBVAC),
            expertise_natural_sci_eng=flag(r.MGRNAT), expertise_other=flag(r.MGROTH),
            expertise_social_sci=flag(r.MGRSOC),
            importance={api: num(r[col]) and int(float(r[col])) for api, col, *_ in IMPORTANCE})
        got = build_model_row(req, store.occupation_by_code[r.N3OCPR], columns).iloc[0]
        want = expected_all.loc[idx]
        assert got["occ_group"] == want.N3OCPR[:2]
        for col in columns:
            if col == "occ_group":
                continue
            if col in CATEGORICAL:
                assert (got[col] == want[col]) or (pd.isna(got[col]) and pd.isna(want[col])), (idx, col)
                continue
            truth = {"True": 1.0, "False": 0.0}.get(want[col], want[col])
            truth = np.nan if pd.isna(truth) else float(truth)
            if col == "log_salary":  # training clips implausibly low salaries at log($1,000)
                truth = max(truth, np.log(1000))
            assert got[col] == pytest.approx(truth, nan_ok=True), (idx, col)


# ----------------------------------------------------------------------------- /recommend
SOFTWARE_DEVELOPERS = "110590"  # no O*NET Work Values
OTHER_TEACHERS = "783000"  # 49.8% of respondents are offered health insurance
VALUES_CHALLENGE = {"advancement": 4, "benefits": 2, "challenge": 4, "independence": 4, "location": 1,
                    "responsibility": 4, "salary": 1, "security": 1, "society": 4}
VALUES_SECURITY = {"advancement": 1, "benefits": 4, "challenge": 1, "independence": 1, "location": 4,
                   "responsibility": 1, "salary": 4, "security": 4, "society": 1}
BACHELORS = {"importance": VALUES_CHALLENGE, "highest_degree": "Bachelor's"}


def recommend(client, **changes):
    r = client.post("/recommend", json={**BACHELORS, **changes})
    assert r.status_code == 200, r.json()
    return r.json()


@pytest.fixture(scope="module")
def bachelors(client):
    return recommend(client)


def test_recommend_scores_every_occupation_with_work_values_once(client, bachelors):
    occupations = client.get("/occupations").json()
    scored = [o["code"] for o in bachelors["occupations"]]
    assert len(scored) == len(set(scored)) == 126
    assert {o["code"] for o in bachelors["not_scored"]} == {o["code"] for o in occupations if not o["has_work_values"]}
    assert all(o["reason"] for o in bachelors["not_scored"])
    scores = [o["score"] for o in bachelors["occupations"]]
    assert scores == sorted(scores, reverse=True)


def test_recommend_bands_are_thirds_of_the_scores(bachelors):
    occupations = bachelors["occupations"]
    assert [o["band"] for o in occupations] == ["strong"] * 42 + ["moderate"] * 42 + ["weak"] * 42


@pytest.mark.parametrize("job_zone, expected", [
    (5.0, "above"), (4.5, "above"), (4.49, "within"), (4.0, "within"), (3.5, "within"), (3.49, "below"), (2.0, "below"),
])
def test_tier_boundaries_for_a_bachelors_degree(job_zone, expected):
    assert tier(job_zone, degree_zone=4) == expected


def test_recommend_tiers_follow_the_degree(client, bachelors):
    assert bachelors["degree_job_zone"] == 4
    expected = {"above": lambda zone: zone >= 4.5, "below": lambda zone: zone < 3.5,
                "within": lambda zone: 3.5 <= zone < 4.5}
    for o in bachelors["occupations"]:
        assert expected[o["tier"]](o["job_zone"]), (o["label"], o["tier"], o["job_zone"])
    assert {o["tier"] for o in bachelors["occupations"]} == {"within", "above", "below"}

    doctorate = recommend(client, highest_degree="Doctorate")
    assert doctorate["degree_job_zone"] == 5
    assert "above" not in {o["tier"] for o in doctorate["occupations"]}


def test_recommend_degree_alone_does_not_reorder(client, bachelors):
    """The degree only feeds the model as a person-only answer, which shifts every score by the same log-odds."""
    doctorate = recommend(client, highest_degree="Doctorate")
    assert [o["code"] for o in doctorate["occupations"]] == [o["code"] for o in bachelors["occupations"]]


def test_recommend_different_values_give_different_matches(client, bachelors):
    """Two people with opposite ratings share at most 6 of their top 10 occupations within reach (measured: 4)."""
    security = recommend(client, importance=VALUES_SECURITY)

    def top_within(body):
        within = [o["code"] for o in body["occupations"] if o["tier"] == "within"]
        return set(within[:10])

    assert len(top_within(bachelors) & top_within(security)) <= 6


def test_recommend_explains_values_and_typical_job(bachelors):
    occupation = bachelors["occupations"][0]
    assert set(occupation["typical_job"]) == set(TYPICAL_JOB)
    assert occupation["n_respondents"] > 0
    values = {v["work_value"]: v for v in occupation["values"]}
    assert list(values) == ["Achievement", "Independence", "Recognition", "Relationships", "Working Conditions"]
    assert values["Independence"]["related_ratings"] == ["independence", "responsibility"]
    assert values["Working Conditions"]["related_ratings"] == ["salary", "benefits", "security"]
    assert all(isinstance(v["level_vs_typical_job"], float) for v in values.values())
    assert any("not guarantees" in note for note in bachelors["notes"])


def test_occupation_request_uses_the_typical_job(client):
    store = app.state.store
    teachers = store.occupation_by_code[OTHER_TEACHERS]
    req = occupation_request(RecommendRequest(**BACHELORS), teachers)
    assert req.salary == teachers["typical_salary"] and req.hours_per_week == teachers["typical_hours"]
    assert teachers["share_health_insurance"] < 0.5 and req.offers_health_insurance is False
    assert teachers["share_pension"] >= 0.5 and req.offers_pension is True
    assert req.importance.model_dump() == VALUES_CHALLENGE and req.highest_degree == "Bachelor's"


def test_recommend_current_occupation_is_scored_separately(client, bachelors):
    body = recommend(client, current_occupation_code=CIVIL_ENGINEERS)
    assert body["current"]["code"] == CIVIL_ENGINEERS
    assert CIVIL_ENGINEERS not in {o["code"] for o in body["occupations"]}
    assert len(body["occupations"]) == len(bachelors["occupations"]) - 1
    in_full_list = next(o for o in bachelors["occupations"] if o["code"] == CIVIL_ENGINEERS)
    assert body["current"]["band"] == in_full_list["band"]


def test_recommend_current_occupation_without_work_values(client):
    body = recommend(client, current_occupation_code=SOFTWARE_DEVELOPERS)
    assert body["current"] is None
    assert any("couldn't be scored" in note for note in body["notes"])


@pytest.mark.parametrize("change, field", [
    ({"importance": {**VALUES_CHALLENGE, "salary": 5}}, "importance.salary"),
    ({"importance": {k: v for k, v in VALUES_CHALLENGE.items() if k != "society"}}, "importance.society"),
    ({"highest_degree": "High school"}, "highest_degree"),
    ({"age": 30}, "age"),
    ({"current_occupation_code": "not-a-code"}, "current_occupation_code"),
])
def test_recommend_rejects_invalid_input(client, change, field):
    r = client.post("/recommend", json={**BACHELORS, **change})
    assert r.status_code == 422
    assert r.json()["detail"][0]["field"] == field


def test_recommend_requires_a_degree(client):
    r = client.post("/recommend", json={"importance": VALUES_CHALLENGE})
    assert r.status_code == 422 and r.json()["detail"][0]["field"] == "highest_degree"


def test_occupations_json_has_typical_job_details(client):
    occupations = app.state.store.occupations
    assert len(occupations) == 129
    for occupation in occupations:
        assert all(key in occupation for key in [*TYPICAL_JOB, "n_respondents"]), occupation["code"]
        assert occupation["n_respondents"] > 0 and occupation["typical_salary"] > 0, occupation["code"]
