import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from nscg_features import BINARY, CATEGORICAL, FAC, FIT_COLS, FIT_PAIRS, NUMERIC, ONET, FitFeatures
import nscg_lr_baseline as base
from rf_baseline import N_SPLITS, SEED, make_boot_indices

DATA_PATH = Path("data/processed/nscg2023_onet_clean.csv")
OUT_DIR = Path("results/nscg")


class ShuffledFitFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, pairs=None, seed=42):
        self.pairs = pairs
        self.seed = seed

    def _shuffle_fac(self, X):
        df = pd.DataFrame(X).copy()
        rng = np.random.default_rng(self.seed)
        fac_cols = [c for c in FAC if c in df.columns]
        if fac_cols and len(df) > 1:
            perm = rng.permutation(len(df))
            df[fac_cols] = df[fac_cols].to_numpy()[perm]
        return df

    def fit(self, X, y=None):
        self.inner_ = FitFeatures(pairs=self.pairs).fit(self._shuffle_fac(X), y)
        return self

    def transform(self, X):
        return self.inner_.transform(self._shuffle_fac(X))

    def get_feature_names_out(self, input_features=None):
        return self.inner_.get_feature_names_out(input_features)


ABLATION_SETS = {
    "A1": dict(num=NUMERIC + BINARY + ONET, cat=CATEGORICAL, fit_mode="none"),
    "components_only": dict(num=NUMERIC + BINARY + ONET + FAC, cat=CATEGORICAL, fit_mode="none"),
    "A2": dict(num=NUMERIC + BINARY + ONET + FAC, cat=CATEGORICAL, fit_mode="true"),
    "shuffled_control": dict(num=NUMERIC + BINARY + ONET + FAC, cat=CATEGORICAL, fit_mode="shuffled"),
}


def build_ablation_search(spec, c_grid, inner_cv):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    parts = [("num", num_pipe, spec["num"]), ("cat", cat_pipe, spec["cat"])]
    if spec["fit_mode"] == "true":
        parts.append(("fit", Pipeline([
            ("fit", FitFeatures(pairs=FIT_PAIRS)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), FIT_COLS))
    elif spec["fit_mode"] == "shuffled":
        parts.append(("fit", Pipeline([
            ("fit", ShuffledFitFeatures(pairs=FIT_PAIRS, seed=SEED)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), FIT_COLS))
    pipe = Pipeline([
        ("pre", ColumnTransformer(parts)),
        ("clf", LogisticRegression(penalty="l2", class_weight="balanced", solver="lbfgs", max_iter=2000)),
    ])
    return GridSearchCV(pipe, {"clf__C": c_grid}, scoring="roc_auc", cv=inner_cv, n_jobs=-1, refit=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_repeats = 5
    n_boot = 2000
    c_grid = np.logspace(-4, 2, 13)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    df, y, w = base.load_data(DATA_PATH)
    X_sets = {
        name: df[spec["num"] + spec["cat"] + (FIT_COLS if spec["fit_mode"] != "none" else [])]
        .loc[:, lambda d: ~d.columns.duplicated()]
        .copy()
        for name, spec in ABLATION_SETS.items()
    }

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=SEED)
    splits = list(rskf.split(X_sets["A2"], y))
    fingerprint = hashlib.md5(b"".join(te.tobytes() for _, te in splits)).hexdigest()[:10]
    print(f"{len(splits)} outer folds ({n_repeats}x{N_SPLITS}), split fingerprint = {fingerprint}")

    _orig_build_search = base.build_search
    base.build_search = lambda spec, c_grid, inner_cv: build_ablation_search(spec, c_grid, inner_cv)
    try:
        t_start = time.time()
        ablation_names = list(ABLATION_SETS.keys())
        full_results = {
            name: base.run_nested_cv(X_sets[name], y, splits, n_repeats, name, c_grid, inner_cv, ABLATION_SETS[name])
            for name in ablation_names
        }
        print(f"All 4 feature sets completed in {time.time() - t_start:.0f}s")
    finally:
        base.build_search = _orig_build_search

    boot_idx = make_boot_indices(y, n_boot, base.BOOT_SEED)
    point, point_w, boot, boot_w = {}, {}, {}, {}
    for name, res in full_results.items():
        point[name], point_w[name] = base.metrics_both(y, w, res["oof"], res["pred"], None)
        pairs = Parallel(n_jobs=-1, batch_size=20)(
            delayed(base.metrics_both)(y, w, res["oof"], res["pred"], idx) for idx in boot_idx
        )
        boot[name] = pd.DataFrame([p[0] for p in pairs])
        boot_w[name] = pd.DataFrame([p[1] for p in pairs])

    tab = base.ci_table(point, boot)
    tab_w = base.ci_table(point_w, boot_w)
    for title, t in [("unweighted", tab), ("weighted by WTSURVY", tab_w)]:
        wide = (
            t.assign(s=t.apply(lambda r: f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
            .pivot(index="metric", columns="set", values="s")
            .reindex(columns=ablation_names)
        )
        print(f"\n=== Full Pooled OOF metrics ({title}, {n_repeats}x{N_SPLITS} folds, {n_boot} bootstraps) ===")
        print(wide.to_string())

    comparisons = [
        ("components_only", "A1"),
        ("A2", "components_only"),
        ("A2", "A1"),
        ("A2", "shuffled_control"),
    ]
    diffs = []
    for hi_s, lo_s in comparisons:
        for wt, (p, b) in {"unweighted": (point, boot), "weighted": (point_w, boot_w)}.items():
            d = base.paired_diff(b[hi_s], b[lo_s], p[hi_s], p[lo_s], full_results[hi_s]["fold_auc"], full_results[lo_s]["fold_auc"])
            diffs.append(dict(comparison=f"{hi_s} - {lo_s}", weighting=wt, **d))
    diffs_df = pd.DataFrame(diffs)
    print("\n=== Full Paired bootstrap: ROC-AUC differences ===")
    print(diffs_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    tab.to_csv(OUT_DIR / "nscg_fit_check_unweighted.csv", index=False)
    tab_w.to_csv(OUT_DIR / "nscg_fit_check_weighted.csv", index=False)
    diffs_df.to_csv(OUT_DIR / "nscg_fit_check_auc_diffs.csv", index=False)


if __name__ == "__main__":
    main()