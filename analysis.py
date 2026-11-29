"""Run the Titanic preprocessing comparison and write reproducible results."""

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import LogisticRegression, RandomForest

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATA_BLOB = "5ca531f5d70ce01e61bd7cf8b9f02b016dad4cd0"
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL = ["sex", "embarked"]
BASE_COLUMNS = ["pclass", "sibsp", "parch", "fare"]
METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "auc"]
MODELS = {"LR": LogisticRegression, "RF": RandomForest}
SEED = 42


@dataclass(frozen=True)
class Config:
    imputation: str
    encoding: str
    scaling: str
    selection: bool = False
    derived: bool = True


EXP1 = Config("mean", "onehot", "standard")
CONFIGS = {
    "Base": Config("none", "none", "none", derived=False),
    "Exp-1": EXP1,
    "Exp-2": Config("median", "ordinal", "minmax", selection=True),
    "Exp-3": Config("mode", "onehot", "robust", selection=True),
    "Median only": replace(EXP1, imputation="median"),
    "Mode only": replace(EXP1, imputation="mode"),
    "Ordinal only": replace(EXP1, encoding="ordinal"),
    "MinMax only": replace(EXP1, scaling="minmax"),
    "Robust only": replace(EXP1, scaling="robust"),
    "No scaling": replace(EXP1, scaling="none"),
    "Top 6 only": replace(EXP1, selection=True),
    "No derived": replace(EXP1, derived=False),
}
MAIN = ["Base", "Exp-1", "Exp-2", "Exp-3"]


def load_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(DATA_URL, path)
    raw = path.read_bytes()
    blob_hash = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob_hash != DATA_BLOB:
        raise ValueError("Unexpected Titanic CSV version. Use the original public CSV.")
    return pd.read_csv(path)


def split_rows(y):
    rng = np.random.default_rng(SEED)
    training, testing = [], []
    for label in [0, 1]:
        indexes = rng.permutation(np.flatnonzero(y == label))
        test_size = round(len(indexes) * 0.2)
        testing.extend(indexes[:test_size])
        training.extend(indexes[test_size:])
    return rng.permutation(training), rng.permutation(testing)


def cross_validation_rows(y, n_folds=5):
    rng = np.random.default_rng(SEED)
    groups = [
        np.array_split(rng.permutation(np.flatnonzero(y == label)), n_folds)
        for label in [0, 1]
    ]
    for i in range(n_folds):
        valid = np.sort(np.concatenate([group[i] for group in groups]))
        train = np.setdiff1d(np.arange(len(y)), valid)
        yield train, valid


def anova_scores(x, y):
    one, zero = x[y == 1], x[y == 0]
    one_mean, zero_mean = one.mean(axis=0), zero.mean(axis=0)
    between = len(one) * len(zero) / len(x) * (one_mean - zero_mean) ** 2
    within = ((one - one_mean) ** 2).sum(axis=0)
    within += ((zero - zero_mean) ** 2).sum(axis=0)
    return np.divide(
        between * (len(x) - 2), within,
        out=np.zeros_like(between), where=within > 0,
    )


class Pipeline:
    """Fit fills, encodings, scales, selection and model on the same training data."""

    def __init__(self, config, model):
        self.config = config
        self.model = model

    def _numeric(self, x):
        values = x[self.numeric].fillna(self.num_fill).copy()
        if self.config.derived:
            values["family_size"] = values["sibsp"] + values["parch"] + 1
            values["fare_per_person"] = values["fare"] / values["family_size"]
        return values

    def _transform(self, x):
        numeric = (self._numeric(x).to_numpy(dtype=float) - self.offset) / self.scale
        blocks = [numeric]
        for col, levels in self.levels.items():
            values = x[col].fillna(self.cat_fill[col])
            if self.config.encoding == "ordinal":
                codes = {name: i for i, name in enumerate(levels)}
                codes = values.map(codes).fillna(-1).to_numpy(dtype=float)
                blocks.append(codes[:, None])
            else:
                blocks.append(values.to_numpy()[:, None] == np.array(levels))
        return np.column_stack(blocks)

    def fit(self, x, y):
        cfg = self.config
        self.numeric = BASE_COLUMNS if cfg.imputation == "none" else NUMERIC
        num = x[self.numeric]
        self.num_fill = {
            "mean": lambda: num.mean(),
            "median": lambda: num.median(),
            "mode": lambda: num.mode().iloc[0],
            "none": lambda: {},
        }[cfg.imputation]()
        num = self._numeric(x)
        self.names = num.columns.tolist()
        if cfg.scaling == "standard":
            self.offset, spread = num.mean(), num.std(ddof=0)
        elif cfg.scaling == "minmax":
            self.offset, spread = num.min(), num.max() - num.min()
        elif cfg.scaling == "robust":
            self.offset, spread = num.median(), num.quantile(.75) - num.quantile(.25)
        else:
            self.offset, spread = 0, pd.Series(1.0, index=num.columns)
        self.scale = spread.replace(0, 1).to_numpy()
        self.offset = np.asarray(self.offset)
        self.levels, self.cat_fill = {}, {}
        if cfg.encoding != "none":
            for col in CATEGORICAL:
                self.cat_fill[col] = x[col].mode().iloc[0]
                levels = sorted(x[col].dropna().unique())
                self.levels[col] = levels
                if cfg.encoding == "ordinal":
                    self.names.append(col)
                else:
                    self.names.extend(f"{col}={level}" for level in levels)
        matrix = self._transform(x)
        self.scores = anova_scores(matrix, y)
        ranked = np.argsort(-self.scores, kind="stable")
        self.selected = np.sort(ranked[:6]) if cfg.selection else np.arange(len(self.names))
        self.model.fit(matrix[:, self.selected], y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(self._transform(x)[:, self.selected])


def metrics(y, probability):
    predictions = probability >= 0.5
    tp = np.sum((y == 1) & predictions)
    fp = np.sum((y == 0) & predictions)
    fn = np.sum((y == 1) & ~predictions)
    ranks = pd.Series(probability).rank(method="average").to_numpy()
    positive = int(y.sum())
    negative = len(y) - positive
    auc = (ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)
    return dict(zip(METRIC_NAMES, map(float, [
        (predictions == y).mean(), tp / max(1, tp + fp), tp / max(1, tp + fn),
        2 * tp / max(1, 2 * tp + fp + fn), auc,
    ])))


def validate_cv(config, constructor, params, x, y, folds):
    scores = []
    for train, valid in folds:
        pipe = Pipeline(config, constructor(**params)).fit(x.iloc[train], y[train])
        scores.append(metrics(y[valid], pipe.predict_proba(x.iloc[valid]))["auc"])
    return np.array(scores)


def read_final(config, constructor, params, xt, yt, xv, yv):
    pipe = Pipeline(config, constructor(**params)).fit(xt, yt)
    return {
        **metrics(yv, pipe.predict_proba(xv)),
        "train_auc": metrics(yt, pipe.predict_proba(xt))["auc"],
        "features": len(pipe.selected),
        "selected": [pipe.names[i] for i in pipe.selected],
    }, pipe


def eda(data, full, output):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "savefig.dpi": 180, "font.family": "DejaVu Sans",
    })
    navy, teal, gold = "#233a58", "#007c79", "#a94923"
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained")
    panels = axes.ravel()
    panels[0].hist(data["age"].dropna(), bins=16, color=teal, edgecolor="white")
    panels[0].set(title="Age distribution", xlabel="Age (years)", ylabel="Passengers")
    panels[1].boxplot([data["fare"].dropna()], tick_labels=["Fare"], vert=False,
                      patch_artist=True, boxprops={"facecolor": "#9ddbd4"},
                      flierprops={"markersize": 2, "markeredgecolor": gold})
    panels[1].set(title="Fare outliers (1.5 × IQR)", xlabel="Fare")
    target = data["survived"].value_counts().sort_index()
    bars = panels[2].bar(["Did not survive", "Survived"], target, color=[navy, teal])
    panels[2].bar_label(bars, padding=3)
    panels[2].set(title="Training target distribution", ylabel="Passengers", ylim=(0, 510))
    corr = data[["survived", *NUMERIC]].corr()
    im = panels[3].imshow(corr, vmin=-1, vmax=1, cmap="RdBu")
    panels[3].set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
    panels[3].set_yticks(range(len(corr)), corr.columns)
    panels[3].set_title("Pearson correlation")
    for i, row in enumerate(corr.to_numpy()):
        for j, value in enumerate(row):
            panels[3].text(j, i, f"{value:.2f}", ha="center", va="center",
                           color="white" if abs(value) > .55 else navy, fontsize=8)
    fig.colorbar(im, ax=panels[3], shrink=.86, pad=.03)
    fig.savefig(output / "eda.png")
    plt.close(fig)

    bounds = {}
    for col in ["age", "fare"]:
        q1, q3 = data[col].quantile([.25, .75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds[col] = {
            "lower": float(lower), "upper": float(upper),
            "count": int(((data[col] < lower) | (data[col] > upper)).sum()),
            "median": float(data[col].median()), "max": float(data[col].max()),
        }
    return {
        "shape": list(full.shape),
        "missing": (full.isna().sum()[lambda values: values > 0]).to_dict(),
        "distribution": [int((full["survived"] == label).sum()) for label in [0, 1]],
        "training_distribution": [int(target[label]) for label in [0, 1]],
        "bounds": bounds,
        "target_correlations": corr["survived"].drop("survived").to_dict(),
        "by_sex": data.groupby("sex")["survived"].mean().to_dict(),
        "by_class": data.groupby("pclass")["survived"].mean().to_dict(),
    }


def plot_selection(pipe, output):
    order = np.argsort(pipe.scores, kind="stable")
    plot_names = [pipe.names[i] for i in order]
    colors = ["#007c79" if i in pipe.selected else "#9aaabc" for i in order]
    fig, ax = plt.subplots(figsize=(8.7, 3.05), layout="constrained")
    bars = ax.barh(plot_names, pipe.scores[order], color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8)
    ax.set_xlim(0, max(pipe.scores) * 1.16)
    ax.set_xlabel("ANOVA F-score on training data")
    fig.savefig(output / "selection.png")
    plt.close(fig)


def run(path, output):
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(path)
    y = data["survived"].to_numpy()
    train, test = split_rows(y)
    xt, xv = data.iloc[train], data.iloc[test]
    yt, yv = y[train], y[test]
    assert not np.intersect1d(train, test).size and len(train) + len(test) == len(data)
    print(f"Raw shape = {data.shape}. Training = {len(xt)}, test = {len(xv)}.", flush=True)
    summary = eda(xt, data, output)
    folds = list(cross_validation_rows(yt))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(yt)))
    records = []
    for name, config in CONFIGS.items():
        for model, constructor in MODELS.items():
            cv = validate_cv(config, constructor, {}, xt, yt, folds)
            record, fitted = read_final(config, constructor, {}, xt, yt, xv, yv)
            records.append({
                "experiment": name, "model": model, "cv_auc": float(cv.mean()),
                "cv_sd": float(cv.std()), "cv_folds": cv.tolist(), **record,
            })
            if name == "Exp-3" and model == "LR":
                plot_selection(fitted, output)
        print(f"Finished {name}", flush=True)
    grids = {
        "LR": [{"penalty": value} for value in [0.1, 1.0, 10.0]],
        "RF": [{"depth": depth, "min_leaf": leaf} for depth in [4, 6, 8] for leaf in [2, 4]],
    }
    searches = []
    for model, candidates in grids.items():
        best_base = max(
            (row for row in records if row["model"] == model and row["experiment"] in MAIN),
            key=lambda row: row["cv_auc"],
        )
        name = best_base["experiment"]
        results = []
        for params in candidates:
            cv = validate_cv(CONFIGS[name], MODELS[model], params, xt, yt, folds)
            results.append({"params": params, "cv_auc": float(cv.mean())})
        best = max(results, key=lambda row: row["cv_auc"])
        record, _ = read_final(CONFIGS[name], MODELS[model], best["params"], xt, yt, xv, yv)
        searches.append({"experiment": name, "model": model, **best, **record, "grid": results})
        print(f"Finished {model} parameter search", flush=True)
    pd.DataFrame(records).drop(columns=["cv_folds", "selected"]).to_csv(
        output / "metrics.csv", index=False, float_format="%.6f"
    )
    (output / "results.json").write_text(
        json.dumps({"eda": summary, "records": records, "searches": searches,
                    "train_count": len(train), "test_count": len(test),
                    "test_distribution": [int((yv == label).sum()) for label in [0, 1]]},
                   indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/titanic.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)
