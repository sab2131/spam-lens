"""Reproducible SMS classification experiments; run python experiment.py."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import time
import unicodedata
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix, make_scorer,
                             precision_recall_curve)
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     cross_val_predict)
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline, FeatureUnion
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
import scipy

ROOT = Path(__file__).resolve().parent
SEED = 4511
F1 = make_scorer(f1_score, zero_division=0)
DATA = ROOT / "data" / "SMSSpamCollection"


class ScratchMultinomialNB(ClassifierMixin, BaseEstimator):
    """Fit smoothed class-conditional feature probabilities with sparse matrices."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_log_prior_ = np.log(counts / counts.sum())
        totals = np.vstack([np.asarray(X[y == c].sum(axis=0)).ravel()
                            for c in self.classes_])
        smooth = totals + self.alpha
        self.feature_log_prob_ = np.log(smooth / smooth.sum(axis=1, keepdims=True))
        self.n_features_in_ = X.shape[1]
        return self

    def predict_log_proba(self, X):
        scores = X @ self.feature_log_prob_.T + self.class_log_prior_
        return scores - logsumexp(scores, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]


def canonicalize_text(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def normalize_sms_text(s):
    s = canonicalize_text(s)
    s = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", s)
    s = re.sub(r"\b\d[\d\-+() ]{5,}\d\b", " phonetoken ", s)
    s = re.sub(r"\d+", " numtoken ", s)
    return s


def load_sms_data(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        label, msg = line.split("\t", 1)
        if label not in ("ham", "spam"):
            raise ValueError(f"Unexpected label on line {i}")
        rows.append((i, label, msg, canonicalize_text(msg)))
    df = pd.DataFrame(rows, columns=["id", "label", "text", "key"])
    conflict = df.groupby("key").label.nunique()
    conflicts = set(conflict[conflict > 1].index)
    clean = df[~df.key.isin(conflicts)].drop_duplicates("key").copy()
    clean["y"] = (clean.label == "spam").astype(int)
    return df, clean, len(conflicts)


def create_word_vectorizer(kind="count", prep=None):
    args = dict(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b")
    if prep:
        args.update(preprocessor=prep, lowercase=False)
    if kind == "tfidf":
        return TfidfVectorizer(**args, sublinear_tf=True)
    return CountVectorizer(**args, binary=(kind == "binary"))


def create_char_vectorizer(prep=None):
    args = dict(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    if prep:
        args.update(preprocessor=prep, lowercase=False)
    return TfidfVectorizer(**args)


def create_hybrid_vectorizer():
    return FeatureUnion([("word", create_word_vectorizer("tfidf", normalize_sms_text)),
                         ("char", create_char_vectorizer(normalize_sms_text))])


def create_model_pipeline(vectorizer, clf):
    return Pipeline([("features", vectorizer), ("model", clf)])


def get_model_configs():
    a = {"model__alpha": [0.1, 0.5, 1.0, 2.0]}
    return [
        ("MNB scratch count", create_model_pipeline(create_word_vectorizer(), ScratchMultinomialNB()), a),
        ("MNB sklearn count", create_model_pipeline(create_word_vectorizer(), MultinomialNB()), a),
        ("MNB word TF-IDF", create_model_pipeline(create_word_vectorizer("tfidf"), MultinomialNB()), a),
        ("MNB normalized TF-IDF", create_model_pipeline(create_word_vectorizer("tfidf", normalize_sms_text), MultinomialNB()), a),
        ("Bernoulli binary", create_model_pipeline(create_word_vectorizer("binary"), BernoulliNB()), a),
        ("MNB char TF-IDF", create_model_pipeline(create_char_vectorizer(), MultinomialNB()), a),
        ("MNB hybrid", create_model_pipeline(create_hybrid_vectorizer(), ScratchMultinomialNB()), a),
        ("Logistic word TF-IDF", create_model_pipeline(create_word_vectorizer("tfidf"), LogisticRegression(max_iter=1000, random_state=SEED)), {"model__C": [0.1, 1.0, 10.0]})
    ]


def calculate_classification_metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                ap=average_precision_score(y, prob), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def create_spelling_stress_test(messages):
    # Replace one vowel per randomly selected word (20% chance); apply to both classes.
    rng = np.random.default_rng(SEED + 1)
    replacements = dict(a="4", e="3", i="1", o="0", u="v")
    def change(match):
        token = match.group()
        loc = [i for i, c in enumerate(token) if c.lower() in replacements]
        if loc and rng.random() < 0.2:
            idx = int(rng.choice(loc))
            return token[:idx] + replacements[token[idx].lower()] + token[idx+1:]
        return token
    return np.array([re.sub(r"[A-Za-z]{3,}", change, t) for t in messages])


def bootstrap_spam_f1(y, pred, n=2000):
    rng = np.random.default_rng(SEED + 2)
    y, pred = np.asarray(y), np.asarray(pred)
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    vals = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        vals.append(f1_score(y[ix], pred[ix], zero_division=0))
    return np.quantile(vals, [0.025, 0.975]).tolist()


def run_experiment(path, out):
    out.mkdir(parents=True, exist_ok=True)
    raw, df, conflicts = load_sms_data(path)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.y)
    assert not set(train.key) & set(test.key)
    xtr, xte = train.text.to_numpy(), test.text.to_numpy()
    ytr, yte = train.y.to_numpy(), test.y.to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    xstress = create_spelling_stress_test(xte)
    info = dict(seed=SEED, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                raw_counts=raw.label.value_counts().to_dict(), clean_counts=df.label.value_counts().to_dict(),
                conflict_groups=conflicts, removed=len(raw)-len(df),
                train_counts=train.label.value_counts().to_dict(), test_counts=test.label.value_counts().to_dict(),
                stress_changed=int(np.sum(xstress != xte)), python=__import__("sys").version.split()[0],
                sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                length_median=df.groupby("label").text.apply(lambda s: float(s.str.len().median())).to_dict())
    train[["id", "label"]].to_csv(out / "train_ids.csv", index=False)
    test[["id", "label"]].to_csv(out / "test_ids.csv", index=False)
    models, rows, stress, probs, cv_details = {}, [], [], {}, []
    base = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(ytr), 1)), ytr)
    p = base.predict_proba(np.zeros((len(yte), 1)))[:, 1]
    rows.append(dict(model="Majority ham", cv_f1=0., cv_sd=0., param="-",
                     features=0, **calculate_classification_metrics(yte, p >= .5, p)))
    for name, estimator, grid in get_model_configs():
        t0 = time.perf_counter()
        search = GridSearchCV(estimator, grid, cv=cv, scoring=F1, refit=True, n_jobs=1)
        search.fit(xtr, ytr)
        best = search.best_estimator_
        prob = best.predict_proba(xte)[:, 1]
        pred = best.predict(xte)
        models[name], probs[name] = best, prob
        m = calculate_classification_metrics(yte, pred, prob)
        row = dict(model=name, cv_f1=search.best_score_,
                   cv_sd=search.cv_results_["std_test_score"][search.best_index_],
                   param=list(search.best_params_.values())[0],
                   features=best.named_steps["model"].n_features_in_,
                   elapsed_s=time.perf_counter()-t0, **m)
        rows.append(row)
        cv_details.extend([dict(model=name, parameter=str(pr), mean=float(mu), sd=float(sd))
                           for pr, mu, sd in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"],
                                                 search.cv_results_["std_test_score"])])
        p2 = best.predict_proba(xstress)[:, 1]
        stress.append(dict(model=name, **calculate_classification_metrics(yte, best.predict(xstress), p2)))
        print(name, row["cv_f1"], m, flush=True)

    # Verify the scratch implementation independently on the same fitted counts.
    v = create_word_vectorizer().fit(xtr)
    a, b = v.transform(xtr), v.transform(xte)
    scratch = ScratchMultinomialNB(alpha=1).fit(a, ytr)
    reference = MultinomialNB(alpha=1).fit(a, ytr)
    diff = float(np.max(np.abs(scratch.predict_proba(b)-reference.predict_proba(b))))
    np.testing.assert_allclose(scratch.predict_proba(b), reference.predict_proba(b), atol=1e-10)
    assert np.array_equal(scratch.predict(b), reference.predict(b))
    info["scratch_max_proba_difference"] = diff
    info["scratch_prediction_matches"] = len(yte)

    # Select the best Bayesian representation by CV only, excluding reference duplicate.
    eligible = [r for r in rows if r["model"].startswith(("MNB", "Bernoulli"))
                and r["model"] != "MNB sklearn count"]
    winner = max(eligible, key=lambda r: r["cv_f1"])["model"]
    info["winner"] = winner
    model = models[winner]
    p = probs[winner]
    # Out-of-fold predictions within development data, after hyperparameter selection.
    # Test labels are not involved. Threshold tuning is not an unbiased CV estimate.
    oof = cross_val_predict(clone(model), xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.linspace(0.01, 0.99, 99)
    threshold_rows = []
    for ratio in (1, 5, 10):
        costs = [ratio*np.sum((ytr == 0) & (oof >= t)) + np.sum((ytr == 1) & (oof < t))
                 for t in thresholds]
        t = float(thresholds[max(i for i, c in enumerate(costs) if c == min(costs))])
        m = calculate_classification_metrics(yte, p >= t, p)
        threshold_rows.append(dict(cost_fp=ratio, threshold=t, oof_cost=int(min(costs)),
                                   test_cost=ratio*m["fp"]+m["fn"],
                                   default_test_cost=ratio*next(r for r in rows if r["model"]==winner)["fp"]+
                                   next(r for r in rows if r["model"]==winner)["fn"], **m))
    info["winner_f1_ci"] = bootstrap_spam_f1(yte, model.predict(xte))
    info["winner_oov_empty_test"] = int(np.sum(model.named_steps["features"].transform(xte).getnnz(axis=1) == 0))

    # Learning-curve exploration: stratified subsets of each fold's training data.
    learn = []
    for frac in (.25, .5, .75, 1.):
        scores = []
        for k, (a, b) in enumerate(cv.split(xtr, ytr)):
            if frac < 1:
                a, _ = train_test_split(a, train_size=frac, stratify=ytr[a], random_state=SEED+k)
            est = clone(model).fit(xtr[a], ytr[a])
            scores.append(f1_score(ytr[b], est.predict(xtr[b]), zero_division=0))
        learn.append(dict(fraction=frac, mean=np.mean(scores), sd=np.std(scores), avg_train_n=int(len(ytr)*.8*frac)))

    errors = pd.DataFrame({"id": test.id.to_numpy(), "label": test.label.to_numpy(),
                           "predicted": np.where(model.predict(xte)==1, "spam", "ham"),
                           "p_spam": p, "chars": [len(s) for s in xte]})
    # Avoid reproducing personal data or links in outputs; use only row IDs and summary.
    errors = errors[errors.label != errors.predicted].sort_values(["label", "p_spam"])
    errors.to_csv(out / "winner_errors.csv", index=False)
    info["winner_error_lengths"] = errors.groupby("label").chars.median().to_dict()
    # Inspect short error characteristics without exporting message text.
    error_ix = np.flatnonzero(model.predict(xte) != yte)
    cats = []
    for idx in error_ix:
        s = xte[idx]
        cats.append(dict(label="spam" if yte[idx] else "ham", short=len(s)<=50,
                         digit=bool(re.search(r"\d", s)), url=bool(re.search(r"https?://|www\.", s, re.I)),
                         currency=bool(re.search(r"[£$€]", s))))
    info["error_categories"] = pd.DataFrame(cats).groupby("label").sum().astype(int).to_dict(orient="index") if cats else {}
    pd.DataFrame(rows).to_csv(out / "model_metrics.csv", index=False)
    pd.DataFrame(cv_details).to_csv(out / "cv_grid.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "stress_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out / "threshold_metrics.csv", index=False)
    pd.DataFrame(learn).to_csv(out / "learning_curve.csv", index=False)
    (out / "summary.json").write_text(json.dumps(info, indent=2)+"\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    labels = [r["model"] for r in rows[1:]]
    pos = np.arange(len(labels))
    ax.barh(pos+.17, [r["precision"] for r in rows[1:]], height=.32, label="Precision", color="#346c93")
    ax.barh(pos-.17, [r["recall"] for r in rows[1:]], height=.32, label="Recall", color="#d68a43")
    ax.set(yticks=pos, yticklabels=labels, xlim=(0, 1.05), xlabel="Spam-class metric")
    ax.invert_yaxis(); ax.legend(loc="lower right"); ax.grid(axis="x", alpha=.2); fig.tight_layout()
    fig.savefig(out / "precision_recall.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    for name in [winner, "MNB scratch count", "Bernoulli binary", "Logistic word TF-IDF"]:
        if name not in probs or name in ax.get_legend_handles_labels()[1]: continue
        precision, recall, _ = precision_recall_curve(yte, probs[name])
        ax.plot(recall, precision, label=name)
    ax.axhline(np.mean(yte), ls=":", color="gray", label="Spam prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1.02), ylim=(0,1.02))
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / "pr_curve.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.errorbar([r["avg_train_n"] for r in learn], [r["mean"] for r in learn],
                yerr=[r["sd"] for r in learn], marker="o", capsize=4, color="#346c93")
    ax.set(xlabel="Approximate messages used per fold", ylabel="Validation spam F1")
    ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / "learning_curve.pdf"); plt.close(fig)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run_experiment(args.data, args.out)
