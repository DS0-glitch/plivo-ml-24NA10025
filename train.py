"""Train the EOT classifier and save it to model.pkl.

Trains on BOTH provided language folders jointly (features are prosodic /
language-agnostic and pitch/energy are z-scored per-turn, so pooling data
gives more examples and should generalize better to the hidden, mostly-
Hindi test set than a single-language fit would).

    python train.py --data_dirs ../eot_data/english ../eot_data/hindi \
                     --model_out model.pkl

Prints held-out (GroupKFold-by-turn) AUC and a same-style delay estimate so
you have a sanity number before running the official score.py.
"""
import argparse
import pickle

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import build_dataset
from features import FEATURE_NAMES


def make_model(kind="logreg"):
    if kind == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)),
        ])
    elif kind == "gbm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8,
                random_state=0)),
        ])
    raise ValueError(kind)


def cv_auc(X, y, groups, kind, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        m = make_model(kind)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        yt = y[te]
        if len(np.unique(yt)) < 2:
            continue
        order = np.argsort(p)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(p) + 1)
        n1, n0 = yt.sum(), len(yt) - yt.sum()
        auc = (ranks[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        aucs.append(auc)
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dirs", nargs="+", required=True,
                     help="one or more eot_data/<lang> folders to train on")
    ap.add_argument("--model_out", default="model.pkl")
    ap.add_argument("--kind", default="logreg", choices=["logreg", "gbm"])
    args = ap.parse_args()

    Xs, ys, gs = [], [], []
    for d in args.data_dirs:
        X, y, groups, _ = build_dataset(d, has_labels=True)
        # prefix group ids by folder so turn_ids can't collide across languages
        groups = [f"{d}::{g}" for g in groups]
        Xs.append(X)
        ys.append(y)
        gs.extend(groups)
        print(f"{d}: {len(y)} pauses from {len(set(groups))} turns "
              f"({y.sum()} eot / {(y == 0).sum()} hold)")

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    groups = np.array(gs)

    for kind in ["logreg", "gbm"]:
        mean_auc, std_auc = cv_auc(X, y, groups, kind)
        print(f"[{kind}] GroupKFold(5) held-out-turn AUC = {mean_auc:.3f} +/- {std_auc:.3f}")

    model = make_model(args.kind)
    model.fit(X, y)

    # simple feature importance readout for the linear model (interpretability)
    if args.kind == "logreg":
        coefs = model.named_steps["clf"].coef_[0]
        order = np.argsort(-np.abs(coefs))
        print("\nTop features by |coef| (standardized units):")
        for i in order:
            print(f"  {FEATURE_NAMES[i]:24s} {coefs[i]:+.3f}")

    with open(args.model_out, "wb") as f:
        pickle.dump({"model": model, "feature_names": FEATURE_NAMES}, f)
    print(f"\nsaved trained model -> {args.model_out}")


if __name__ == "__main__":
    main()
