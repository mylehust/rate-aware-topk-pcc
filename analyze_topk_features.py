#!/usr/bin/env python3
"""Rank Top-K features by several lightweight criteria."""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from train_topk_decision_tree import DEFAULT_FEATURES


def cramers_v(x, y):
    x_vals = {v: i for i, v in enumerate(sorted(set(x)))}
    y_vals = {v: i for i, v in enumerate(sorted(set(y)))}
    table = np.zeros((len(x_vals), len(y_vals)), dtype=np.float64)
    for xi, yi in zip(x, y):
        table[x_vals[xi], y_vals[yi]] += 1.0
    n = table.sum()
    if n == 0:
        return 0.0
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((table - expected) ** 2 / np.where(expected == 0, 1, expected))
    r, k = table.shape
    denom = n * max(1, min(r - 1, k - 1))
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def load_rows(paths, feature_names, target):
    x_rows = []
    y = []
    dataset = []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    x = [float(row[name]) for name in feature_names]
                    target_value = row[target]
                except (KeyError, TypeError, ValueError):
                    continue
                if target_value == "":
                    continue
                if not np.all(np.isfinite(x)):
                    continue
                x_rows.append(x)
                try:
                    y.append(float(target_value))
                except ValueError:
                    y.append(target_value)
                dataset.append(row.get("pc_name", os.path.basename(path)))
    if not x_rows:
        raise RuntimeError("No valid rows found.")
    return np.asarray(x_rows, dtype=np.float64), np.asarray(y), np.asarray(dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="append", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--target", default="rho_label")
    parser.add_argument("--feature", action="append", default=None)
    parser.add_argument("--test_dataset", action="append", default=[])
    parser.add_argument("--random_state", type=int, default=0)
    args = parser.parse_args()

    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    except ModuleNotFoundError as exc:
        print("Missing scikit-learn in this Python environment.", file=sys.stderr)
        raise exc

    feature_names = args.feature if args.feature else DEFAULT_FEATURES
    x, y_raw, datasets = load_rows(args.csv, feature_names, args.target)

    is_numeric = np.issubdtype(y_raw.dtype, np.number)
    if is_numeric:
        y = y_raw.astype(np.float64)
        corr_scores = []
        for i in range(x.shape[1]):
            if np.std(x[:, i]) == 0 or np.std(y) == 0:
                corr_scores.append(0.0)
            else:
                corr_scores.append(abs(float(np.corrcoef(x[:, i], y)[0, 1])))
        mi_scores = mutual_info_regression(x, y, random_state=args.random_state)
        tree_model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=args.random_state)
        forest_model = RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=10, random_state=args.random_state)
    else:
        y = y_raw.astype(str)
        corr_scores = [cramers_v(np.digitize(x[:, i], np.quantile(x[:, i], [0.2, 0.4, 0.6, 0.8])), y) for i in range(x.shape[1])]
        mi_scores = mutual_info_classif(x, y, random_state=args.random_state)
        tree_model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=args.random_state)
        forest_model = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10, random_state=args.random_state)

    tree_model.fit(x, y)
    forest_model.fit(x, y)
    tree_scores = tree_model.feature_importances_
    forest_scores = forest_model.feature_importances_

    drift_scores = np.zeros(x.shape[1], dtype=np.float64)
    if args.test_dataset:
        test_mask = np.isin(datasets, args.test_dataset)
        train_mask = ~test_mask
        if np.any(test_mask) and np.any(train_mask):
            train_x = x[train_mask]
            test_x = x[test_mask]
            train_mean = train_x.mean(axis=0)
            test_mean = test_x.mean(axis=0)
            train_std = train_x.std(axis=0) + 1e-12
            drift_scores = np.abs(test_mean - train_mean) / train_std

    rows = []
    for i, name in enumerate(feature_names):
        rows.append({
            "feature": name,
            "corr_or_cramers": float(corr_scores[i]),
            "mutual_info": float(mi_scores[i]),
            "tree_importance": float(tree_scores[i]),
            "forest_importance": float(forest_scores[i]),
            "holdout_drift_z": float(drift_scores[i]),
        })

    def rank(values, reverse=True):
        order = sorted(range(len(values)), key=lambda idx: values[idx], reverse=reverse)
        ranks = [0] * len(values)
        for r, idx in enumerate(order, start=1):
            ranks[idx] = r
        return ranks

    metric_names = ["corr_or_cramers", "mutual_info", "tree_importance", "forest_importance"]
    ranks_by_metric = {metric: rank([row[metric] for row in rows]) for metric in metric_names}
    drift_rank = rank([-row["holdout_drift_z"] for row in rows])
    for i, row in enumerate(rows):
        row["rank_corr_or_cramers"] = ranks_by_metric["corr_or_cramers"][i]
        row["rank_mutual_info"] = ranks_by_metric["mutual_info"][i]
        row["rank_tree"] = ranks_by_metric["tree_importance"][i]
        row["rank_forest"] = ranks_by_metric["forest_importance"][i]
        row["rank_low_drift"] = drift_rank[i]
        row["mean_rank"] = float(np.mean([
            row["rank_corr_or_cramers"],
            row["rank_mutual_info"],
            row["rank_tree"],
            row["rank_forest"],
        ]))

    rows.sort(key=lambda row: row["mean_rank"])
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fieldnames = [
        "feature", "mean_rank",
        "corr_or_cramers", "mutual_info", "tree_importance", "forest_importance", "holdout_drift_z",
        "rank_corr_or_cramers", "rank_mutual_info", "rank_tree", "rank_forest", "rank_low_drift",
    ]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(args.out_csv)
    for row in rows[:10]:
        print(f"{row['feature']}: mean_rank={row['mean_rank']:.2f}, mi={row['mutual_info']:.4f}, forest={row['forest_importance']:.4f}, drift={row['holdout_drift_z']:.4f}")


if __name__ == "__main__":
    main()
