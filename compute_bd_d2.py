#!/usr/bin/env python3
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.interpolate import PchipInterpolator


DEFAULT_ORDER = [
    "soldier_vox10_0690",
    "Thaidancer_viewdep_vox12",
    "boxer_viewdep_vox12",
    "House_without_roof_00057_vox12",
    "CITIUSP_vox13",
    "Facade_00009_vox12",
    "EPFL_vox13",
    "Arco_Valentino_Dense_vox12",
    "Shiva_00035_vox12",
    "ULB_Unicorn_vox13_n",
]

DEFAULT_CATEGORIES = {
    "soldier_vox10_0690": "Solid",
    "Thaidancer_viewdep_vox12": "Solid",
    "boxer_viewdep_vox12": "Dense",
    "House_without_roof_00057_vox12": "Dense",
    "CITIUSP_vox13": "Dense",
    "Facade_00009_vox12": "Dense",
    "EPFL_vox13": "Sparse",
    "Arco_Valentino_Dense_vox12": "Sparse",
    "Shiva_00035_vox12": "Sparse",
    "ULB_Unicorn_vox13_n": "Sparse",
}


def bj_delta(rate_anchor, psnr_anchor, rate_test, psnr_test, mode=0):
    rate_anchor = np.asarray(rate_anchor, dtype=float)
    psnr_anchor = np.asarray(psnr_anchor, dtype=float)
    rate_test = np.asarray(rate_test, dtype=float)
    psnr_test = np.asarray(psnr_test, dtype=float)

    if mode == 0:
        log_rate_anchor = np.log(rate_anchor)
        log_rate_test = np.log(rate_test)
        anchor_order = np.argsort(log_rate_anchor)
        test_order = np.argsort(log_rate_test)
        log_rate_anchor = log_rate_anchor[anchor_order]
        psnr_anchor = psnr_anchor[anchor_order]
        log_rate_test = log_rate_test[test_order]
        psnr_test = psnr_test[test_order]
        lower = max(min(log_rate_anchor), min(log_rate_test))
        upper = min(max(log_rate_anchor), max(log_rate_test))
        return float(
            (
                PchipInterpolator(log_rate_test, psnr_test).integrate(lower, upper)
                - PchipInterpolator(log_rate_anchor, psnr_anchor).integrate(lower, upper)
            )
            / (upper - lower)
        )

    anchor_order = np.argsort(psnr_anchor)
    test_order = np.argsort(psnr_test)
    psnr_anchor = psnr_anchor[anchor_order]
    rate_anchor = rate_anchor[anchor_order]
    psnr_test = psnr_test[test_order]
    rate_test = rate_test[test_order]
    lower = max(min(psnr_anchor), min(psnr_test))
    upper = min(max(psnr_anchor), max(psnr_test))
    avg_exp_diff = (
        PchipInterpolator(psnr_test, np.log(rate_test)).integrate(lower, upper)
        - PchipInterpolator(psnr_anchor, np.log(rate_anchor)).integrate(lower, upper)
    ) / (upper - lower)
    return float((np.exp(avg_exp_diff) - 1) * 100)


def read_metrics(path, experiment):
    data = defaultdict(dict)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("experiment") != experiment or row.get("status") != "ok":
                continue
            if not row.get("d2_psnr_ab"):
                continue
            try:
                rate = int(row["rate"])
                bpp = float(row["bpp"])
                psnr = float(row["d2_psnr_ab"])
            except (KeyError, ValueError):
                continue
            data[row["dataset"]][rate] = (bpp, psnr)
    return data


def decimal_comma(value):
    return value.replace(".", ",") if value else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_csv", required=True)
    parser.add_argument("--baseline_experiment", default="baseline")
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--test_experiment", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--decimal_comma_csv", default=None)
    args = parser.parse_args()

    baseline = read_metrics(args.baseline_csv, args.baseline_experiment)
    test = read_metrics(args.test_csv, args.test_experiment)

    rows = []
    averages = defaultdict(list)
    all_values = []

    for dataset in DEFAULT_ORDER:
        category = DEFAULT_CATEGORIES.get(dataset, "")
        common_rates = sorted(set(baseline.get(dataset, {})) & set(test.get(dataset, {})))
        row = {
            "Category": category,
            "PC Name": dataset,
            "PSNR D2 BD-Rate (%)": "",
            "PSNR D2 BD-PSNR (dB)": "",
            "status": "",
        }

        if len(common_rates) < 4:
            row["status"] = f"skip:not enough common D2 rates ({common_rates})"
            rows.append(row)
            continue

        base_bpp = [baseline[dataset][rate][0] for rate in common_rates]
        base_psnr = [baseline[dataset][rate][1] for rate in common_rates]
        test_bpp = [test[dataset][rate][0] for rate in common_rates]
        test_psnr = [test[dataset][rate][1] for rate in common_rates]

        try:
            bd_rate = bj_delta(base_bpp, base_psnr, test_bpp, test_psnr, mode=1)
            bd_psnr = bj_delta(base_bpp, base_psnr, test_bpp, test_psnr, mode=0)
        except Exception as exc:
            row["status"] = f"error:{type(exc).__name__}:{exc}"
            rows.append(row)
            continue

        row["PSNR D2 BD-Rate (%)"] = f"{bd_rate:.6f}"
        row["PSNR D2 BD-PSNR (dB)"] = f"{bd_psnr:.6f}"
        row["status"] = f"ok; rates={common_rates}"
        rows.append(row)
        averages[category].append((bd_rate, bd_psnr))
        all_values.append((bd_rate, bd_psnr))

    for category in ["Solid", "Dense", "Sparse"]:
        values = averages.get(category, [])
        if not values:
            continue
        rows.append({
            "Category": "",
            "PC Name": f"Average {category}",
            "PSNR D2 BD-Rate (%)": f"{np.mean([v[0] for v in values]):.6f}",
            "PSNR D2 BD-PSNR (dB)": f"{np.mean([v[1] for v in values]):.6f}",
            "status": f"n={len(values)}",
        })

    if all_values:
        rows.append({
            "Category": "",
            "PC Name": "Average All",
            "PSNR D2 BD-Rate (%)": f"{np.mean([v[0] for v in all_values]):.6f}",
            "PSNR D2 BD-PSNR (dB)": f"{np.mean([v[1] for v in all_values]):.6f}",
            "status": f"n={len(all_values)}",
        })

    fieldnames = ["Category", "PC Name", "PSNR D2 BD-Rate (%)", "PSNR D2 BD-PSNR (dB)", "status"]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.decimal_comma_csv:
        with open(args.decimal_comma_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
            writer.writeheader()
            for row in rows:
                row = dict(row)
                row["PSNR D2 BD-Rate (%)"] = decimal_comma(row["PSNR D2 BD-Rate (%)"])
                row["PSNR D2 BD-PSNR (dB)"] = decimal_comma(row["PSNR D2 BD-PSNR (dB)"])
                writer.writerow(row)

    print(args.out_csv)


if __name__ == "__main__":
    main()
