#!/usr/bin/env python3
"""Collect block-level samples for learning a Top-K rho predictor.

Each output row is one block at one rate. The label is an oracle rho obtained
from an offline Top-K search. This script is intentionally offline-only and does
not change the codec path.
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import dl_coding_model  # noqa: E402
import loss_functions  # noqa: E402
import pc2vox  # noqa: E402
import sampling  # noqa: E402
import sparse_utils  # noqa: E402
import topk  # noqa: E402


LMBDA_FILES = ["0.05", "0.025", "0.01", "0.005", "0.0025"]


def compute_local_density_variance(block, blk_size, grid_size=4):
    if block.shape[0] == 0:
        return 0.0

    cell_size = int(np.ceil(float(blk_size) / grid_size))
    cell_idx = np.minimum(block // cell_size, grid_size - 1).astype(np.int32)
    flat_idx = (
        cell_idx[:, 0] * grid_size * grid_size
        + cell_idx[:, 1] * grid_size
        + cell_idx[:, 2]
    )
    counts = np.bincount(flat_idx, minlength=grid_size ** 3)
    local_density = counts / float(cell_size ** 3)
    return float(np.var(local_density))


def compute_pca_features(block):
    if block.shape[0] < 3:
        return {
            "linearity": 0.0,
            "planarity": 0.0,
            "scattering": 0.0,
            "surface_variation": 0.0,
            "anisotropy": 0.0,
        }

    pts = block.astype(np.float64)
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    l1, l2, l3 = eigvals
    eps = 1e-12
    return {
        "linearity": float((l1 - l2) / (l1 + eps)),
        "planarity": float((l2 - l3) / (l1 + eps)),
        "scattering": float(l3 / (l1 + eps)),
        "surface_variation": float(l3 / (l1 + l2 + l3 + eps)),
        "anisotropy": float((l1 - l3) / (l1 + eps)),
    }


def compute_local_geometry_features(block, k=16, max_samples=512):
    names = [
        "nn_distance_mean", "nn_distance_std",
        "curvature_mean", "curvature_std",
        "roughness_mean", "roughness_std",
        "local_linearity_mean", "local_linearity_std",
        "local_planarity_mean", "local_planarity_std",
    ]
    if block.shape[0] < 4:
        return {name: 0.0 for name in names}

    try:
        from scipy.spatial import cKDTree
    except ModuleNotFoundError:
        return {name: 0.0 for name in names}

    pts = block.astype(np.float64)
    n_points = pts.shape[0]
    k_query = min(k + 1, n_points)
    if n_points > max_samples:
        sample_idx = np.linspace(0, n_points - 1, max_samples, dtype=np.int64)
    else:
        sample_idx = np.arange(n_points, dtype=np.int64)

    tree = cKDTree(pts)
    distances, indices = tree.query(pts[sample_idx], k=k_query)
    if k_query == 1:
        return {name: 0.0 for name in names}

    nn_distances = distances[:, 1]
    curvatures = []
    roughness = []
    local_linearity = []
    local_planarity = []
    eps = 1e-12

    for neigh_idx in indices:
        neigh = pts[neigh_idx]
        center = neigh.mean(axis=0, keepdims=True)
        centered = neigh - center
        cov = centered.T @ centered / max(1, neigh.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(np.maximum(eigvals, 0.0))[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        l1, l2, l3 = eigvals
        normal = eigvecs[:, -1]
        plane_dist = np.abs(centered @ normal)

        curvatures.append(float(l3 / (l1 + l2 + l3 + eps)))
        roughness.append(float(np.mean(plane_dist)))
        local_linearity.append(float((l1 - l2) / (l1 + eps)))
        local_planarity.append(float((l2 - l3) / (l1 + eps)))

    return {
        "nn_distance_mean": float(np.mean(nn_distances)),
        "nn_distance_std": float(np.std(nn_distances)),
        "curvature_mean": float(np.mean(curvatures)),
        "curvature_std": float(np.std(curvatures)),
        "roughness_mean": float(np.mean(roughness)),
        "roughness_std": float(np.std(roughness)),
        "local_linearity_mean": float(np.mean(local_linearity)),
        "local_linearity_std": float(np.std(local_linearity)),
        "local_planarity_mean": float(np.mean(local_planarity)),
        "local_planarity_std": float(np.std(local_planarity)),
    }


def compute_block_features(block, blk_size):
    num_points = int(block.shape[0])
    density = num_points / float(blk_size ** 3)
    if density <= 0.0 or density >= 1.0:
        occupancy_entropy = 0.0
    else:
        occupancy_entropy = float(
            -density * np.log2(density)
            - (1.0 - density) * np.log2(1.0 - density)
        )

    features = {
        "num_points": num_points,
        "density": density,
        "occupancy_entropy": occupancy_entropy,
        "local_density_variance": compute_local_density_variance(block, blk_size),
    }
    features.update(compute_pca_features(block))
    features.update(compute_local_geometry_features(block))
    return features


def compute_score_features(scores, num_points):
    scores = np.asarray(scores, dtype=np.float64)
    eps = 1e-12
    if scores.size == 0:
        return {
            "num_candidates": 0,
            "candidate_ratio": 0.0,
            "score_mean": 0.0,
            "score_std": 0.0,
            "score_min": 0.0,
            "score_max": 0.0,
            "score_q25": 0.0,
            "score_q50": 0.0,
            "score_q75": 0.0,
            "score_q90": 0.0,
            "score_q99": 0.0,
            "score_entropy": 0.0,
            "score_top10_mean": 0.0,
            "score_top10_gap": 0.0,
        }

    sorted_scores = np.sort(scores)[::-1]
    top_n = max(1, int(np.ceil(0.1 * len(sorted_scores))))
    score_entropy = -np.mean(
        scores * np.log2(scores + eps)
        + (1.0 - scores) * np.log2(1.0 - scores + eps)
    )
    q25, q50, q75, q90, q99 = np.quantile(scores, [0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        "num_candidates": int(scores.size),
        "candidate_ratio": float(scores.size / max(1, num_points)),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_q25": float(q25),
        "score_q50": float(q50),
        "score_q75": float(q75),
        "score_q90": float(q90),
        "score_q99": float(q99),
        "score_entropy": float(score_entropy),
        "score_top10_mean": float(np.mean(sorted_scores[:top_n])),
        "score_top10_gap": float(sorted_scores[0] - sorted_scores[min(top_n - 1, len(sorted_scores) - 1)]),
    }


def infer_model_shape(state_dict):
    if "analysis_transform.conv0.kernel" not in state_dict:
        return None, None
    if "analysis_transform.conv3.kernel" not in state_dict:
        return None, None

    conv0 = state_dict["analysis_transform.conv0.kernel"]
    conv3 = state_dict["analysis_transform.conv3.kernel"]
    num_filters = int(conv0.shape[-1])
    latent_channels = int(conv3.shape[-1])
    return num_filters, latent_channels


def load_model(model_dir, num_filters, latent_channels, rate_idx, with_pruning, device):
    ckpt_path = os.path.join(model_dir, LMBDA_FILES[rate_idx] + ".pth.tar")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["state_dict"]
    inferred_filters, inferred_latents = infer_model_shape(state_dict)
    if num_filters is None:
        num_filters = inferred_filters
    if latent_channels is None:
        latent_channels = inferred_latents
    if num_filters is None or latent_channels is None:
        raise RuntimeError(f"Could not infer model shape from {ckpt_path}")

    model = dl_coding_model.CodingModel(
        num_filters,
        1,
        latent_channels=latent_channels,
        with_pruning=with_pruning,
    )
    model.load_state_dict(state_dict)
    model.update()
    model.to(device)
    model.eval()
    return model, num_filters, latent_channels


def oracle_grid_search(ori_geo, ori_norm, rec_geo, num_points, metric_name, blk_size, max_rho, step):
    metric = loss_functions.get_metrics(metric_name)
    tested = []
    for rho in np.arange(step, max_rho + step / 2.0, step):
        k = round(num_points * rho)
        if k < 1:
            k = 1
        if k > len(rec_geo):
            k = len(rec_geo)
        if k < 1:
            continue
        candidate = rec_geo[:k]
        mse_sym, mse_ab, mse_ba = metric(ori_geo, candidate, ori_norm)
        psnr_ab = loss_functions.psnr(mse_ab, blk_size - 1)
        psnr_ba = loss_functions.psnr(mse_ba, blk_size - 1)
        psnr_sym = min(psnr_ab, psnr_ba)
        tested.append((k, k / float(num_points), psnr_sym, psnr_ab, psnr_ba))

    if not tested:
        return {
            "rho_label": 1.0,
            "k_label": max(1, num_points),
            "label_psnr_sym": 0.0,
            "label_psnr_ab": 0.0,
            "label_psnr_ba": 0.0,
            "label_psnr_gap": 0.0,
            "label_evals": 0,
        }

    best = max(tested, key=lambda item: item[2])
    return {
        "rho_label": float(best[1]),
        "k_label": int(best[0]),
        "label_psnr_sym": float(best[2]),
        "label_psnr_ab": float(best[3]),
        "label_psnr_ba": float(best[4]),
        "label_psnr_gap": float(abs(best[3] - best[4])),
        "label_evals": len(tested),
    }


def fast_topk_search_with_stats(
    ori_geo,
    ori_norm,
    rec_geo,
    num_points,
    metric_name,
    blk_size,
    psnr_thresh=0.025,
    multiplying_factor=2.0,
    initial_rho=1.0,
    max_rho=10.0,
):
    metric = loss_functions.get_metrics(metric_name)
    rho = initial_rho
    upper_limit_rho = None
    lower_limit_rho = None

    tested_k = []
    tested_rows = []

    while True:
        k = round(num_points * rho)
        k = max(1, min(len(rec_geo), k))
        if k in tested_k:
            break

        candidate = rec_geo[:k]
        mse_sym, mse_ab, mse_ba = metric(ori_geo, candidate, ori_norm)
        psnr_ab = loss_functions.psnr(mse_ab, blk_size - 1)
        psnr_ba = loss_functions.psnr(mse_ba, blk_size - 1)
        psnr_sym = min(psnr_ab, psnr_ba)
        psnr_diff = psnr_ab - psnr_ba

        tested_k.append(k)
        tested_rows.append((k, k / float(num_points), psnr_sym, psnr_ab, psnr_ba, abs(psnr_diff)))

        if abs(psnr_diff) <= psnr_thresh:
            break

        if psnr_diff < 0:
            lower_limit_rho = rho
            if upper_limit_rho is None:
                if rho >= max_rho:
                    break
                rho = min(rho * multiplying_factor, max_rho)
            else:
                rho = (lower_limit_rho + upper_limit_rho) / 2.0
        else:
            upper_limit_rho = rho
            if lower_limit_rho is None:
                rho = max(1.0 / num_points, rho / multiplying_factor)
            else:
                rho = (lower_limit_rho + upper_limit_rho) / 2.0

    best = max(tested_rows, key=lambda item: item[2])
    return {
        "rho": float(best[1]),
        "k": int(best[0]),
        "psnr_sym": float(best[2]),
        "psnr_ab": float(best[3]),
        "psnr_ba": float(best[4]),
        "psnr_gap": float(abs(best[3] - best[4])),
        "evals": len(tested_rows),
    }


def parse_policy_specs(policy_items):
    if not policy_items:
        policy_items = [
            "default:0.025:2.0",
            "balanced:0.05:2.5",
            "fast:0.10:3.0",
            "very_fast:0.10:4.0",
        ]

    policies = []
    for item in policy_items:
        name, psnr_thresh, factor = item.split(":", 2)
        policies.append({
            "name": name,
            "psnr_thresh": float(psnr_thresh),
            "factor": float(factor),
        })
    return policies


def choose_policy_label(policy_rows, oracle_psnr, psnr_tolerance, eval_weight):
    acceptable = [
        row for row in policy_rows
        if oracle_psnr - row["psnr_sym"] <= psnr_tolerance
    ]
    candidates = acceptable if acceptable else policy_rows
    best = min(
        candidates,
        key=lambda row: (
            row["evals"] * eval_weight
            + max(0.0, oracle_psnr - row["psnr_sym"]),
            row["evals"],
            -row["psnr_sym"],
        ),
    )
    return best, len(acceptable)


def evaluate_block(block_lr, normals_lr, model, args, rate_idx, device):
    x = sparse_utils.point2sparse(block_lr, device)
    q_step = torch.tensor(args.q_step).to(device)

    with torch.no_grad():
        tensors = model.compress(x, q_step, is_integer_pipeline=(not args.non_quantized))
        if args.with_pruning:
            out = model.decompress(
                tensors["strings"],
                q_step,
                tensors["coordinates"],
                tensors["num_points_list"],
                is_integer_pipeline=(not args.non_quantized),
            )
        else:
            out = model.decompress(
                tensors["strings"],
                q_step,
                tensors["coordinates"],
                is_integer_pipeline=(not args.non_quantized),
            )

    x_hat = out["x_hat"]
    scores = x_hat.F[:, 0].detach().cpu().numpy()
    _, sorted_idx = torch.sort(x_hat.F[:, 0], descending=True)
    sorted_geo = x_hat.C[sorted_idx][:, 1:].cpu().numpy()

    if args.label_search == "fast":
        rho = topk.fast_topk_optimization(
            block_lr,
            normals_lr,
            sorted_geo,
            block_lr.shape[0],
            args.topk_metric,
            args.blk_size,
            psnr_thresh=args.fast_psnr_thresh,
            multiplying_factor=args.fast_factor,
            initial_rho=args.fast_initial_rho,
            max_rho=args.max_topk,
        )
        k = max(1, min(len(sorted_geo), round(block_lr.shape[0] * rho)))
        metric = loss_functions.get_metrics(args.topk_metric)
        mse_sym, mse_ab, mse_ba = metric(block_lr, sorted_geo[:k], normals_lr)
        label = {
            "rho_label": float(k / float(block_lr.shape[0])),
            "k_label": int(k),
            "label_psnr_sym": float(loss_functions.psnr(mse_sym, args.blk_size - 1)),
            "label_psnr_ab": float(loss_functions.psnr(mse_ab, args.blk_size - 1)),
            "label_psnr_ba": float(loss_functions.psnr(mse_ba, args.blk_size - 1)),
            "label_psnr_gap": float(abs(loss_functions.psnr(mse_ab, args.blk_size - 1) - loss_functions.psnr(mse_ba, args.blk_size - 1))),
            "label_evals": "",
        }
    else:
        label = oracle_grid_search(
            block_lr,
            normals_lr,
            sorted_geo,
            block_lr.shape[0],
            args.topk_metric,
            args.blk_size,
            args.max_topk,
            args.grid_step,
        )

    policy_output = {}
    if args.collect_policy_labels:
        policy_rows = []
        for policy in parse_policy_specs(args.policy):
            stats = fast_topk_search_with_stats(
                block_lr,
                normals_lr,
                sorted_geo,
                block_lr.shape[0],
                args.topk_metric,
                args.blk_size,
                psnr_thresh=policy["psnr_thresh"],
                multiplying_factor=policy["factor"],
                initial_rho=args.fast_initial_rho,
                max_rho=args.max_topk,
            )
            policy_rows.append({
                "name": policy["name"],
                "psnr_thresh": policy["psnr_thresh"],
                "factor": policy["factor"],
                **stats,
            })
        selected, acceptable_count = choose_policy_label(
            policy_rows,
            label["label_psnr_sym"],
            args.policy_psnr_tolerance,
            args.policy_eval_weight,
        )
        policy_output = {
            "policy_label": selected["name"],
            "policy_psnr_thresh": selected["psnr_thresh"],
            "policy_factor": selected["factor"],
            "policy_rho": selected["rho"],
            "policy_k": selected["k"],
            "policy_psnr_sym": selected["psnr_sym"],
            "policy_psnr_loss": max(0.0, label["label_psnr_sym"] - selected["psnr_sym"]),
            "policy_psnr_gap": selected["psnr_gap"],
            "policy_evals": selected["evals"],
            "policy_acceptable_count": acceptable_count,
        }

    main_bits = len(tensors["strings"][0][0]) * 8
    side_bits = len(tensors["strings"][1][0]) * 8
    return {
        "rate_idx": rate_idx,
        "lambda": LMBDA_FILES[rate_idx],
        "bits_y": main_bits,
        "bits_z": side_bits,
        "total_bits": main_bits + side_bits,
        "bpp_block": (main_bits + side_bits) / max(1, block_lr.shape[0]),
        **compute_score_features(scores, block_lr.shape[0]),
        **label,
        **policy_output,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_ply", required=True)
    parser.add_argument("-o", "--output_csv", required=True)
    parser.add_argument("--model_dir", default="models/Codec_quantized")
    parser.add_argument("--num_filters", type=int, default=None)
    parser.add_argument("--latent_channels", type=int, default=None)
    parser.add_argument("--rate_idx", type=int, action="append", default=None)
    parser.add_argument("--blk_size", type=int, default=128)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--q_step", type=float, default=1.0)
    parser.add_argument("--with_pruning", action="store_true")
    parser.add_argument("--non_quantized", action="store_true")
    parser.add_argument("--topk_metric", choices=["d1", "d2"], default="d1")
    parser.add_argument("--label_search", choices=["grid", "fast"], default="grid")
    parser.add_argument("--grid_step", type=float, default=0.1)
    parser.add_argument("--max_topk", type=float, default=10.0)
    parser.add_argument("--fast_psnr_thresh", type=float, default=0.025)
    parser.add_argument("--fast_factor", type=float, default=2.0)
    parser.add_argument("--fast_initial_rho", type=float, default=1.0)
    parser.add_argument("--collect_policy_labels", action="store_true")
    parser.add_argument("--policy", action="append", default=None, help="Policy as name:psnr_thresh:factor. Can be repeated.")
    parser.add_argument("--policy_psnr_tolerance", type=float, default=0.02)
    parser.add_argument("--policy_eval_weight", type=float, default=0.002)
    parser.add_argument("--max_blocks", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Append to an existing CSV and skip completed pc/rate/block rows.")
    parser.add_argument("--cuda", action="store_true")
    return parser.parse_args()


def read_completed_keys(path):
    if not os.path.exists(path):
        return set()

    keys = set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                keys.add((row["pc_name"], int(row["rate_idx"]), int(row["block_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    return keys


def main():
    args = parse_args()
    rate_indices = args.rate_idx if args.rate_idx is not None else [0, 1, 2, 3, 4]
    device = torch.device("cuda") if args.cuda and torch.cuda.is_available() else torch.device("cpu")

    with_normals = args.topk_metric == "d2"
    points, _, normals = pc2vox.load_pc(args.input_ply, with_normals=with_normals)
    blocks, blk_map, block_normals = pc2vox.pc2blocks(points, args.blk_size * args.scale, normals=normals)
    if args.max_blocks is not None:
        blocks = blocks[:args.max_blocks]
        blk_map = blk_map[:args.max_blocks]
        if block_normals is not None:
            block_normals = block_normals[:args.max_blocks]

    pc_name = os.path.splitext(os.path.basename(args.input_ply))[0]
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    fieldnames = [
        "pc_name", "block_id", "block_x", "block_y", "block_z",
        "rate_idx", "lambda", "latent_channels",
        "num_points", "density", "occupancy_entropy", "local_density_variance",
        "linearity", "planarity", "scattering", "surface_variation", "anisotropy",
        "nn_distance_mean", "nn_distance_std",
        "curvature_mean", "curvature_std",
        "roughness_mean", "roughness_std",
        "local_linearity_mean", "local_linearity_std",
        "local_planarity_mean", "local_planarity_std",
        "bits_y", "bits_z", "total_bits", "bpp_block",
        "num_candidates", "candidate_ratio",
        "score_mean", "score_std", "score_min", "score_max",
        "score_q25", "score_q50", "score_q75", "score_q90", "score_q99",
        "score_entropy", "score_top10_mean", "score_top10_gap",
        "rho_label", "k_label", "label_psnr_sym", "label_psnr_ab", "label_psnr_ba",
        "label_psnr_gap", "label_evals",
        "policy_label", "policy_psnr_thresh", "policy_factor",
        "policy_rho", "policy_k", "policy_psnr_sym", "policy_psnr_loss",
        "policy_psnr_gap", "policy_evals", "policy_acceptable_count",
    ]

    completed = read_completed_keys(args.output_csv) if args.resume else set()
    mode = "a" if args.resume and os.path.exists(args.output_csv) else "w"
    write_header = mode == "w"

    with open(args.output_csv, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for rate_idx in rate_indices:
            model, num_filters, latent_channels = load_model(
                args.model_dir,
                args.num_filters,
                args.latent_channels,
                rate_idx,
                args.with_pruning,
                device,
            )
            for block_id, block_hr in enumerate(blocks):
                key = (pc_name, rate_idx, block_id)
                if key in completed:
                    continue

                normals_hr = block_normals[block_id] if block_normals is not None else None
                block_lr, normals_lr = sampling.pc_downsampling(
                    block_hr,
                    args.scale,
                    in_normal=normals_hr,
                )
                if block_lr.shape[0] == 0:
                    continue

                row = {
                    "pc_name": pc_name,
                    "block_id": block_id,
                    "block_x": int(blk_map[block_id][0]),
                    "block_y": int(blk_map[block_id][1]),
                    "block_z": int(blk_map[block_id][2]),
                    "latent_channels": latent_channels,
                    **compute_block_features(block_lr, args.blk_size),
                    **evaluate_block(block_lr, normals_lr, model, args, rate_idx, device),
                }
                writer.writerow(row)
                f.flush()
                completed.add(key)
                print(f"ok {pc_name} R{rate_idx} block {block_id}: rho={row['rho_label']:.4f}", flush=True)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
