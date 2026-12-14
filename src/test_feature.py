import argparse
import csv
import os

import numpy as np
import torch
import MinkowskiEngine as ME

import pc2vox
import sampling
import sparse_utils
import dl_coding_model
import loss_functions
import topk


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
    return features


def compute_latent_features(y_hat):
    y = y_hat.F.detach().cpu().numpy()

    if y.size == 0:
        return {
            "latent_mean_abs": 0.0,
            "latent_var": 0.0,
            "latent_sparsity": 1.0,
            "latent_energy_entropy": 0.0,
            "latent_energy_top25_ratio": 0.0,
        }

    channel_energy = np.mean(np.square(y), axis=0)
    total_energy = float(np.sum(channel_energy))
    eps = 1e-12

    probs = channel_energy / (total_energy + eps)
    energy_entropy = -float(np.sum(probs * np.log2(probs + eps)))

    sorted_energy = np.sort(channel_energy)[::-1]
    top_k = max(1, int(np.ceil(0.25 * len(sorted_energy))))
    top25_ratio = float(np.sum(sorted_energy[:top_k]) / (total_energy + eps))

    return {
        "latent_mean_abs": float(np.mean(np.abs(y))),
        "latent_var": float(np.var(y)),
        "latent_sparsity": float(np.mean(np.abs(y) < 1e-6)),
        "latent_energy_entropy": energy_entropy,
        "latent_energy_top25_ratio": top25_ratio,
    }


def bit_count(strings):
    main_bits = len(strings[0][0]) * 8
    side_bits = len(strings[1][0]) * 8
    return main_bits, side_bits, main_bits + side_bits


def load_model(model_dir, num_filters, rate_idx, device):
    model = dl_coding_model.CodingModel(num_filters=num_filters, inout_channels=1)
    ckpt_path = os.path.join(model_dir, LMBDA_FILES[rate_idx] + ".pth.tar")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.update()
    model.to(device)
    model.eval()
    return model


def evaluate_block(block_lr, model, q_step, blk_size, topk_metric, max_topk, device):
    x = sparse_utils.point2sparse(block_lr, device)

    with torch.no_grad():
        tensors = model.compress(x, torch.tensor(q_step).to(device))
        out = model.decompress(
            tensors["strings"],
            torch.tensor(q_step).to(device),
            tensors["coordinates"],
        )

    x_hat = out["x_hat"]
    y_hat = out["y_hat"]

    _, sorted_idx = torch.sort(x_hat.F[:, 0], descending=True)
    sorted_x_hat_geo = x_hat.C[sorted_idx][:, 1:].cpu().numpy()

    rho = topk.fast_topk_optimization(
        block_lr,
        None,
        sorted_x_hat_geo,
        block_lr.shape[0],
        topk_metric,
        blk_size,
    )

    decoded = sorted_x_hat_geo[:round(block_lr.shape[0] * rho)]

    d1_mse = loss_functions.point2point(block_lr, decoded)[0]
    d1_psnr = loss_functions.psnr(d1_mse, blk_size - 1)

    main_bits, side_bits, total_bits = bit_count(tensors["strings"])

    return {
        "bits_y": main_bits,
        "bits_z": side_bits,
        "total_bits": total_bits,
        "bpp": total_bits / max(1, block_lr.shape[0]),
        "rho": float(rho),
        "d1_mse": float(d1_mse),
        "d1_psnr": float(d1_psnr),
        **compute_latent_features(y_hat),
    }


def parse_width_models(items):
    width_models = {}

    for item in items:
        width, num_filters, model_dir = item.split(":", 2)
        width_models[int(width)] = {
            "num_filters": int(num_filters),
            "model_dir": model_dir,
        }

    return width_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_ply", required=True)
    parser.add_argument("-o", "--output_csv", required=True)
    parser.add_argument("--width_model", action="append", required=True)
    parser.add_argument("--rate_idx", type=int, default=4)
    parser.add_argument("--blk_size", type=int, default=128)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--q_step", type=float, default=1.0)
    parser.add_argument("--topk_metric", choices=["d1", "d2"], default="d1")
    parser.add_argument("--max_blocks", type=int, default=None)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda") if args.cuda and torch.cuda.is_available() else torch.device("cpu")
    width_models = parse_width_models(args.width_model)

    models = {
        width: load_model(cfg["model_dir"], cfg["num_filters"], args.rate_idx, device)
        for width, cfg in width_models.items()
    }

    pc_name = os.path.splitext(os.path.basename(args.input_ply))[0]
    points, _, _ = pc2vox.load_pc(args.input_ply)
    blocks, blk_map, _ = pc2vox.pc2blocks(points, args.blk_size * args.scale)

    if args.max_blocks is not None:
        blocks = blocks[:args.max_blocks]

    fieldnames = [
        "pc_name", "block_id", "width",
        "num_points", "density", "occupancy_entropy", "local_density_variance",
        "linearity", "planarity", "scattering", "surface_variation", "anisotropy",
        "bits_y", "bits_z", "total_bits", "bpp", "rho", "d1_mse", "d1_psnr",
        "latent_mean_abs", "latent_var", "latent_sparsity",
        "latent_energy_entropy", "latent_energy_top25_ratio",
    ]

    with open(args.output_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for block_id, block_hr in enumerate(blocks):
            block_lr, _ = sampling.pc_downsampling(block_hr, args.scale)
            features = compute_block_features(block_lr, args.blk_size)

            for width, model in models.items():
                metrics = evaluate_block(
                    block_lr,
                    model,
                    args.q_step,
                    args.blk_size,
                    args.topk_metric,
                    args.max_blocks,
                    device,
                )

                row = {
                    "pc_name": pc_name,
                    "block_id": block_id,
                    "width": width,
                    **features,
                    **metrics,
                }
                writer.writerow(row)


if __name__ == "__main__":
    main()