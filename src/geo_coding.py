import numpy as np
import pickle
import gzip
import os
from tqdm import tqdm

import torch
import MinkowskiEngine as ME

import sampling
import pc2vox
import topk
import sparse_utils
import dl_coding_model
import dl_sr_model

import traceback

lmbdas = ["0.05", "0.025", "0.01", "0.005", "0.0025"]


def _score_features(scores, num_points):
    scores = np.asarray(scores, dtype=np.float64)
    eps = 1e-12
    if scores.size == 0:
        return {
            "num_candidates": 0.0,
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
        "num_candidates": float(scores.size),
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


def _policy_features(block_lr, scores, strings, feature_names):
    main_bits = len(strings[0][0]) * 8
    side_bits = len(strings[1][0]) * 8
    num_points = int(block_lr.shape[0])
    features = {
        "num_points": float(num_points),
        "bpp_block": float((main_bits + side_bits) / max(1, num_points)),
    }
    features.update(_score_features(scores, num_points))
    return np.asarray([[features.get(name, 0.0) for name in feature_names]], dtype=np.float64)


def _load_topk_policy_model(args):
    if not getattr(args, "use_policy_topk", False):
        return None
    try:
        from joblib import load
    except ModuleNotFoundError as exc:
        raise RuntimeError("Policy Top-K requires joblib/scikit-learn in the active environment.") from exc
    bundle = load(args.topk_policy_model)
    return {
        "model": bundle["model"],
        "features": bundle["features"],
    }


def _policy_params(label, args):
    if label == "fastish":
        return args.topk_policy_fast_psnr_thresh, args.topk_policy_fast_factor
    return args.topk_policy_safe_psnr_thresh, args.topk_policy_safe_factor


def encoder(args, in_geo, in_normals, out_base_name, connection):
    """Encodes the geometry."""
    try:
        # Estimate sampling factor before encoding
        if args.scale is None:
            dist = sampling.get_med_dist(in_geo, 5)
            sfactor = sampling.get_pow2_factor(dist)
        else:
            sfactor = args.scale

        # Compress coordinates of tensors from bottleneck with G-PCC
        bottleneck_points = ME.utils.sparse_quantize(torch.Tensor(in_geo.astype(np.int32)).contiguous(), quantization_size=sfactor*8)
        bottleneck_bitstream = sparse_utils.compress_coordinates(bottleneck_points, os.path.split(out_base_name)[0])

        # Divide PC into blocks of the desired size. Get list of relative coordinates for points in each block
        blocks, blk_map, blocks_normals = pc2vox.pc2blocks(in_geo, args.blk_size*sfactor, normals=in_normals)
        num_blk_points_hr = np.array([blk.shape[0] for blk in blocks])

        # Sanity check
        # _, bottle_map, _ = pc2vox.pc2blocks(bottleneck_points.numpy(), int(args.blk_size/8))
        _, bottle_map, _ = pc2vox.pc2blocks(bottleneck_points.cpu().numpy(), int(args.blk_size/8))
        assert np.allclose(blk_map, bottle_map), "Latent representation block_map must match input block_map."
        
        # Load the latest model checkpoint
        model = dl_coding_model.CodingModel(args.num_filters, 1, latent_channels=args.latent_channels, with_pruning=args.with_pruning)

        device = torch.device("cuda") if args.cuda and torch.cuda.is_available() else torch.device("cpu")

        ckpt = torch.load(os.path.join(args.model_dir, lmbdas[args.rate_idx] + '.pth.tar'), map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        if args.cuda:
            model.to(device)
        if args.non_quantized:
            model.update()
        
        if args.use_super_res:
            if sfactor == 2:
                sr_model = dl_sr_model.SR_Model(args.sr_filters, 1, final_kernel=3)
            if sfactor == 4:
                sr_model = dl_sr_model.SR_Model(args.sr_filters, 1, final_kernel=5)

            sr_ckpt = torch.load(os.path.join(args.sr_model_dir, 'SF_' + str(sfactor) + '.pth.tar'), map_location=device)
            sr_model.load_state_dict(sr_ckpt["state_dict"])

            if args.cuda:
                sr_model.to(device)
        
        final_bitstream_features = []
        final_rho = np.ones(len(blocks), float)
        final_rho_sr = np.ones(len(blocks), float)
        if args.with_pruning:
            num_blk_points_lr = np.zeros((len(blocks), 3), np.uint32)
        else:
            num_blk_points_lr = np.zeros((len(blocks), 1), np.uint32)
        
        # Initialize the reconstructed PC (empty)
        out_geo = np.array([], dtype=np.int32).reshape(0, 3)

        policy_bundle = _load_topk_policy_model(args)
        policy_counts = {}

        # Iterate all blocks
        for i in tqdm(range(len(blocks))):
            
            temp_blk_hr = blocks[i]
            if blocks_normals is not None:
                temp_norm_hr = blocks_normals[i]
            else:
                temp_norm_hr = None

            # Down-sample block
            temp_blk_lr, temp_norm_lr = sampling.pc_downsampling(temp_blk_hr, sfactor, in_normal=temp_norm_hr)
            num_blk_points_lr[i, 0] = temp_blk_lr.shape[0]
            
            # Encode block
            x = sparse_utils.point2sparse(temp_blk_lr, device)
            with torch.no_grad():
                tensors = model.compress(x, torch.tensor(args.q_step).to(torch.device(device)), is_integer_pipeline=(not args.non_quantized))
            if args.cuda:
                torch.cuda.empty_cache()
            # Decode block
            if args.with_pruning:
                with torch.no_grad():
                    out_tensors = model.decompress(tensors["strings"], torch.tensor(args.q_step).to(torch.device(device)), tensors["coordinates"], tensors["num_points_list"], is_integer_pipeline=(not args.non_quantized))
            else:
                with torch.no_grad():
                    out_tensors = model.decompress(tensors["strings"], torch.tensor(args.q_step).to(torch.device(device)), tensors["coordinates"], is_integer_pipeline=(not args.non_quantized))
            if args.cuda:
                torch.cuda.empty_cache()
            x_hat = out_tensors["x_hat"]
            # Encodes x losslessly using x_hat
            if args.lossless_geo:
                mask = sparse_utils.isin(x_hat.C, x.C)
                tensors["strings"] = model.compress_residual(mask, x_hat.F, tensors["strings"])
            # Adds compressed block to final bitstream
            final_bitstream_features.extend([tensors["strings"]])
            # If using pruning, stores number of points of each upsampling step 
            if args.with_pruning:
                num_blk_points_lr[i] = np.squeeze(np.asarray(tensors["num_points_list"]))
            # Apply top-k optimization
            scores_tensor = x_hat.F[:,0]
            _, sorted_probabilities_index = torch.sort(scores_tensor, descending=True)
            sorted_x_hat_geo = x_hat.C[sorted_probabilities_index][:,1:].cpu().numpy()
            if args.use_legacy_topk:
                final_rho[i] = topk.full_topk_optimization(temp_blk_lr, temp_norm_lr, sorted_x_hat_geo,
                                                            num_blk_points_lr[i, 0], args.topk_metric, args.blk_size,
                                                            max_rho=args.max_topk, patience=args.topk_patience)
            elif policy_bundle is not None:
                scores = scores_tensor.detach().cpu().numpy()
                features = _policy_features(temp_blk_lr, scores, tensors["strings"], policy_bundle["features"])
                policy_label = str(policy_bundle["model"].predict(features)[0])
                policy_counts[policy_label] = policy_counts.get(policy_label, 0) + 1
                psnr_thresh, policy_factor = _policy_params(policy_label, args)
                final_rho[i] = topk.fast_topk_optimization(temp_blk_lr, temp_norm_lr, sorted_x_hat_geo,
                                                            num_blk_points_lr[i, 0], args.topk_metric, args.blk_size,
                                                            psnr_thresh=psnr_thresh,
                                                            multiplying_factor=policy_factor,
                                                            initial_rho=args.topk_initial_rho,
                                                            max_rho=args.max_topk)
            elif args.use_adaptive_topk:
                final_rho[i] = topk.adaptive_fast_topk_optimization(temp_blk_lr, temp_norm_lr, sorted_x_hat_geo,
                                                                     num_blk_points_lr[i, 0], args.topk_metric, args.blk_size,
                                                                     base_psnr_thresh=args.topk_psnr_thresh,
                                                                     base_multiplying_factor=args.topk_multiplying_factor,
                                                                     initial_rho=args.topk_initial_rho,
                                                                     max_rho=args.max_topk)
            else:
                final_rho[i] = topk.fast_topk_optimization(temp_blk_lr, temp_norm_lr, sorted_x_hat_geo,                                                        
                                                            num_blk_points_lr[i, 0], args.topk_metric, args.blk_size,
                                                            psnr_thresh=args.topk_psnr_thresh,
                                                            multiplying_factor=args.topk_multiplying_factor,
                                                            initial_rho=args.topk_initial_rho,
                                                            max_rho=args.max_topk)
                
            # Generate decoded block
            decoded_x = sorted_x_hat_geo[:round(num_blk_points_lr[i, 0]*final_rho[i])]

            if args.use_super_res and final_rho[i] > 0:
                # Basic Upsampling
                dec_x_up = sampling.pc_upsampling(decoded_x, sfactor)
                bin_block = sparse_utils.point2sparse(dec_x_up, device)
                # Super-Resolution
                with torch.no_grad():
                    unet_block = sr_model(bin_block)
                if args.cuda:
                    torch.cuda.empty_cache()
                # Apply top-k optimization
                _, sorted_probabilities_index = torch.sort(unet_block.F[:,0], descending=True)
                sorted_unet_block_geo = unet_block.C[sorted_probabilities_index][:,1:].cpu().numpy()
                if args.use_legacy_topk:
                    final_rho_sr[i] = topk.full_topk_optimization(temp_blk_hr, temp_norm_hr, sorted_unet_block_geo,
                                                                num_blk_points_hr[i], args.topk_metric, args.blk_size*sfactor,
                                                                max_rho=args.max_topk, patience=args.topk_patience)
                elif args.use_adaptive_topk:
                    final_rho_sr[i] = topk.adaptive_fast_topk_optimization(temp_blk_hr, temp_norm_hr, sorted_unet_block_geo,
                                                                        num_blk_points_hr[i], args.topk_metric, args.blk_size*sfactor,
                                                                        base_psnr_thresh=args.topk_psnr_thresh,
                                                                        base_multiplying_factor=args.topk_multiplying_factor,
                                                                        initial_rho=args.topk_initial_rho,
                                                                        max_rho=args.max_topk)
                else:
                    final_rho_sr[i] = topk.fast_topk_optimization(temp_blk_hr, temp_norm_hr, sorted_unet_block_geo,                                                        
                                                                num_blk_points_hr[i], args.topk_metric, args.blk_size*sfactor,
                                                                psnr_thresh=args.topk_psnr_thresh,
                                                                multiplying_factor=args.topk_multiplying_factor,
                                                                initial_rho=args.topk_initial_rho,
                                                                max_rho=args.max_topk)
            # Reconstruct geometry (before up-sampling and super-resolution)
            decoded_x = decoded_x + (args.blk_size * blk_map[i])
            out_geo = np.concatenate((out_geo, decoded_x))

        if args.with_pruning:
            # When using pruning, num_dec_pts contains the number of points to be used in each decoder upsampling step
            num_dec_pts = num_blk_points_lr
            num_dec_pts[:, 0] = num_dec_pts[:, 0] * final_rho
            num_dec_pts = np.around(num_dec_pts).astype(int)
        else:
            # When not using pruning, num_dec_pts contains the number of points to be used in the decoded block
            num_dec_pts = np.around(num_blk_points_lr * np.expand_dims(final_rho, 1)).astype(int)
        
        if not args.use_super_res:
            num_dec_pts_sr = None
        else:
            num_dec_pts_sr = np.around(num_blk_points_hr * final_rho_sr).astype(int)
                
        # Write to bitstream
        with gzip.open(out_base_name + ".geo.gz", "wb") as f:
            pickle.dump([num_dec_pts, num_dec_pts_sr, args.rate_idx, sfactor, args.q_step, args.blk_size, args.with_pruning, args.color_rate_idx, final_bitstream_features, bottleneck_bitstream], f, pickle.HIGHEST_PROTOCOL)
        
        # Write reconstructed PC to file
        pc2vox.save_pc(out_base_name + ".geo_enc.ply", out_geo)

        if policy_bundle is not None:
            with open(out_base_name + ".topk_policy.log", "w") as f:
                f.write("Top-K policy counts:\n")
                for label, count in sorted(policy_counts.items()):
                    f.write(f"{label}: {count}\n")

        # Clear models from memory
        if args.mode == 'geo_color' and args.cuda:
            del model, ckpt, x, tensors, out_tensors, x_hat, sorted_probabilities_index, bottleneck_points, _
            if args.use_super_res:
                del sr_model, sr_ckpt, bin_block, unet_block
            torch.cuda.empty_cache()
    
    except Exception as e:

        traceback.print_exc()
        print(e)
        connection.send(None)
        return

    connection.send(out_geo)
    # return out_geo


def decoder(args, stream_filename):
    """Decodes the geometry."""

    with gzip.open(stream_filename, 'rb') as f:
        num_dec_pts, num_dec_pts_sr, rate_idx, sfactor, q_step, blk_size, with_pruning, color_rate_idx, final_bitstream_features, bottleneck_bitstream = pickle.load(f)

    # Check if Super-Resolution is being used 
    if num_dec_pts_sr is None:
        use_super_res = False
    else:
        use_super_res = True

    # Initialize the reconstructed PC (empty)
    out_geo = np.array([], dtype=np.int32).reshape(0, 3)
    out_geo_low_res = np.array([], dtype=np.int32).reshape(0, 3)

    # Obtains coordinates of bottleneck tensors by G-PCC decompression
    bottleneck_points = sparse_utils.decompress_coordinates(bottleneck_bitstream, os.path.split(stream_filename)[0])
    bottleneck_blocks, blk_map, _ = pc2vox.pc2blocks(bottleneck_points, int(blk_size/8))

    # Load the latest model checkpoint
    model = dl_coding_model.CodingModel(args.num_filters, 1, latent_channels=args.latent_channels, with_pruning=with_pruning)

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    ckpt = torch.load(os.path.join(args.model_dir, lmbdas[rate_idx] + '.pth.tar'), map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    if args.cuda:
        model.to(device)
    if args.non_quantized:
        model.update()

    if use_super_res:
        if sfactor == 2:
            sr_model = dl_sr_model.SR_Model(args.sr_filters, 1, final_kernel=3)
        if sfactor == 4:
            sr_model = dl_sr_model.SR_Model(args.sr_filters, 1, final_kernel=5)

        sr_ckpt = torch.load(os.path.join(args.sr_model_dir, 'SF_' + str(sfactor) + '.pth.tar'), map_location=device)
        sr_model.load_state_dict(sr_ckpt["state_dict"])

        if args.cuda:
            sr_model.to(device)

    # Iterate all blocks
    for i in tqdm(range(len(num_dec_pts))):
        # Unpack string corresponding to the coded block
        strings = final_bitstream_features[i]
        # Decode block coordinates
        coords = bottleneck_blocks[i] * 8
        coords = np.concatenate((np.zeros((coords.shape[0], 1)), coords), axis=1)
        coords = torch.tensor(coords, dtype=torch.int32).to(torch.device(device))
        # Decode block
        if with_pruning:
            with torch.no_grad():
                num_points_list = list(np.expand_dims(num_dec_pts[i], 1))
                out_tensors = model.decompress(strings, torch.tensor(q_step).to(torch.device(device)), coords, num_points_list, is_integer_pipeline=(not args.non_quantized))
        else:
            with torch.no_grad():
                out_tensors = model.decompress(strings, torch.tensor(q_step).to(torch.device(device)), coords, is_integer_pipeline=(not args.non_quantized))
        if args.cuda:
            torch.cuda.empty_cache()
        x_hat = out_tensors["x_hat"]
        # Get decoded block points
        if len(strings) == 3:
            # If three strings are present, lossless residual coding was used and x_hat contain all correct points
            points = x_hat.C[:,1:].cpu().numpy()
        else:
            # Applies top-k binarization
            _, sorted_probabilities_index = torch.sort(x_hat.F[:,0], descending=True)
            sorted_x_hat_geo = x_hat.C[sorted_probabilities_index][:,1:].cpu().numpy()
            points = sorted_x_hat_geo[:num_dec_pts[i, 0]]

        out_geo_low_res = np.concatenate((out_geo_low_res, points + (blk_size * blk_map[i])))
        
        # Basic Upsampling
        points = sampling.pc_upsampling(points, sfactor)
        
        if use_super_res and num_dec_pts[i, 0] > 0:
            # Get upsampled block
            bin_block = sparse_utils.point2sparse(points, device)
            # Super-Resolution
            with torch.no_grad():
                unet_block = sr_model(bin_block)
            if args.cuda:
                torch.cuda.empty_cache()
            # Applies top-k binarization
            _, sorted_probabilities_index = torch.sort(unet_block.F[:,0], descending=True)
            sorted_unet_block_geo = unet_block.C[sorted_probabilities_index][:,1:].cpu().numpy()
            points = sorted_unet_block_geo[:num_dec_pts_sr[i]]
                    
        # Merge block points in the fully reconstructed PC
        points = points + (blk_size*sfactor * blk_map[i])
        out_geo = np.concatenate((out_geo, points))

    # Write reconstructed PC to file
    pc2vox.save_pc(stream_filename + ".geo_dec.ply", out_geo)
    pc2vox.save_pc(stream_filename + ".geo_dec_lowres.ply", out_geo_low_res, np.zeros_like(out_geo_low_res, dtype=np.uint8))

    # Clear models from memory
    if args.mode == 'geo_color' and args.cuda:
        del model, ckpt, coords, out_tensors, x_hat, sorted_probabilities_index, bottleneck_points, _
        if use_super_res:
            del sr_model, sr_ckpt, bin_block, unet_block
        torch.cuda.empty_cache()

    return out_geo, out_geo_low_res, sfactor, color_rate_idx
