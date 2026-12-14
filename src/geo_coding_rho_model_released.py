"""Direct-rho encoder with GPU tensors released after each block.

The existing codec modules and on-disk geometry format are reused unchanged.
No Top-K search or distortion calculation is called in this encoder.
"""
import csv
import gzip
import os
import pickle
import traceback
from time import perf_counter

import joblib
import MinkowskiEngine as ME
import numpy as np
import torch
from tqdm import tqdm

import dl_coding_model
import pc2vox
import sparse_utils
from geo_coding import decoder  # Existing decoder reads the unchanged bitstream.
from rho_direct import FEATURES, features_from_scores, predict_rho, validate_bundle

LAMBDAS = ['0.05', '0.025', '0.01', '0.005', '0.0025']


def encoder(args, in_geo, in_normals, out_base_name, connection):
    try:
        device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
        bundle = validate_bundle(joblib.load(args.rho_model), jobs=args.rho_jobs)
        bottleneck = ME.utils.sparse_quantize(torch.tensor(in_geo.astype(np.int32)).contiguous(), quantization_size=8)
        bottleneck_stream = sparse_utils.compress_coordinates(bottleneck, os.path.dirname(out_base_name))
        blocks, block_map, _ = pc2vox.pc2blocks(in_geo, args.blk_size, normals=None)
        _, bottle_map, _ = pc2vox.pc2blocks(bottleneck.cpu().numpy(), args.blk_size//8)
        if not np.array_equal(block_map, bottle_map):
            raise ValueError('Bottleneck block map differs from input block map')
        ckpt = torch.load(os.path.join(args.model_dir, LAMBDAS[args.rate_idx]+'.pth.tar'), map_location=device)
        model = dl_coding_model.CodingModel(args.num_filters, 1, latent_channels=args.latent_channels,
                                          with_pruning=False)
        model.load_state_dict(ckpt['state_dict'])
        model.to(device)
        model.eval()
        streams, reconstruction = [], []
        counts = np.zeros((len(blocks), 1), dtype=int)
        fields = ['block_id', 'rate_idx', 'num_points', 'num_candidates', 'raw_rho', 'rho', 'k',
                  'branch', 'cap_probability', 'features_ms', 'prediction_ms'] + FEATURES[2:]
        with open(out_base_name+'.rho_predictions.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i, block in enumerate(tqdm(blocks)):
                x = sparse_utils.point2sparse(block, device)
                q = torch.tensor(args.q_step).to(device)
                with torch.no_grad():
                    encoded = model.compress(x, q, is_integer_pipeline=True)
                if args.cuda:
                    torch.cuda.empty_cache()
                with torch.no_grad():
                    decoded = model.decompress(encoded['strings'], q, encoded['coordinates'], is_integer_pipeline=True)['x_hat']
                if args.cuda:
                    torch.cuda.empty_cache()
                scores = decoded.F[:, 0]
                geo = decoded.C[torch.argsort(scores, descending=True)][:, 1:].cpu().numpy()
                score_values = scores.detach().cpu().numpy()
                begin = perf_counter()
                values = features_from_scores(score_values, len(block), args.rate_idx)
                features_ms = 1000*(perf_counter()-begin)
                begin = perf_counter()
                prediction = predict_rho(bundle, values, len(block), len(geo),
                                         mode=args.rho_mode, cap_threshold=args.rho_cap_threshold)
                prediction_ms = 1000*(perf_counter()-begin)
                counts[i, 0] = prediction['k']
                streams.append(encoded['strings'])
                reconstruction.append(geo[:prediction['k']] + args.blk_size*block_map[i])
                writer.writerow(dict(block_id=i, rate_idx=args.rate_idx, num_points=len(block),
                    num_candidates=len(geo), **prediction, features_ms=features_ms,
                    prediction_ms=prediction_ms, **dict(zip(FEATURES[2:], values[2:]))))
                # Release the previous sparse coordinate manager before next decompression.
                del decoded, scores, x, encoded, q
                if args.cuda:
                    torch.cuda.empty_cache()
        out_geo = np.concatenate(reconstruction, axis=0)
        with gzip.open(out_base_name+'.geo.gz', 'wb') as f:
            pickle.dump([counts, None, args.rate_idx, 1, args.q_step, args.blk_size,
                         False, args.color_rate_idx, streams, bottleneck_stream], f, pickle.HIGHEST_PROTOCOL)
        pc2vox.save_pc(out_base_name+'.geo_enc.ply', out_geo)
        connection.send(out_geo)
    except Exception:
        traceback.print_exc()
        connection.send(None)
