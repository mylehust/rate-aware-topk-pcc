#!/usr/bin/env python3
"""Geometry codec entry point for online per-rate baseline/ML scalar calibration."""
import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['geo'], default='geo')
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--num_filters', type=int, default=None, help='Default: infer from codec checkpoint')
    parser.add_argument('--latent_channels', type=int, default=None, help='Default: infer from codec checkpoint')
    commands = parser.add_subparsers(dest='command', required=True)
    compress = commands.add_parser('compress', help='Baseline calibration blocks; fitted scalar times ML on other blocks')
    compress.add_argument('-i', dest='input_file', required=True)
    compress.add_argument('-o', dest='output_dir', required=True)
    compress.add_argument('-r', dest='rate_idx', type=int, choices=range(5), required=True)
    compress.add_argument('--rho_calibration_plan',required=True,help='JSON calibration block IDs fixed before this encode')
    compress.add_argument('--rho_model', required=True, help='LOSO M6 hurdle bundle .joblib')
    compress.add_argument('--rho_mode', choices=['hurdle', 'regressor'], default='hurdle')
    compress.add_argument('--rho_cap_threshold', type=float, default=None,
                          help='Override cap threshold; default uses the trained bundle threshold')
    compress.add_argument('--rho_jobs', type=int, default=1, help='CPU inference workers')
    compress.add_argument('--blk_size', type=int, choices=[128], default=128)
    compress.add_argument('--scale', type=int, choices=[1], default=1)
    compress.add_argument('--q_step', type=float, choices=[1.], default=1.)
    for command in [compress, commands.add_parser('decompress', help='Reuse existing bitstream decoder')]:
        if command is not compress:
            command.add_argument('-i', dest='input_file', required=True)
        command.add_argument('--model_dir', default='models/Codec_quantized')
        command.add_argument('--keep_intermediate_files', action='store_true')
    args = parser.parse_args()
    args.topk_metric = 'd1'
    args.with_pruning = args.use_super_res = args.lossless_geo = args.non_quantized = False
    args.color_rate_idx = 4
    return args


def main():
    args = parse_args()
    if args.command == 'compress' and not Path(args.rho_model).is_file():
        raise FileNotFoundError(args.rho_model)
    os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(Path(__file__).resolve().parents[1]/'.torch_extensions'))
    import vm as original_vm
    import geo_coding_rho_calibrated
    import torch
    if args.command == 'compress':
        rate = args.rate_idx
    else:
        import gzip
        import pickle
        with gzip.open(args.input_file, 'rb') as f:
            rate = pickle.load(f)[2]
    state = torch.load(Path(args.model_dir)/(geo_coding_rho_calibrated.LAMBDAS[rate]+'.pth.tar'),
                       map_location='cpu')['state_dict']
    inferred = dict(num_filters=int(state['analysis_transform.conv0.kernel'].shape[-1]),
                    latent_channels=int(state['analysis_transform.conv3.kernel'].shape[-1]))
    for name, value in inferred.items():
        requested = getattr(args, name)
        if requested is not None and requested != value:
            raise ValueError(f'{name}={requested} does not match checkpoint ({value})')
        setattr(args, name, value)
    del state
    # Select the new module in THIS process only; no source file is edited.
    # Multiprocessing uses the named encoder in geo_coding_rho_calibrated.
    original_vm.geo_coding = geo_coding_rho_calibrated
    if args.command == 'compress':
        original_vm.compress(args)
    else:
        original_vm.decompress(args)


if __name__ == '__main__':
    main()
