#!/usr/bin/env python3
"""External-only L16 test: fixed all-five model, fresh paired baseline, full-cloud metrics."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys

from run_rho_l16_codec import ROOT, LAMBDAS, read_csv, write_csv, command, timing, comparison
from train_rho_l16_final import TRAIN, EXTERNAL


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', action='append', choices=EXTERNAL)
    ap.add_argument('--rate', action='append', type=int, choices=range(5))
    ap.add_argument('--out_root', type=Path, default=Path('results/rho_external_l16'))
    ap.add_argument('--model', type=Path, default=Path('results/topk_block_dataset_l16_v1/final_model/topk_rho_l16_all5.joblib'))
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('OMP_NUM_THREADS', '8')
    os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT/'.torch_extensions'))
    import joblib
    bundle = joblib.load(args.model)
    if set(bundle.get('training_sequences', [])) != set(TRAIN):
        raise ValueError('Expected final model trained on exactly the five original sequences')
    codec = bundle['codec_metadata']
    if codec['latent_channels'] != 16 or set(TRAIN) & set(EXTERNAL):
        raise ValueError('Wrong codec or train/test overlap')
    model_dir = Path(codec['codec_model_dir'])
    for ckpt in codec['checkpoints']:
        path = model_dir/(LAMBDAS[ckpt['rate']]+'.pth.tar')
        if hashlib.sha256(path.read_bytes()).hexdigest() != ckpt['sha256']:
            raise ValueError(f'Codec differs from training: {path}')
    for seq in EXTERNAL:
        if not (ROOT/f'data/ply_all/{seq}.ply').exists():
            raise FileNotFoundError(seq)
    out = args.out_root.resolve()
    if any(c.isspace() or ord(c) > 127 for c in str(out)):
        raise ValueError('Use an ASCII output root without spaces for the legacy G-PCC shell command')
    print('Validated disjoint external test sequences, frozen model and L16 checkpoint hashes.', flush=True)
    if args.check_only:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        final_training_metadata=bundle['final_training_metadata'], codec_metadata=codec,
        test_sequences=EXTERNAL, baseline='fresh original search, same session and checkpoint',
        direct='fixed hurdle threshold=0.5; no search, PSNR check, gating or external tuning')
    path = out/'test_manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing run configuration differs; use a new output root')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    del bundle
    baseline_root = out/'baseline_reference'
    baseline_root.mkdir(exist_ok=True)
    inputs = out/'inputs'
    inputs.mkdir(exist_ok=True)
    direct_rows = {(r['dataset'], r['rate']): r for r in read_csv(out/'summary.csv')}
    baseline_rows = {(r['dataset'], r['rate']): r for r in read_csv(baseline_root/'summary.csv')}
    for seq in args.dataset or EXTERNAL:
        # Unicode/spaces in the RWT filenames broke the old unquoted G-PCC
        # subprocess path. An ASCII symlink preserves the original file bytes.
        alias = re.sub(r'[^A-Za-z0-9_]+', '_', seq).strip('_')
        source = ROOT/f'data/ply_all/{seq}.ply'
        link = inputs/(alias+'.ply')
        if not link.exists():
            link.symlink_to(source)
        if link.resolve() != source.resolve():
            raise ValueError('Input alias points to the wrong dataset')
        for rate in args.rate or list(range(5)):
            print(f'===== EXTERNAL TEST: {seq} R{rate} =====', flush=True)
            key = seq, str(rate)
            payloads = {}
            for kind in ['baseline', 'model']:
                stage_root = out/kind/f'R{rate}'
                run_dir = stage_root/alias
                run_dir.mkdir(parents=True, exist_ok=True)
                stream = run_dir/(alias+'.geo.gz')
                entry = ROOT/('src/vm.py' if kind == 'baseline' else 'src/vm_rho_model.py')
                common = [sys.executable, '-u', entry, '--mode', 'geo', '--cuda', '--latent_channels', '16']
                if not (run_dir/'encode.complete').exists() or not stream.exists():
                    argv = common+['compress', '-i', link, '-r', rate, '-o', stage_root,
                                   '--model_dir', model_dir, '--keep_intermediate_files']
                    if kind == 'model':
                        argv += ['--rho_model', args.model]
                    command(argv)
                    (run_dir/'encode.complete').write_text('ok\n')
                if not (run_dir/'decode.complete').exists() or not Path(str(stream)+'.geo_dec.ply').exists():
                    command(common+['decompress', '-i', stream, '--model_dir', model_dir, '--keep_intermediate_files'])
                    (run_dir/'decode.complete').write_text('ok\n')
                with gzip.open(stream, 'rb') as f:
                    content = pickle.load(f)
                payloads[kind] = (content[2:7], content[-2:])
                eg, et = timing(run_dir/'time_stats.log', 'Encoding')
                dg, dt = timing(run_dir/'time_stats.log', 'Decoding')
                record = dict(dataset=seq, rate=rate, **{'lambda': LAMBDAS[rate]},
                    compress_status=0, decompress_status=0, geometry_bytes=stream.stat().st_size,
                    total_bytes=stream.stat().st_size, encoding_geometry_sec=eg, encoding_total_sec=et,
                    decoding_geometry_sec=dg, decoding_total_sec=dt, time_log=str(run_dir/'time_stats.log'),
                    bitstream_log=str(run_dir/'bitstream_stats.log'), stream_file=str(stream),
                    decoded_file=str(stream)+'.geo_dec.ply')
                if kind == 'baseline':
                    baseline_rows[key] = record
                else:
                    direct_rows[key] = record
            if payloads['baseline'] != payloads['model']:
                raise ValueError(f'Baseline/model entropy payload mismatch: {seq} R{rate}')
            write_csv(out/'summary.csv', list(direct_rows.values()))
            write_csv(baseline_root/'summary.csv', list(baseline_rows.values()))
            command([sys.executable, '-u', ROOT/'evaluate_psnr_results.py', '--data_dir', ROOT/'data/ply_all',
                '--compute_d2', '--out_csv', out/'metrics_d1d2.csv',
                f'baseline={baseline_root}', f'rho_l16={out}'])
            metrics = {(r['experiment'], r['dataset'], r['rate']): r for r in read_csv(out/'metrics_d1d2.csv')}
            for experiment in ['baseline', 'rho_l16']:
                if metrics[(experiment, *key)]['status'] != 'ok':
                    raise RuntimeError(f'Metric evaluation failed for {experiment} {seq} R{rate}')
            comparison(out)
            print(f'EXTERNAL COMPLETE: {seq} R{rate} -> {out/"comparison.csv"}', flush=True)
    print(f'DONE EXTERNAL TEST. Results: {out/"comparison.csv"}', flush=True)


if __name__ == '__main__':
    main()
