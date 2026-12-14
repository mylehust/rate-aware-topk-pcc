#!/usr/bin/env python3
"""Run L16 direct-rho encode/decode, full-cloud PSNR, and a matched baseline report."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['EPFL_vox13', 'Facade_00009_vox12', 'Shiva_00035_vox12',
         'boxer_viewdep_vox12', 'soldier_vox10_0690']
LAMBDAS = ['0.05', '0.025', '0.01', '0.005', '0.0025']


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def command(argv):
    print('+ ' + ' '.join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), check=True, cwd=ROOT)


def timing(path, section):
    text = path.read_text()
    match = re.search(section+r':\s*Geometry:\s*([\d.eE+-]+) seconds\s*Total:\s*([\d.eE+-]+)', text)
    if not match:
        raise ValueError(f'Missing {section} timing: {path}')
    return float(match[1]), float(match[2])


def comparison(out):
    metrics = {(r['experiment'], r['dataset'], r['rate']): r
               for r in read_csv(out/'metrics_d1d2.csv') if r['status'] == 'ok'}
    base = {(r['dataset'], r['rate']): r for r in read_csv(out/'baseline_reference/summary.csv')}
    rows = []
    for direct in read_csv(out/'summary.csv'):
        key = direct['dataset'], direct['rate']
        if ('baseline', *key) not in metrics or ('rho_l16', *key) not in metrics:
            continue
        a, b = metrics[('baseline', *key)], metrics[('rho_l16', *key)]
        old = base[key]
        record = dict(dataset=key[0], rate=key[1], baseline_bpp=float(a['bpp']), model_bpp=float(b['bpp']),
            baseline_encode_sec=float(old['encoding_total_sec']), model_encode_sec=float(direct['encoding_total_sec']),
            baseline_decode_sec=float(old['decoding_total_sec']), model_decode_sec=float(direct['decoding_total_sec']))
        record['encode_time_saving_percent'] = 100*(1-record['model_encode_sec']/record['baseline_encode_sec'])
        record['decode_time_saving_percent'] = 100*(1-record['model_decode_sec']/record['baseline_decode_sec'])
        for metric in ['d1_psnr_sym', 'd2_psnr_sym']:
            record['baseline_'+metric] = a[metric]
            record['model_'+metric] = b[metric]
            if a[metric] and b[metric]:
                before, after = float(a[metric]), float(b[metric])
                record[metric+'_delta_db'] = 0. if before == after else after-before
            else:
                record[metric+'_delta_db'] = ''
        rows.append(record)
    write_csv(out/'comparison.csv', rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', action='append', choices=NAMES, help='Default: all five sequences')
    ap.add_argument('--rate', action='append', type=int, choices=range(5), help='Default: R0-R4')
    ap.add_argument('--out_root', type=Path, default=Path('results/rho_direct_l16'))
    ap.add_argument('--training_root', type=Path, default=Path('results/topk_block_dataset_l16_v1'))
    ap.add_argument('--baseline_root', type=Path, default=Path('results/baseline_LatsHyper16_gpu_fixed_v4'))
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('OMP_NUM_THREADS', '8')
    os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT/'.torch_extensions'))
    config = json.loads((args.training_root/'collection_config.json').read_text())
    if config['latent_channels'] != 16:
        raise ValueError('Training data are not L16')
    model_dir = Path(config['codec_model_dir'])
    import joblib
    hashes = {}
    for entry in config['checkpoints']:
        path = model_dir / (LAMBDAS[entry['rate']]+'.pth.tar')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Codec checkpoint differs from training: {path}')
    for seq in NAMES:
        path = args.training_root/'step3_rho_hurdle/models'/f'{seq}.joblib'
        bundle = joblib.load(path)
        if bundle['holdout'] != seq or bundle.get('codec_metadata') != config:
            raise ValueError(f'Model is not the matching L16 holdout: {path}')
        hashes[seq] = hashlib.sha256(path.read_bytes()).hexdigest()
        del bundle
    print('Validated all L16 checkpoints and all five LOSO models.', flush=True)
    if args.check_only:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; not silently running on CPU')
    out = args.out_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(training_config=config, model_sha256=hashes, mode='hurdle', inference_jobs=1,
                    baseline_root=str(args.baseline_root.resolve()))
    manifest_path = out/'run_config.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Output belongs to another configuration; choose a new out_root')
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    reference_dir = out/'baseline_reference'
    reference_dir.mkdir(exist_ok=True)
    baseline = {(r['dataset'], r['rate']): r for r in read_csv(args.baseline_root/'summary.csv')
                if r['compress_status'] == '0' and r['decompress_status'] == '0'}
    done = {(r['dataset'], r['rate']): r for r in read_csv(out/'summary.csv')}
    references = {(r['dataset'], r['rate']): r for r in read_csv(reference_dir/'summary.csv')}
    for seq in args.dataset or NAMES:
        for rate in args.rate or list(range(5)):
            key = seq, str(rate)
            print(f'===== L16 MODEL: {seq} R{rate} =====', flush=True)
            old = baseline[key]
            run_dir = out/f'R{rate}'/seq
            run_dir.mkdir(parents=True, exist_ok=True)
            stream = run_dir/f'{seq}.geo.gz'
            encoded_marker = run_dir/'encode.complete'
            decoded_marker = run_dir/'decode.complete'
            rho_model = args.training_root/'step3_rho_hurdle/models'/f'{seq}.joblib'
            if not encoded_marker.exists() or not stream.exists():
                command([sys.executable, '-u', ROOT/'src/vm_rho_model.py', '--cuda', '--latent_channels', '16',
                    'compress', '-i', ROOT/f'data/ply_all/{seq}.ply', '-r', rate, '-o', out/f'R{rate}',
                    '--model_dir', model_dir, '--rho_model', rho_model, '--keep_intermediate_files'])
                encoded_marker.write_text('ok\n')
            # Verify baseline is actually the same encoded codec payload, not just a folder named L16.
            with gzip.open(stream, 'rb') as f:
                current = pickle.load(f)
            with gzip.open(old['stream_file'], 'rb') as f:
                reference = pickle.load(f)
            if current[2:7] != reference[2:7] or current[-2:] != reference[-2:]:
                raise ValueError(f'Baseline codec payload/config mismatch: {seq} R{rate}')
            del current, reference
            if not decoded_marker.exists() or not Path(str(stream)+'.geo_dec.ply').exists():
                command([sys.executable, '-u', ROOT/'src/vm_rho_model.py', '--cuda', '--latent_channels', '16',
                    'decompress', '-i', stream, '--model_dir', model_dir, '--keep_intermediate_files'])
                decoded_marker.write_text('ok\n')
            eg, et = timing(run_dir/'time_stats.log', 'Encoding')
            dg, dt = timing(run_dir/'time_stats.log', 'Decoding')
            done[key] = dict(dataset=seq, rate=rate, **{'lambda': LAMBDAS[rate]},
                compress_status=0, decompress_status=0, geometry_bytes=stream.stat().st_size,
                total_bytes=stream.stat().st_size, encoding_geometry_sec=eg, encoding_total_sec=et,
                decoding_geometry_sec=dg, decoding_total_sec=dt, time_log=str(run_dir/'time_stats.log'),
                bitstream_log=str(run_dir/'bitstream_stats.log'), stream_file=str(stream),
                decoded_file=str(stream)+'.geo_dec.ply')
            references[key] = old
            write_csv(out/'summary.csv', list(done.values()))
            write_csv(reference_dir/'summary.csv', list(references.values()))
            command([sys.executable, '-u', ROOT/'evaluate_psnr_results.py', '--data_dir', ROOT/'data/ply_all',
                '--compute_d2', '--out_csv', out/'metrics_d1d2.csv',
                f'baseline={reference_dir}', f'rho_l16={out}'])
            checked = {(r['experiment'], r['dataset'], r['rate']): r
                       for r in read_csv(out/'metrics_d1d2.csv')}
            for experiment in ['baseline', 'rho_l16']:
                status = checked[(experiment, *key)]['status']
                if status != 'ok':
                    raise RuntimeError(f'PSNR evaluation failed: {experiment} {key}: {status}')
            comparison(out)
            print(f'Completed {seq} R{rate}. Report: {out / "comparison.csv"}', flush=True)
    print(f'DONE. Results: {out / "comparison.csv"}', flush=True)


if __name__ == '__main__':
    main()
