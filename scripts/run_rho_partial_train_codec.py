"""Evaluate all5 + 10% Thaidancer ExtraTrees through the actual L16 codec.

Historical baseline and original ExtraTrees timings are explicitly labelled.
Thaidancer full-cloud metrics include training blocks and are development-only;
its separate held-out exact-NN pilot is the generalization quality comparison.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys
import subprocess
import time
import traceback

from run_rho_l16_codec import ROOT, LAMBDAS, command, comparison, read_csv, timing, write_csv

SEQ = 'Thaidancer_viewdep_vox12'
DATASETS = [SEQ, 'RWT70 – StMichael', 'RWT130 – Bouquet',
            'House_without_roof_00057_vox12', 'CITIUSP_vox13']
MODEL = ROOT / 'results/rho_thaidancer_partial_train_l16/topk_rho_l16_all5_plus_thaidancer10.joblib'
REFERENCE = ROOT / 'results/rho_external_l16'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wait_for_gpu(out):
    """Wait without interrupting anyone else's GPU job (single-GPU workspace)."""
    status = out / 'GPU_STATUS.json'
    while True:
        available = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
        free = int(available.strip().splitlines()[0])
        ready = free >= 22000
        status.write_text(json.dumps(dict(status='ready' if ready else 'waiting_for_vram', free_mib=free,
            required_mib=22000, note='Do not interrupt other GPU jobs; poll every 30 seconds.'), indent=2)+'\n')
        if ready:
            return
        print(f'WAIT GPU: {free} MiB free, need >=22000 MiB; retry in 30 sec', flush=True)
        time.sleep(30)


def report(out):
    comparison(out)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from compute_bd_d1 import bj_delta
    metrics = {(r['experiment'], r['dataset'], r['rate']): r
               for r in read_csv(out / 'metrics_d1d2.csv') if r['status'] == 'ok'}
    previous = {(r['dataset'], r['rate']): r for r in read_csv(REFERENCE / 'comparison.csv')}
    rows = []
    for r in read_csv(out / 'comparison.csv'):
        old = previous[(r['dataset'], r['rate'])]
        rows.append(dict(dataset=r['dataset'], rate=r['rate'],
            evaluation_role='development_full_cloud_includes_train_blocks' if r['dataset'] == SEQ else 'no_labels_used_for_training',
            baseline_bpp=r['baseline_bpp'], original_model_bpp=old['model_bpp'], adapted_model_bpp=r['model_bpp'],
            baseline_d1_psnr_sym=r['baseline_d1_psnr_sym'], original_model_d1_psnr_sym=old['model_d1_psnr_sym'],
            adapted_model_d1_psnr_sym=r['model_d1_psnr_sym'], adapted_minus_baseline_db=r['d1_psnr_sym_delta_db'],
            baseline_encode_sec_historical=r['baseline_encode_sec'], original_model_encode_sec_historical=old['model_encode_sec'],
            adapted_encode_sec_current=r['model_encode_sec'], baseline_decode_sec_historical=r['baseline_decode_sec'],
            original_model_decode_sec_historical=old['model_decode_sec'], adapted_decode_sec_current=r['model_decode_sec']))
    write_csv(out / 'comparison_three_methods.csv', rows)
    bd = []
    for seq in DATASETS:
        for anchor in ['baseline', 'original_model']:
            for metric in ['d1_psnr_sym', 'd2_psnr_sym']:
                pairs = [(metrics.get((anchor, seq, str(rate))), metrics.get(('rho_l16', seq, str(rate)))) for rate in range(5)]
                if not all(a and b and a.get(metric) and b.get(metric) for a, b in pairs):
                    continue
                ar, aq, br, bq = zip(*[(float(a['bpp']), float(a[metric]), float(b['bpp']), float(b[metric])) for a, b in pairs])
                record = dict(dataset=seq, anchor=anchor, metric=metric, bd_rate_percent='', bd_psnr_db='',
                    evaluation_role='development_full_cloud_includes_train_blocks' if seq == SEQ else 'no_labels_used_for_training', status='ok')
                try:
                    record['bd_rate_percent'] = bj_delta(ar, aq, br, bq, mode=1)
                    record['bd_psnr_db'] = bj_delta(ar, aq, br, bq, mode=0)
                except ValueError as error:
                    record['status'] = str(error)
                bd.append(record)
    write_csv(out / 'bd_comparison.csv', bd)
    failures = list((out / 'failures').glob('*.json')) if (out / 'failures').exists() else []
    (out / 'STATUS.md').write_text(
        '# ExtraTrees train thêm 10% Thaidancer — codec L16\n\n'
        f'Hoàn thành {len(rows)}/25 cấu hình; {len(failures)} cấu hình có lỗi được lưu riêng.\n\n'
        'Model: năm sequence gốc + 26 block Thaidancer × 5 rate, hai tầng ExtraTrees; không nhân hệ số c.\n\n'
        '- comparison_three_methods.csv: baseline / model cũ / model train thêm.\n'
        '- bd_comparison.csv: BD-Rate và BD-PSNR khi có đủ năm rate.\n'
        '- Thaidancer toàn cloud có chứa 26 block train: chỉ là kết quả development, không dùng làm test độc lập.\n'
        '- Kết quả test Thaidancer riêng: ../rho_thaidancer_partial_train_l16/RESULTS.md (191 block giữ lại, 44 block đệm).\n'
        '- Thời gian baseline/model cũ là số lịch sử; model mới đo ở lần chạy này. Không phải benchmark cùng phiên hay chạy lặp.\n'
        '- GPU_STATUS.json cho biết có đang chờ tác vụ khác nhả VRAM hay không; thời gian chờ không tính vào encode/decode.\n'
        '- Chỉ đưa vào bảng các cấu hình đã kiểm tra payload neural, encode/decode và PSNR thành công.\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/rho_partial_train_codec_l16')
    ap.add_argument('--dataset', action='append', choices=DATASETS)
    ap.add_argument('--rate', action='append', type=int, choices=range(5))
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('OMP_NUM_THREADS', '8')
    os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT / '.torch_extensions'))
    import joblib
    import numpy as np
    import pandas as pd
    bundle = joblib.load(MODEL)
    meta, codec = bundle['adaptation_metadata'], bundle['codec_metadata']
    assert meta['added_rows'] == 130 and meta['original_rows'] == 42070
    assert codec['latent_channels'] == 16 and bundle['features'] == meta['features']
    assert not set(meta['train_block_ids']) & set(meta['heldout_block_ids'])
    for entry in codec['checkpoints']:
        assert sha(entry['path']) == entry['sha256']
    baseline = {(r['dataset'], r['rate']): r for r in read_csv(REFERENCE / 'baseline_reference/summary.csv')}
    assert len(baseline) == 25
    for seq in DATASETS:
        assert (ROOT / f'data/ply_all/{seq}.ply').is_file()
        for rate in range(5):
            assert Path(baseline[(seq, str(rate))]['stream_file']).is_file()
    if args.check_only:
        print('PASS model, 10% spatial split, L16 checkpoints, 25 baseline streams and five inputs.', flush=True)
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; refusing silent CPU codec run')
    out = args.out.resolve()
    out.mkdir(exist_ok=True)
    for folder in ['inputs', 'baseline_reference', 'failures']:
        (out / folder).mkdir(exist_ok=True)
    manifest = dict(model_sha256=sha(MODEL), adaptation_metadata=meta, codec_metadata=codec,
        encoder='geo_coding_rho_model_released: same computations, release block tensors before next iteration',
        encoder_sha256=sha(ROOT / 'src/geo_coding_rho_model_released.py'),
        timing='Current model runs versus historical baseline and original-model measurements; no paired timing claim.',
        thaidancer='Full-cloud development only; held-out evaluation separately reported on 191 blocks.',
        datasets=DATASETS)
    path = out / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    write_csv(out / 'baseline_reference/summary.csv', list(baseline.values()))
    if not (out / 'metrics_d1d2.csv').exists():
        initial = [dict(r, experiment='original_model') if r['experiment'] == 'rho_l16' else r
                   for r in read_csv(REFERENCE / 'metrics_d1d2.csv') if r['experiment'] in ['baseline', 'rho_l16']]
        write_csv(out / 'metrics_d1d2.csv', initial)
    done = {(r['dataset'], r['rate']): r for r in read_csv(out / 'summary.csv')}
    report(out)
    for seq in args.dataset or DATASETS:
        alias = re.sub(r'[^A-Za-z0-9_]+', '_', seq).strip('_')
        source = ROOT / f'data/ply_all/{seq}.ply'
        link = out / 'inputs' / f'{alias}.ply'
        if not link.exists():
            link.symlink_to(source)
        assert link.resolve() == source.resolve()
        for rate in args.rate or list(range(5)):
            key = seq, str(rate)
            print('START PARTIAL-TRAIN CODEC', seq, 'R'+str(rate), flush=True)
            run = out / 'model' / f'R{rate}' / alias
            run.mkdir(parents=True, exist_ok=True)
            stream = run / f'{alias}.geo.gz'
            failure = out / 'failures' / f'{alias}_R{rate}.json'
            try:
                common = [sys.executable, '-u', ROOT / 'src/vm_rho_model_released.py', '--cuda', '--latent_channels', '16']
                if not (run / 'encode.complete').exists():
                    wait_for_gpu(out)
                    command(common + ['compress', '-i', link, '-o', run.parent, '-r', rate,
                        '--model_dir', codec['codec_model_dir'], '--rho_model', MODEL, '--rho_jobs', '1', '--keep_intermediate_files'])
                    (run / 'encode.complete').write_text('encode complete; parity verified separately\n')
                with gzip.open(stream, 'rb') as f:
                    current = pickle.load(f)
                with gzip.open(baseline[key]['stream_file'], 'rb') as f:
                    ref = pickle.load(f)
                if current[2:7] != ref[2:7] or current[-2:] != ref[-2:]:
                    raise ValueError('Neural payload/config differs from historical baseline; excluded from matched comparison')
                if seq == SEQ:
                    actual = pd.read_csv(run / f'{alias}.rho_predictions.csv')
                    expected = pd.read_csv(ROOT / 'results/rho_thaidancer_partial_train_l16/heldout_predictions.csv')
                    expected = expected[expected.rate_idx.eq(rate)]
                    check = expected.merge(actual, on=['block_id', 'rate_idx'], validate='one_to_one')
                    assert len(check) == 191
                    np.testing.assert_array_equal(check.partial_train_model_k, check.k)
                    (run / 'heldout_k_verified.txt').write_text('191 held-out block K agree with independent exact-NN replay\n')
                del current, ref
                if not (run / 'decode.complete').exists():
                    wait_for_gpu(out)
                    command(common + ['decompress', '-i', stream, '--model_dir', codec['codec_model_dir'], '--keep_intermediate_files'])
                    (run / 'decode.complete').write_text('ok\n')
                eg, et = timing(run / 'time_stats.log', 'Encoding')
                dg, dt = timing(run / 'time_stats.log', 'Decoding')
                done[key] = dict(dataset=seq, rate=rate, **{'lambda': LAMBDAS[rate]}, compress_status=0, decompress_status=0,
                    geometry_bytes=stream.stat().st_size, total_bytes=stream.stat().st_size,
                    encoding_geometry_sec=eg, encoding_total_sec=et, decoding_geometry_sec=dg, decoding_total_sec=dt,
                    stream_file=str(stream), decoded_file=str(stream) + '.geo_dec.ply')
                write_csv(out / 'summary.csv', list(done.values()))
                command([sys.executable, '-u', ROOT / 'evaluate_psnr_results.py', '--data_dir', ROOT / 'data/ply_all',
                    '--compute_d2', '--out_csv', out / 'metrics_d1d2.csv', f'rho_l16={out}'])
                checked = {(r['experiment'], r['dataset'], r['rate']): r for r in read_csv(out / 'metrics_d1d2.csv')}
                assert checked[('rho_l16', *key)]['status'] == 'ok'
                # A successful rerun may retire a previous failure without deleting it.
                if failure.exists():
                    failure.rename(failure.with_suffix('.resolved'))
                report(out)
                print('COMPLETE PARTIAL-TRAIN CODEC', seq, 'R'+str(rate), flush=True)
            except Exception as error:
                failure.write_text(json.dumps(dict(dataset=seq, rate=rate, error=str(error), traceback=traceback.format_exc()), indent=2) + '\n')
                print('FAILED', seq, 'R'+str(rate), str(error), flush=True)
                report(out)
                continue
    report(out)
    completed = len(read_csv(out / 'comparison.csv'))
    (out / 'RUN_FINISHED.json').write_text(json.dumps(dict(completed=completed, planned=25,
        failures=len(list((out / 'failures').glob('*.json'))), status='complete' if completed == 25 else 'partial'), indent=2)+'\n')
    print('RUN FINISHED', completed, '/25', flush=True)


if __name__ == '__main__':
    main()
