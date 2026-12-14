"""Collect post-test diagnostic labels; never add these rows to model training."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing silent CPU collection')
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    out = root / 'results/rho_l16_followup/thaidancer_oracle'
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((root / 'results/topk_block_dataset_l16_v1/collection_config.json').read_text())
    for checkpoint in old['checkpoints']:
        path = Path(checkpoint['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint['sha256']:
            raise ValueError(f'Checkpoint changed: {path}')
    source = root / 'data/ply_all/Thaidancer_viewdep_vox12.ply'
    manifest = dict(purpose='Post-test diagnosis only; excluded from training and model selection',
                    input=str(source), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    collection_config=old, sequence='Thaidancer_viewdep_vox12',
                    rate_order=[3, 4, 0, 1, 2])
    mp = out / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Existing diagnostic collection has different provenance')
    mp.write_text(json.dumps(manifest, indent=2)+'\n')
    output_csv = str(out / 'Thaidancer_viewdep_vox12_blocks.csv')
    if '--restart-incremental' in sys.argv:
        # Stop only our exact diagnostic collector, preserving flushed CSV rows.
        stopped = []
        for process in Path('/proc').iterdir():
            if not process.name.isdigit():
                continue
            try:
                argv = (process/'cmdline').read_bytes().decode().split('\0')
                if ('collect_topk_tree_data.py' in argv and output_csv in argv and
                        str(source) in argv and argv[0] == sys.executable):
                    os.kill(int(process.name), signal.SIGTERM)
                    stopped.append(int(process.name))
            except (OSError, UnicodeError):
                continue
        if stopped:
            print('Stopped original diagnostic collector for incremental resume:', stopped, flush=True)
            time.sleep(1)
    (out/'oracle_implementation.json').write_text(json.dumps(dict(
        implementation='Exact incremental D1 nearest distances on nested candidate prefixes',
        equivalence_tests=7, check_first_resumed_real_block_against_original=True), indent=2)+'\n')
    cmd = [sys.executable, '-u', 'scripts/collect_rho_d1_incremental.py', '-i', str(source),
           '-o', output_csv,
           '--model_dir', old['codec_model_dir'], '--latent_channels', '16',
           '--rate_idx', '3', '--rate_idx', '4', '--rate_idx', '0', '--rate_idx', '1', '--rate_idx', '2',
           '--blk_size', '128', '--scale', '1', '--q_step', '1', '--topk_metric', 'd1',
           '--label_search', 'grid', '--grid_step', '0.1', '--max_topk', '10', '--cuda', '--resume']
    print('Collecting diagnostic oracle labels; R3/R4 first.', flush=True)
    with (out / 'collection.log').open('a') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Thaidancer diagnostic labels complete.', flush=True)


if __name__ == '__main__':
    main()
