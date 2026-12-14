# Direct rho codec

`src/vm_rho_model.py` is a separate geometry entry point. The original `src/vm.py`,
`src/geo_coding.py` and `src/topk.py` are unchanged.

Flow: original PLY -> blocks -> codec compress/local decode -> confidence scores ->
M6 features -> learned rho -> K=round(N*rho) -> original geometry bitstream layout.
There is no rho=1 PSNR check, distortion computation, search, uncertainty gate,
drift gate or snap in this path. Invalid numerical features/predictions use fixed
rho=1 and are identified in the per-block prediction CSV, without a search.

The default `--rho_mode hurdle` uses the saved cap classifier followed by the
non-cap log-rho regressor. It uses the bundle's per-rate threshold (or 0.5 for an
older fixed-threshold bundle). `--rho_cap_threshold 0.5` explicitly overrides it.
`--rho_mode regressor` bypasses the classifier and directly takes exp(log-rho).
The non-cap regressor was trained only on non-cap rows, so this second mode is an
ablation, not the trained two-stage routing policy.

Use the LOSO bundle excluding the sequence being evaluated. Example: Soldier
must use `soldier_vox10_0690.joblib`. The model needs no sequence name at inference.
For now this entry point supports the geometry setup used to collect the data:
quantized codec, block=128, scale=1, q_step=1, no pruning, no SR/color/residual.
Codec channel counts are read from the checkpoint; the rho model does not change
the codec weights. Inference uses one CPU worker by default to avoid per-block
thread-pool overhead, without changing tree predictions.

From the repo root, in the existing Python environment:

```bash
export OMP_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
PYTHON_BIN=/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python

"$PYTHON_BIN" src/vm_rho_model.py --cuda compress \
  -i data/ply_all/soldier_vox10_0690.ply -r 2 \
  -o results/rho_direct/R2 \
  --model_dir models/Codec_quantized \
  --rho_model results/topk_block_dataset_v1/step4_rho_guarded/models/soldier_vox10_0690.joblib \
  --keep_intermediate_files

"$PYTHON_BIN" src/vm_rho_model.py --cuda decompress \
  -i results/rho_direct/R2/soldier_vox10_0690/soldier_vox10_0690.geo.gz \
  --model_dir models/Codec_quantized \
  --keep_intermediate_files
```

The existing decoder also reads these streams. For the current
`models/Codec_quantized` checkpoint it needs `--latent_channels 128`:

```bash
"$PYTHON_BIN" src/vm.py --mode geo --cuda --latent_channels 128 decompress \
  -i results/rho_direct/R2/soldier_vox10_0690/soldier_vox10_0690.geo.gz \
  --model_dir models/Codec_quantized --keep_intermediate_files
```

Output under `results/rho_direct/R2/soldier_vox10_0690/`:

- `time_stats.log`: full geometry encode and independent decode stages, using
  the original timing harness. Imports/checkpoint shape inspection before the
  harness are excluded, as are external PSNR evaluation commands.
- `bitstream_stats.log`: actual compressed bytes.
- `soldier_vox10_0690.rho_predictions.csv`: features, raw rho, realized K/N,
  branch, K and feature/inference timings for every block.
- `soldier_vox10_0690.geo.gz`: original-format stream; decoder needs no rho model.
- `soldier_vox10_0690.geo_enc.ply`: local encoder reconstruction.
- `soldier_vox10_0690.geo.gz.geo_dec.ply`: independent decoded reconstruction.

This smoke test alone does not establish PSNR or speed relative to baseline;
run both paths on identical input/rate/checkpoint and evaluate the decoded PLYs.
