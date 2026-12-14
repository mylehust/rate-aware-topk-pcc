#!/usr/bin/env bash
set -u

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

MODEL_DIR="${MODEL_DIR:-models/ES12_Codec/Lats+Hyper_16_quantized/}"
DATA_DIR="${DATA_DIR:-data/ply_all}"
OUT_ROOT="${OUT_ROOT:-results/adaptive_c2f_LatsHyper16_gpu_v1}"
SUMMARY="$OUT_ROOT/summary.csv"

mkdir -p "$OUT_ROOT"

if [ ! -f "$SUMMARY" ]; then
  echo "dataset,rate,lambda,compress_status,decompress_status,geometry_bytes,total_bytes,encoding_geometry_sec,encoding_total_sec,decoding_geometry_sec,decoding_total_sec,time_log,bitstream_log,stream_file,decoded_file" > "$SUMMARY"
fi

is_done() {
  local name="$1"
  local r="$2"
  local decoded="$3"

  [ -f "$decoded" ] || return 1

  awk -F, -v dataset="$name" -v rate="$r" '
    $1 == dataset && $2 == rate && $4 == "0" && $5 == "0" { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "$SUMMARY"
}

for input in "$DATA_DIR"/*.ply; do
  name=$(basename "$input" .ply)

  for r in 0 1 2 3 4; do
    case "$r" in
      0) lambda="0.05" ;;
      1) lambda="0.025" ;;
      2) lambda="0.01" ;;
      3) lambda="0.005" ;;
      4) lambda="0.0025" ;;
    esac

    out_dir="$OUT_ROOT/R${r}"
    run_dir="$out_dir/$name"
    stream="$run_dir/$name.geo.gz"
    decoded="$stream.geo_dec.ply"
    time_log="$run_dir/time_stats.log"
    bitstream_log="$run_dir/bitstream_stats.log"

    if is_done "$name" "$r" "$decoded"; then
      echo "===== SKIP $name R$r already done ====="
      continue
    fi

    echo "===== RESUME COMPRESS $name R$r lambda=$lambda ====="

    python src/vm.py --mode geo --cuda --latent_channels 16 \
      compress \
      --use_adaptive_topk \
      -i "$input" \
      -r "$r" \
      -o "$out_dir" \
      --model_dir "$MODEL_DIR" \
      --blk_size 128 \
      --scale 1 \
      --topk_metric d1 \
      --keep_intermediate_files

    compress_status=$?

    echo "===== RESUME DECOMPRESS $name R$r lambda=$lambda ====="

    if [ "$compress_status" -eq 0 ] && [ -f "$stream" ]; then
      python src/vm.py --mode geo --cuda --latent_channels 16 \
        decompress \
        -i "$stream" \
        --model_dir "$MODEL_DIR" \
        --keep_intermediate_files

      decompress_status=$?
    else
      decompress_status=999
    fi

    geometry_bytes=""
    total_bytes=""
    encoding_geometry_sec=""
    encoding_total_sec=""
    decoding_geometry_sec=""
    decoding_total_sec=""

    if [ -f "$bitstream_log" ]; then
      geometry_bytes=$(grep "Geometry:" "$bitstream_log" | head -n 1 | awk "{print \$2}")
      total_bytes=$(grep "Total:" "$bitstream_log" | head -n 1 | awk "{print \$2}")
    fi

    if [ -f "$time_log" ]; then
      encoding_geometry_sec=$(grep "Geometry:" "$time_log" | sed -n "1p" | awk "{print \$2}")
      encoding_total_sec=$(grep "Total:" "$time_log" | sed -n "1p" | awk "{print \$2}")
      decoding_geometry_sec=$(grep "Geometry:" "$time_log" | sed -n "2p" | awk "{print \$2}")
      decoding_total_sec=$(grep "Total:" "$time_log" | sed -n "2p" | awk "{print \$2}")
    fi

    echo "$name,$r,$lambda,$compress_status,$decompress_status,$geometry_bytes,$total_bytes,$encoding_geometry_sec,$encoding_total_sec,$decoding_geometry_sec,$decoding_total_sec,$time_log,$bitstream_log,$stream,$decoded" >> "$SUMMARY"
  done
done
