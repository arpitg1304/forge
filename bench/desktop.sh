#!/usr/bin/env bash
# Run from the checkout with an activated Python environment.
set -euo pipefail
source_dir=${1:?Pass a local BridgeData V2 LeRobot v3 snapshot}
out=${2:?Pass a new output directory}
stage=${3:-pilot}
[[ -f "$source_dir/meta/info.json" ]] || { echo "Missing LeRobot metadata" >&2; exit 1; }
case "$stage" in pilot|full|synthetic) ;; *) echo "Use pilot, full or synthetic" >&2; exit 2;; esac
mkdir "$out"
git rev-parse HEAD > "$out/revision.txt"
python -V > "$out/python.txt"
python -m pip list --format=json > "$out/packages.json"
cp "$source_dir/meta/info.json" "$out/source.json"
if [[ "$stage" == synthetic ]]; then
  for n in 250000 1000000; do
    python -m bench.run dedup --episodes "$n" --dim 1152 --pairs 500 --seed 42 \
      --answer-key "$out/$n-key.json" > "$out/$n.json"
  done
  exit 0
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/gpu.csv"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
if [[ "$stage" == pilot ]]; then
  python -m bench.run decode "$source_dir" --limit 100 > "$out/decode.json"
  python -m bench.embed_compare "$source_dir" --device cuda > "$out/batching.json"
  for dtype in fp32 fp16 bf16; do
    python -m bench.precision "$source_dir" --device cuda --precision "$dtype" \
      --episodes 100 --hz 1 > "$out/$dtype.json"
    if [[ "$dtype" != fp32 ]]; then
      python -m bench.thresholds "$out/fp32.json" "$out/$dtype.json" > "$out/$dtype-delta.json"
    fi
  done
else
  catdir="$out/catalog"
  /usr/bin/time -v -o "$out/init.time" forge catalog init "$catdir" --json > "$out/init.json"
  /usr/bin/time -v -o "$out/ingest.time" forge ingest "$source_dir" -c "$catdir" --json > "$out/ingest.json"
  /usr/bin/time -v -o "$out/embed.time" forge embed -c "$catdir" --model siglip-so400m --device cuda --sample-hz 1 \
    --image-batch-size 12 --prefetch --json > "$out/embed.json"
  /usr/bin/time -v -o "$out/dedup.time" forge catalog dedup -c "$catdir" --threshold 0.97 --block-size 2048 --json > "$out/dedup.json"
fi
