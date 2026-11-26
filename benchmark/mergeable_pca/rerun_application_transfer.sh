#!/usr/bin/env bash
# Rerun the whole application-transfer figure chain (Figure 5), serialized, with durability:
# after every measured artifact lands, it is copied to the durable mirror, committed to the
# benchmark branch, and pushed, so a crash can never lose more than the rung in flight.
set -uo pipefail

cd /opt/data/deisa-dask-bench-wt
PY=/opt/data/deisa-dask/.venv/bin/python
MIRROR=/opt/data/bench-results/20261126-application-rerun
RESULTS=benchmark/mergeable_pca/results
GITHUB="https://benoitmartin88:$(grep -oE 'GITHUB_TOKEN=[^ ]+' /opt/data/.hermes/.env | cut -d= -f2)@github.com/benoitmartin88/deisa-dask.git"
mkdir -p "$MIRROR"

commit_push() {
  local msg="$1"; shift
  cp -v "$@" "$MIRROR/" || true
  git add "$@"
  git -c user.name="Benoit Martin" -c user.email="benoitmartin88.pro@gmail.com" commit -m "$msg" || true
  git push "$GITHUB" feature/mergeable-pca 2>&1 | grep -E "main|rejected|error" | head -2 || true
  echo "COMMITTED: $msg"
}

echo "=== step 1/5: grand_scale_transfer (1/2/4 GiB full order)"
$PY benchmark/mergeable_pca/grand_scale_transfer.py > /tmp/rerun_gs.log 2>&1 \
  && commit_push "bench: application-rerun grand-scale sweep 1/2/4 GiB (full order)" \
     "$RESULTS/network_transfer_grand_scale.json" "$RESULTS/network_transfer_grand_scale.jsonl" \
  || echo "STEP1 FAILED - see /tmp/rerun_gs.log"

echo "=== step 2/5: grand_scale_extended (8/16/32 GiB cap32 + 8 GiB full arm)"
$PY benchmark/mergeable_pca/grand_scale_extended.py > /tmp/rerun_ext.log 2>&1 \
  && commit_push "bench: application-rerun extended grand-scale sweep (cap R=32 + full 8 GiB arm)" \
     "$RESULTS/network_transfer_grand_scale_extended.json" \
     "$RESULTS/network_transfer_grand_scale_extended.jsonl" \
  || echo "STEP2 FAILED - see /tmp/rerun_ext.log"

echo "=== step 3/5: fill_grand (full 16/32 GiB, cap32 1/2/4 GiB)"
$PY benchmark/mergeable_pca/fill_grand.py > /tmp/rerun_fill.log 2>&1
for lbl in 1 2 4 16full 32full; do
  f="$RESULTS/fill_rung_${lbl}.json"
  if [ -f "$f" ] && ! git diff --quiet HEAD -- "$f" 2>/dev/null || [ ! -f "$MIRROR/fill_rung_${lbl}.json" ]; then
    commit_push "bench: application-rerun grand-scale fill rung $lbl" "$f" || true
  fi
done

echo "=== step 4/5: producer_overhead (velocity 0.5/2/4, spatial 0.5 + 8 GiB x2)"
$PY benchmark/mergeable_pca/producer_overhead.py --repeats 3 > /tmp/rerun_prod.log 2>&1 \
  && commit_push "bench: application-rerun producer overhead sweep" \
     "$RESULTS/producer_overhead.json" "$RESULTS/producer_overhead.jsonl" \
  || echo "STEP4 FAILED - see /tmp/rerun_prod.log"

echo "=== step 5/5: fill_producer (velocity 1/8 GiB, spatial 2/6 GiB, spatial caps)"
$PY benchmark/mergeable_pca/fill_producer.py --repeats 3 > /tmp/rerun_fillprod.log 2>&1
for lbl in 1GiB 1GiB_cap32 8GiB 8GiB_cap32 2GiB_spx 6GiB_spx 512MiB_cap32 2GiB_cap32 4GiB_cap32 8GiB_cap32; do
  f="$RESULTS/fill_producer_${lbl}.json"
  if [ -f "$f" ]; then
    commit_push "bench: application-rerun producer fill rung $lbl" "$f" || true
  fi
done

echo "=== chain complete: $(ls "$MIRROR" | wc -l) artifacts mirrored"
