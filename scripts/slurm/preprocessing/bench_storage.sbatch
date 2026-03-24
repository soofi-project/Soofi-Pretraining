#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --mem=4G
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/storage_bench_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/storage_bench_%j.err
##SBATCH --nodelist=node[01-05].soofi.otc

set -euo pipefail

echo "START TIME: $(date)"
echo "Host: $(hostname)"
df -hT /data /obs || true

# Allow overrides:
#   sbatch --export=ALL,SIZE_SEQ=100G,SIZE_RAND=40G bench_storage.sbatch
: "${SIZE_SEQ:=10G}"
: "${SIZE_RAND:=5G}"

OUTDIR="/home/richard.rutmann/logs/soofi_preprocessing/fio_${SLURM_JOB_ID}"
mkdir -p "$OUTDIR"

# Choose fio runner:
#  1) user-local fio (works on all nodes)
#  2) host fio (if present)
if [[ -x "/home/richard.rutmann/.local/bin/fio" ]]; then
  FIO=(/home/richard.rutmann/.local/bin/fio)
elif command -v fio >/dev/null 2>&1; then
  FIO=(fio)
else
  echo "ERROR: fio not found on this node. Build it to /home/richard.rutmann/.local/bin/fio." >&2
  exit 2
fi

echo "Using fio: ${FIO[*]}"
echo $SIZE_SEQ $SIZE_RAND
"${FIO[@]}" --version || true

run_fio () {
  local target="$1"   # /data or /obs
  local tag="$2"      # data or obs

  "${FIO[@]}" --name="seqwrite_${tag}" --directory="$target" --filename=fio_bench.dat \
    --rw=write --bs=1M --iodepth=32 --numjobs=4 \
    --size="$SIZE_SEQ" --direct=1 --ioengine=libaio \
    --group_reporting --output-format=json \
    --output="${OUTDIR}/seqwrite_${tag}.json"

  "${FIO[@]}" --name="seqread_${tag}" --directory="$target" --filename=fio_bench.dat \
    --rw=read --bs=1M --iodepth=32 --numjobs=4 \
    --size="$SIZE_SEQ" --direct=1 --ioengine=libaio \
    --group_reporting --output-format=json \
    --output="${OUTDIR}/seqread_${tag}.json"

  "${FIO[@]}" --name="randwrite_${tag}" --directory="$target" --filename=fio_bench.dat \
    --rw=randwrite --bs=4k --iodepth=64 --numjobs=8 \
    --size="$SIZE_RAND" --direct=1 --ioengine=libaio --randrepeat=0 \
    --group_reporting --output-format=json \
    --output="${OUTDIR}/randwrite_${tag}.json"

  rm -f "${target}/fio_bench.dat" || true
}

run_fio /obs/preprocessing obs
run_fio /data data

echo "END TIME: $(date)"