#!/usr/bin/env bash
# Offline, non-governing CPU restart experiment and synthetic CUDA runtime witnesses.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8
pair() {
    local role=$1 name=$2 gpu=$3
    local flags=()
    if [[ $gpu != cpu ]]; then flags+=(--fixture); export CUDA_VISIBLE_DEVICES=$gpu
    else export CUDA_VISIBLE_DEVICES=""; fi
    "$py" -m tools.role622_restart "$out" "$out/$name" "$role" reference "${flags[@]}" || return 1
    "$py" -m tools.role622_restart "$out" "$out/$name" "$role" resume "${flags[@]}" || return 1
    if [[ $gpu != cpu ]]; then
        "$py" -m tools.role622_cuda_cost "$out/$name/COST.json" || return 1
    fi
}
join() {
    local failed=0 pid
    for pid in "$@"; do wait "$pid" || failed=1; done
    return "$failed"
}
worker() {
    local site=$1
    cd "$root"
    local pids=()
    case "$site" in
        main)
            pair OPEN_BUY OPEN_BUY cpu > "$out/open_buy.log" 2>&1 & pids+=($!)
            pair OPEN_SELL OPEN_SELL cpu > "$out/open_sell.log" 2>&1 & pids+=($!)
            pair CLOSE_BUY cuda_main 0 > "$out/cuda_main.log" 2>&1 & pids+=($!);;
        dual)
            pair CLOSE_BUY CLOSE_BUY cpu > "$out/close_buy.log" 2>&1 & pids+=($!)
            pair CLOSE_BUY cuda_dual0 0 > "$out/cuda_dual0.log" 2>&1 & pids+=($!)
            pair CLOSE_SELL cuda_dual1 1 > "$out/cuda_dual1.log" 2>&1 & pids+=($!);;
        single)
            pair CLOSE_SELL CLOSE_SELL cpu > "$out/close_sell.log" 2>&1 & pids+=($!);;
        retry-close-buy)
            pair CLOSE_BUY CLOSE_BUY cpu > "$out/close_buy.log" 2>&1 & pids+=($!);;
        *) return 2;;
    esac
    join "${pids[@]}"
}
if [[ ${1:-} == worker ]]; then out=$3; worker "$2"; exit; fi
src=$(realpath "${1:?620 directory}")
out=$(mktemp -d /var/tmp/role622.XXXXXX)
echo "Output: $out"
cd "$root"
cp "$src/H4.npz" "$out/"
git archive HEAD app agent_plugins env_plugins tools docs/work_plan/620_h4_inputs | gzip -1 > "$out/code.tar.gz"
remote() {
    local host=$1 site=$2
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "mkdir -m700 $out && mkdir $out/src" || return 1
    rsync -a "$out/code.tar.gz" "$out/H4.npz" "$host:$out/" || return 1
    rsync -a --include='/CACHE.json' --include='/market.npz' --include='/labels-202[0-3]-*/' --include='rows.npz' --exclude='*' /var/tmp/role404/ "$host:$out/label_cache/" || return 1
    ssh "$host" "tar -xzf $out/code.tar.gz -C $out/src" || return 1
    rsync -a tools/role622_restart.py tools/role622_cuda_cost.py tools/run_role622_distributed.sh "$host:$out/src/tools/" || return 1
    local rc=0
    ssh "$host" "bash $out/src/tools/run_role622_distributed.sh worker $site $out" || rc=1
    rsync -a --exclude='/H4.npz' --include='/*.log' --include='/CLOSE_*/' --include='/cuda_*/' --include='*.json' --include='*.npz' --exclude='*' "$host:$out/" "$out/" || rc=1
    return "$rc"
}
remote "${DUAL_HOST:?dual GPU host}" dual > "$out/dual.log" 2>&1 & dual=$!
remote "${CPU_HOST:?CPU host}" single > "$out/single.log" 2>&1 & single=$!
worker main & main=$!
join "$main" "$dual" "$single"
CUDA_VISIBLE_DEVICES="" "$py" -m tools.role622_ledger "$out"
