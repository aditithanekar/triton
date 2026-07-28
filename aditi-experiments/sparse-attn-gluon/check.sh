#!/usr/bin/env bash
# Three-tier check after a kernel change. Cheapest signal first.
#   Tier 1: VGPR spill count (compiler dump, no meaningful GPU work)
#   Tier 2: correctness (pytest) -- gates everything
#   Tier 3: wall-clock min us (benchmark_timing.py)
#
# Usage:  ./check.sh [label]
#   label -> optional tag written into results.log so you can track what changed.
#
# Appends one row to results.log each run.

set -u
cd "$(dirname "$0")"

KERNEL=dsv4_sparse_attn_gluon_kernel_baseline_v1.py
LABEL="${1:-unlabeled}"
LOG=results.log

echo "=============================================="
echo "  check: $LABEL"
echo "=============================================="

# ---- Tier 1: spill count ----------------------------------------------------
echo "[1/3] compiling + reading VGPR spill count..."
DUMP=$(AMDGCN_ENABLE_DUMP=1 TRITON_ALWAYS_COMPILE=1 python3 -c "
import torch
from dsv4_sparse_attn_gluon_kernel_baseline_v1 import sparse_attn
b, s, h, d, n, topk = 1, 8000, 64, 512, 8000, 512
q = torch.randn(b, s, h, d, dtype=torch.bfloat16, device='cuda')
kv = torch.randn(b, n, d, dtype=torch.bfloat16, device='cuda')
attn_sink = torch.zeros(h, dtype=torch.float32, device='cuda')
topk_idxs = torch.randint(0, n, (b, s, topk), dtype=torch.int32, device='cuda')
sparse_attn(q, kv, attn_sink, topk_idxs, d**-0.5)
" 2>&1)

VGPR=$(echo "$DUMP"   | grep -oE '\.vgpr_count:\s+[0-9]+'       | grep -oE '[0-9]+' | head -1)
SPILL=$(echo "$DUMP"  | grep -oE '\.vgpr_spill_count:\s+[0-9]+' | grep -oE '[0-9]+' | head -1)
AGPR=$(echo "$DUMP"   | grep -oE '\.agpr_count:\s+[0-9]+'       | grep -oE '[0-9]+' | head -1)
VGPR=${VGPR:-ERR}; SPILL=${SPILL:-ERR}; AGPR=${AGPR:-ERR}
echo "      vgpr=$VGPR  agpr=$AGPR  spill=$SPILL"

# ---- Tier 2: correctness ----------------------------------------------------
echo "[2/3] running correctness tests..."
if python3 -m pytest -q "$KERNEL" >/tmp/check_pytest.log 2>&1; then
    TESTS="PASS"
    RESULT=$(grep -oE '[0-9]+ passed' /tmp/check_pytest.log | tail -1)
    echo "      $RESULT"
else
    TESTS="FAIL"
    echo "      TESTS FAILED -- see /tmp/check_pytest.log"
    tail -5 /tmp/check_pytest.log | sed 's/^/      /'
fi

# ---- Tier 3: wall clock -----------------------------------------------------
# Skip timing if correctness is broken -- a fast wrong kernel is noise.
if [ "$TESTS" = "PASS" ]; then
    echo "[3/3] timing (min us)..."
    TIMING=$(python3 benchmark_timing.py 2>&1)
    MIN=$(echo "$TIMING" | grep -oE 'min\s+[0-9.]+' | grep -oE '[0-9.]+' | head -1)
    MIN=${MIN:-ERR}
    echo "      min=$MIN us"
else
    MIN=skipped
    echo "[3/3] timing skipped (tests failed)"
fi

# ---- append to log ----------------------------------------------------------
if [ ! -f "$LOG" ]; then
    printf "%-24s | %-5s | %-5s | %-6s | %-10s | %s\n" \
        "label" "vgpr" "agpr" "spill" "min_us" "tests" > "$LOG"
    printf -- "-------------------------|-------|-------|--------|------------|------\n" >> "$LOG"
fi
printf "%-24s | %-5s | %-5s | %-6s | %-10s | %s\n" \
    "$LABEL" "$VGPR" "$AGPR" "$SPILL" "$MIN" "$TESTS" >> "$LOG"

echo "----------------------------------------------"
echo "appended to $LOG:"
tail -n +1 "$LOG"
