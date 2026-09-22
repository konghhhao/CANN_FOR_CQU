#!/usr/bin/env bash
# Correctness matrix for the branches that are hard to cover with case 0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OP_NAME="add_rms_norm_bias_custom"
MODE="${1:---quick}"

if [[ $# -gt 1 || ("${MODE}" != "--quick" && "${MODE}" != "--full" && "${MODE}" != "--stress") ]]; then
    echo "Usage: scripts/cannlab_matrix.sh [--quick|--full|--stress]" >&2
    exit 2
fi

RUNS_ROOT="${CANNLAB_RUNS_ROOT:-${PROJECT_ROOT}/.cannlab-runs}"
RUN_ID="$(date +%Y%m%d-%H%M%S)-matrix"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"
exec > >(tee -a "${RUN_DIR}/console.log") 2>&1

echo "=== Build and canonical smoke test ==="
bash "${SCRIPT_DIR}/cannlab_autotest.sh" --smoke

run_case() {
    local dtype="$1"
    local rows="$2"
    local d="$3"
    echo "=== Matrix case: dtype=${dtype}, rows=${rows}, D=${d} ==="
    (
        cd "${PROJECT_ROOT}/build"
        python3 "${PROJECT_ROOT}/scripts/gen_data.py" \
            --dtype "${dtype}" --rows "${rows}" --d "${d}"
        rm -f input/*.bin
        cp input/case0/* input/
        cp output/golden_case0/* output/
        find output -name '*.bin' ! -name 'golden_*' -delete 2>/dev/null || true
        if ! timeout "${CANNLAB_MATRIX_TIMEOUT:-120}" \
            "./${OP_NAME}" "${rows}" "${d}" 1 "${dtype}"; then
            echo "FAILED TO RUN: dtype=${dtype}, rows=${rows}, D=${d}" >&2
            return 1
        fi
        python3 "${PROJECT_ROOT}/scripts/verify_result.py" 0 "${dtype}"
    )
}

# 39/40/41 checks the vector-core dispatch boundary.  The 128-row cases
# exercise the input-pipeline candidate used by the current optimized kernel.
QUICK_CASES=(
    "fp16 39 2048" "fp16 40 2048" "fp16 41 2048"
    "fp16 39 4096" "fp16 40 4096" "fp16 41 4096"
    "fp16 39 8192" "fp16 40 8192" "fp16 41 8192"
    "bf16 41 2048" "bf16 41 4096" "bf16 41 8192"
    "bf16 128 2048" "bf16 128 4096" "bf16 128 8192"
    "fp32 41 2048" "fp32 41 4096" "fp32 41 8192"
)

# The additional cases approximate the costly hidden-test regimes (large row
# counts and large D) without relying on hidden inputs or changing the kernel.
FULL_CASES=(
    "fp16 128 2048" "fp16 128 4096" "fp16 128 8192"
    "fp16 512 2048" "fp16 512 4096" "fp16 512 8192"
    "fp16 1024 2048" "fp16 1024 4096" "fp16 1024 8192"
    "fp16 4096 2048" "fp16 4096 4096"
    "bf16 512 2048" "bf16 512 4096" "bf16 512 8192"
    "bf16 1024 2048" "bf16 1024 4096" "bf16 1024 8192"
    "fp32 128 2048" "fp32 128 4096" "fp32 128 8192"
    "fp32 1024 2048" "fp32 1024 4096" "fp32 1024 8192"
    "fp16 128 16384" "fp16 128 32768"
    "bf16 128 16384" "bf16 128 32768"
    "fp32 128 16384" "fp32 128 32768"
)

# Large-row cases exercise the amortized parameter path used by the costly
# hidden-test regimes without making the normal quick/full matrices enormous.
STRESS_CASES=(
    "fp16 8192 2048" "fp16 8192 4096" "fp16 8192 8192"
    "bf16 8192 2048" "bf16 8192 4096" "bf16 8192 8192"
    "fp16 24576 4096" "bf16 24576 4096"
)

passed=0
failed=0
FAILED_CASES=()
run_and_record() {
    local spec="$1"
    local dtype rows d
    read -r dtype rows d <<<"${spec}"
    if run_case "${dtype}" "${rows}" "${d}"; then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        FAILED_CASES+=("${spec}")
    fi
}

if [[ "${MODE}" != "--stress" ]]; then
    for spec in "${QUICK_CASES[@]}"; do
        run_and_record "${spec}"
    done
fi

if [[ "${MODE}" == "--full" ]]; then
    for spec in "${FULL_CASES[@]}"; do
        run_and_record "${spec}"
    done
fi

if [[ "${MODE}" == "--stress" ]]; then
    for spec in "${STRESS_CASES[@]}"; do
        run_and_record "${spec}"
    done
fi

echo "=== MATRIX SUMMARY: passed=${passed}, failed=${failed} (${MODE}) ==="
if (( failed > 0 )); then
    printf 'FAILED CASE: %s\n' "${FAILED_CASES[@]}"
    echo "Artifacts: ${RUN_DIR}"
    exit 1
fi
echo "Artifacts: ${RUN_DIR}"
