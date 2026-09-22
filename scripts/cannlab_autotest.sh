#!/usr/bin/env bash
# CANNLab automation entry point for AddRmsNormBias.
# It is intentionally limited to the checked-out project and writes all
# diagnostics below .cannlab-runs, so a failed run is reproducible.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OP_NAME="add_rms_norm_bias_custom"
MODE="smoke"
BENCH_ROWS=""
BENCH_D=""
BENCH_REPEAT="1"
BENCH_DTYPE="fp16"

usage() {
    cat <<'EOF'
Usage: scripts/cannlab_autotest.sh [--check|--build|--smoke|--profile|--all]
       scripts/cannlab_autotest.sh --bench ROWS D [REPEAT [DTYPE]]
       scripts/cannlab_autotest.sh --bench-profile ROWS D [REPEAT [DTYPE]]

  --check    Run the host-side numerical/UB/event-contract checks only.
  --build    Configure and build in .cannlab-build without running the operator.
  --smoke    Run checks and the repository's canonical case-0 build/run/verify flow.
  --profile  Run the smoke flow, then profile the case-0 operator with msprof.
  --all      Alias for --profile.
  --bench    Run a flattened shape (ROWS, D), validate its result.
  --bench-profile
             Run --bench then collect an msprof trace for the same shape.
  DTYPE      fp16 (default), bf16 or fp32.

Environment:
  ASCEND_HOME_PATH       CANN installation (auto-detects the usual CANNLab path).
  NPU_ARCH               Passed to CMake, e.g. dav-2201 (optional).
  CANNLAB_JOBS           Build parallelism; default 4.
  CANNLAB_PROFILE_TIMEOUT  Profiling timeout in seconds; default 120.
  CANNLAB_RUNS_ROOT      Persistent log directory; default <project>/.cannlab-runs.
EOF
}

if [[ $# -eq 1 ]]; then
    case "$1" in
        --check) MODE="check" ;;
        --build) MODE="build" ;;
        --smoke) MODE="smoke" ;;
        --profile|--all) MODE="profile" ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
elif [[ $# -ge 1 ]]; then
    case "$1" in
        --bench|--bench-profile)
            if [[ $# -lt 3 || $# -gt 5 ]]; then
                usage >&2
                exit 2
            fi
            BENCH_ROWS="$2"
            BENCH_D="$3"
            BENCH_REPEAT="${4:-1}"
            BENCH_DTYPE="${5:-fp16}"
            if [[ ! "${BENCH_ROWS}" =~ ^[1-9][0-9]*$ ||
                  ! "${BENCH_D}" =~ ^[1-9][0-9]*$ ||
                  ! "${BENCH_REPEAT}" =~ ^[1-9][0-9]*$ ]]; then
                echo "ERROR: ROWS, D and REPEAT must be positive decimal integers." >&2
                exit 2
            fi
            case "${BENCH_DTYPE}" in
                fp16|bf16|fp32) ;;
                *) echo "ERROR: DTYPE must be fp16, bf16 or fp32." >&2; exit 2 ;;
            esac
            if [[ "$1" == "--bench" ]]; then
                MODE="bench"
            else
                MODE="bench-profile"
            fi
            ;;
        *) usage >&2; exit 2 ;;
    esac
fi

RUNS_ROOT="${CANNLAB_RUNS_ROOT:-${PROJECT_ROOT}/.cannlab-runs}"
RUN_ID="$(date +%Y%m%d-%H%M%S)"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"
exec > >(tee -a "${RUN_DIR}/console.log") 2>&1

die() {
    echo "ERROR: $*" >&2
    exit 1
}

resolve_cann_env() {
    if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
        for candidate in \
            /home/developer/Ascend/cann-9.0.0 \
            /usr/local/Ascend/ascend-toolkit/latest; do
            if [[ -f "${candidate}/set_env.sh" ]]; then
                export ASCEND_HOME_PATH="${candidate}"
                break
            fi
        done
    fi
    [[ -n "${ASCEND_HOME_PATH:-}" && -f "${ASCEND_HOME_PATH}/set_env.sh" ]] || \
        die "Cannot find set_env.sh. Set ASCEND_HOME_PATH to the CANN installation."
    # shellcheck disable=SC1090
    source "${ASCEND_HOME_PATH}/set_env.sh"
}

write_metadata() {
    {
        echo "run_id=${RUN_ID}"
        echo "mode=${MODE}"
        echo "project=${PROJECT_ROOT}"
        echo "started=$(date --iso-8601=seconds)"
        echo "ascend_home=${ASCEND_HOME_PATH:-unset}"
        echo "npu_arch=${NPU_ARCH:-default}"
        echo
        echo "[git]"
        git -C "${PROJECT_ROOT}" rev-parse HEAD 2>&1 || true
        git -C "${PROJECT_ROOT}" status --short 2>&1 || true
        echo
        echo "[tools]"
        bisheng --version 2>&1 || true
        cmake --version 2>&1 || true
        python3 --version 2>&1 || true
        echo
        echo "[npu]"
        npu-smi info 2>&1 || true
    } | tee "${RUN_DIR}/environment.txt"
}

run_contract_checks() {
    echo "=== Static numerical, UB, DMA and event checks ==="
    python3 "${PROJECT_ROOT}/scripts/check_architecture.py"
}

run_build_only() {
    local build_dir="${PROJECT_ROOT}/.cannlab-build"
    local -a cmake_args=( -S "${PROJECT_ROOT}" -B "${build_dir}" )
    if [[ -n "${NPU_ARCH:-}" ]]; then
        cmake_args+=( "-DNPU_ARCH=${NPU_ARCH}" )
    fi
    echo "=== Configure isolated build: ${build_dir} ==="
    cmake "${cmake_args[@]}"
    echo "=== Build ==="
    cmake --build "${build_dir}" --parallel "${CANNLAB_JOBS:-4}"
}

run_canonical_smoke() {
    echo "=== Canonical smoke test (case 0) ==="
    # run.sh is the repository's authoritative build/data/run/verification flow.
    # It recreates only ${PROJECT_ROOT}/build.
    bash "${PROJECT_ROOT}/run.sh"
}

prepare_bench_data() {
    (
        cd "${PROJECT_ROOT}/build"
        python3 "${PROJECT_ROOT}/scripts/gen_data.py" \
            --rows "${BENCH_ROWS}" --d "${BENCH_D}" --dtype "${BENCH_DTYPE}"
        rm -f input/*.bin
        cp input/case0/* input/
        cp output/golden_case0/* output/
        find output -name '*.bin' ! -name 'golden_*' -delete 2>/dev/null || true
    )
}

run_benchmark() {
    echo "=== Benchmark: dtype=${BENCH_DTYPE}, rows=${BENCH_ROWS}, D=${BENCH_D}, repeat=${BENCH_REPEAT} ==="
    prepare_bench_data
    (
        cd "${PROJECT_ROOT}/build"
        timeout "${CANNLAB_PROFILE_TIMEOUT:-120}" \
            "./${OP_NAME}" "${BENCH_ROWS}" "${BENCH_D}" "${BENCH_REPEAT}" "${BENCH_DTYPE}"
        python3 "${PROJECT_ROOT}/scripts/verify_result.py" 0 "${BENCH_DTYPE}"
    )
}

run_profile() {
    local profile_dir="${RUN_DIR}/msprof"
    local timeout_seconds="${CANNLAB_PROFILE_TIMEOUT:-120}"
    command -v msprof >/dev/null 2>&1 || die "msprof is unavailable after sourcing the CANN environment."
    [[ -x "${PROJECT_ROOT}/build/${OP_NAME}" ]] || die "Smoke build did not create ${OP_NAME}."

    echo "=== Profile case 0 with msprof ==="
    echo "Profile output: ${profile_dir}"
    (
        cd "${PROJECT_ROOT}/build"
        # Prevent a previous output tensor from hiding a failed profiled execution.
        find output -name '*.bin' ! -name 'golden_*' -delete 2>/dev/null || true
        timeout "${timeout_seconds}" msprof --output="${profile_dir}" \
            "./${OP_NAME}" "$@"
        python3 "${PROJECT_ROOT}/scripts/verify_result.py" 0 "${BENCH_DTYPE}"
    )
}

resolve_cann_env
write_metadata
echo "Logs: ${RUN_DIR}"

case "${MODE}" in
    check)
        run_contract_checks
        ;;
    build)
        run_contract_checks
        run_build_only
        ;;
    smoke)
        run_contract_checks
        run_canonical_smoke
        ;;
    profile)
        run_contract_checks
        run_canonical_smoke
        run_profile
        ;;
    bench)
        run_contract_checks
        run_canonical_smoke
        run_benchmark
        ;;
    bench-profile)
        run_contract_checks
        run_canonical_smoke
        run_benchmark
        run_profile "${BENCH_ROWS}" "${BENCH_D}" "${BENCH_REPEAT}" "${BENCH_DTYPE}"
        ;;
esac

echo "=== SUCCESS ==="
echo "Artifacts: ${RUN_DIR}"
