import numpy as np
import sys
import os

try:
    from ml_dtypes import bfloat16
except ImportError:
    bfloat16 = None

DTYPE_SPECS = {
    "fp16": (np.float16, 0.001, 0.001, 0.001),
    "fp32": (np.float32, 0.0001, 0.0001, 0.0001),
}
if bfloat16 is not None:
    DTYPE_SPECS["bf16"] = (bfloat16, 0.001, 0.001, 0.001)

def verify_result(output_path, golden_path, dtype, rtol, atol, tol=0.0):
    output = np.fromfile(output_path, dtype=dtype)
    golden = np.fromfile(golden_path, dtype=dtype)
    total_size = golden.size

    if output.size != golden.size:
        if output.size < golden.size:
            golden = golden[:output.size]
            print(f"WARNING: output {output.size} < golden {total_size} elements, truncated golden to match")
        else:
            print(f"FAILED: output has {output.size} elements, golden has {total_size} — size mismatch")
            return False

    missing = total_size - output.size

    is_bf16 = bfloat16 is not None and dtype == bfloat16
    if not is_bf16 and (np.issubdtype(dtype, np.integer) or
                        np.issubdtype(dtype, np.bool_)):
        if missing == 0 and np.array_equal(output, golden):
            print(f"PASSED: {os.path.basename(output_path)} vs {os.path.basename(golden_path)}")
            return True
        else:
            diff = np.abs(output.astype(np.int64) - golden.astype(np.int64))
            errors = np.sum(output != golden) + missing
            error_rate = errors / total_size if total_size > 0 else 0.0
            if error_rate <= tol:
                print(f"PASSED (tol={tol}): {os.path.basename(output_path)} vs {os.path.basename(golden_path)}")
                print(f"  Mismatched: {errors}/{total_size} ({error_rate*100:.2f}%)")
                return True
            print(f"FAILED: {os.path.basename(output_path)} vs {os.path.basename(golden_path)}")
            print(f"  Mismatched: {errors}/{total_size} ({error_rate*100:.2f}%), tol={tol}")
            print(f"  Max diff: {np.max(diff) if diff.size > 0 else 0.0}")
            return False

    cmp_output = output.astype(np.float32) if is_bf16 else output
    cmp_golden = golden.astype(np.float32) if is_bf16 else golden
    isclose = np.isclose(cmp_output, cmp_golden, rtol=rtol, atol=atol, equal_nan=True)
    errors = np.sum(~isclose) + missing
    error_rate = errors / total_size if total_size > 0 else 0.0
    diff = np.abs(cmp_output - cmp_golden)
    if error_rate <= tol:
        print(f"PASSED: {os.path.basename(output_path)} vs {os.path.basename(golden_path)}")
        if errors > 0:
            print(f"  Mismatched: {errors}/{total_size} ({error_rate*100:.2f}%), tol={tol}")
        print(f"  Max diff: {np.max(diff) if diff.size > 0 else 0.0}")
        return True
    else:
        print(f"FAILED: {os.path.basename(output_path)} vs {os.path.basename(golden_path)}")
        print(f"  Mismatched: {errors}/{total_size} ({error_rate*100:.2f}%), tol={tol}")
        print(f"  Max diff: {np.max(diff) if diff.size > 0 else 0.0}")
        return False

if __name__ == "__main__":
    try:
        case_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    except ValueError:
        print(f"Invalid case_id: {sys.argv[1] if len(sys.argv) > 1 else '(none)'}")
        sys.exit(1)
    if case_id != 0:
        print(f"Unknown case_id {case_id}. Available: [0]")
        sys.exit(1)

    dtype_name = sys.argv[2].lower() if len(sys.argv) > 2 else "fp16"
    if dtype_name == "bf16" and bfloat16 is None:
        print("ERROR: bf16 verification requires the ml_dtypes package")
        sys.exit(1)
    if dtype_name not in DTYPE_SPECS:
        print(f"Invalid dtype '{dtype_name}'. Available: fp16, bf16, fp32")
        sys.exit(1)

    output_dir = "output"
    all_pass = True
    dtype, rtol, atol, tol = DTYPE_SPECS[dtype_name]
    specs = [("output", dtype, rtol, atol, tol)]
    if not specs:
        print(f"Case {case_id}: No outputs to verify (all optional) — PASS")
        sys.exit(0)
    for name, dtype, rtol, atol, tol in specs:
        output_path = os.path.join(output_dir, name + ".bin")
        golden_path = os.path.join(output_dir, "golden_" + name + ".bin")
        if not os.path.exists(output_path):
            print(f"FAILED: output {name}.bin not found")
            all_pass = False
            continue
        if not os.path.exists(golden_path):
            print(f"FAILED: golden_{name}.bin not found")
            all_pass = False
            continue
        if not verify_result(output_path, golden_path, dtype, rtol, atol, tol):
            all_pass = False
    sys.exit(0 if all_pass else 1)
