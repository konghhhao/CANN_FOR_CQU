import numpy as np
import os
import sys
import argparse

try:
    from ml_dtypes import bfloat16
except ImportError:
    bfloat16 = None

sys.path.insert(0, os.path.dirname(__file__))
from AddRmsNormBias import impl

parser = argparse.ArgumentParser(
    description="Generate AddRmsNormBias data for the local/CANNLab driver.")
parser.add_argument("--rows", type=int, default=1,
                    help="flattened row count; default: 1")
parser.add_argument("--d", type=int, default=64,
                    help="last-dimension width; default: 64")
parser.add_argument("--seed", type=int, default=42,
                    help="NumPy random seed; default: 42")
parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16",
                    help="tensor dtype; default: fp16")
args = parser.parse_args()
if args.rows <= 0 or args.d <= 0:
    parser.error("--rows and --d must be positive")

rows = args.rows
d = args.d
if args.dtype == "bf16":
    if bfloat16 is None:
        parser.error("--dtype bf16 requires the ml_dtypes package")
    tensor_dtype = bfloat16
elif args.dtype == "fp32":
    tensor_dtype = np.float32
else:
    tensor_dtype = np.float16
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)


# --- Case 0 ---
np.random.seed(args.seed)
os.makedirs("input/case0", exist_ok=True)
x = np.random.uniform(low=-2, high=2, size=(rows, d)).astype(tensor_dtype)
x.tofile("input/case0/x.bin")
residual = np.random.uniform(low=-2, high=2, size=(rows, d)).astype(tensor_dtype)
residual.tofile("input/case0/residual.bin")
gamma = np.random.uniform(low=0.8, high=1.2, size=(d)).astype(tensor_dtype)
gamma.tofile("input/case0/gamma.bin")
bias = np.random.uniform(low=-0.3, high=0.3, size=(d)).astype(tensor_dtype)
bias.tofile("input/case0/bias.bin")

epsilon = 1e-05

os.makedirs("output/golden_case0", exist_ok=True)
golden = impl(x, residual, gamma, bias, epsilon=epsilon)
if golden is not None:
    golden.tofile("output/golden_case0/golden_output.bin")

print(f"Generated {args.dtype.upper()} data: rows={rows}, D={d}, seed={args.seed}.")
