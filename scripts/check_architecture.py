"""CPU contract checks, not an Ascend instruction simulator or benchmark."""
import numpy as np

rng = np.random.default_rng(174203)

def quantize(a, dtype):
    a = np.asarray(a, np.float32)
    if dtype == "fp32":
        return a
    if dtype == "fp16":
        return a.astype(np.float16).astype(np.float32)
    u = a.view(np.uint32)
    return ((u + np.uint32(0x7fff) + ((u >> 16) & 1))
            & np.uint32(0xffff0000)).view(np.float32)

def tree(a):
    a = a.copy()
    while a.shape[-1] > 1:
        if a.shape[-1] % 2:
            a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 1)])
        a = a[..., ::2] + a[..., 1::2]
    return a[..., 0]

def wide_plan(d, element_bytes):
    if element_bytes == 4:
        if d <= 12288:
            return 2048, True, True
        return (4096 if d <= 24576 else 3072), False, True
    return (4096, True, True) if d <= 16384 else (4096, False, True)

def tiny_path(rows, d, dtype):
    one_row_limit = 4096 if rows < 40 else 1024
    return rows <= 40 and d <= one_row_limit and d % 64 == 0

def sums_for_path(y, dtype):
    rows, d = y.shape
    limit = 6144 if dtype == "fp32" else 8192
    if tiny_path(rows, d, dtype):
        red = tree((y*y).reshape(rows, d//64, 64))
        if red.shape[1] <= 64:
            return tree(red)
        return tree(red[:, :64]) + tree(red[:, 64:])
    if dtype != "fp32" and d < 128 and d % 64:
        squared = y*y
        lanes = squared[:, :8].copy()
        col = 8
        while col+7 < d:
            lanes += squared[:, col:col+8]
            col += 8
        value = ((lanes[:,0]+lanes[:,1])+(lanes[:,2]+lanes[:,3])) + (
            (lanes[:,4]+lanes[:,5])+(lanes[:,6]+lanes[:,7]))
        while col < d:
            value += squared[:,col]
            col += 1
        return value
    if d <= limit:
        pitch = (d + 63) // 64 * 64
        padded = np.zeros((rows, pitch), np.float32)
        padded[:, :d] = y
        red = tree((padded * padded).reshape(rows, pitch // 8, 8))
        width = pitch // 8
        if width <= 64:
            return tree(red)
        groups, tail = divmod(width, 64)
        if tail:
            red[:, :tail] += red[:, groups * 64:]
        return tree(tree(red[:, :groups * 64].reshape(rows, groups, 64)))
    partials = np.zeros((rows, 16), np.float32)
    tile_size, _, _ = wide_plan(d, 4 if dtype == "fp32" else 2)
    for tile, col in enumerate(range(0, d, tile_size)):
        n = min(tile_size, d - col)
        padded = np.zeros((rows, (n + 63) // 64 * 64), np.float32)
        padded[:, :n] = y[:, col:col+n] * y[:, col:col+n]
        partials[:, tile] = tree(tree(padded.reshape(rows, -1, 64)))
    return tree(partials)

def main():
    cases = 0
    max_fraction = 0.0
    widths = [64,65,127,192,255,513,576,1000,1023,1024,2047,
              3073,4096,4097,6143,6144,6145,8191,8192,8193,
              12287,12288,12289,16383,16384,16385,24575,24576,24577,32767,32768]
    for dtype in ["fp32", "fp16", "bf16"]:
        limit = 6144 if dtype == "fp32" else 8192
        for d in widths:
            pitch = (d + 63) // 64 * 64
            row_counts = sorted({1, 3, max(1, limit // pitch - 1)}) if d <= limit else [1, 3]
            if d <= limit and d > limit//2 and d % 64 == 0:
                row_counts.append(41)
            for rows in row_counts:
                for eps in [1e-5, 1e-6]:
                    for mode in ["random", "cancel", "tiny", "zero"]:
                        scale = 1e-4 if mode == "tiny" else 1.0
                        x = quantize(rng.uniform(-2, 2, (rows, d))*scale, dtype)
                        r = quantize(rng.uniform(-2, 2, (rows, d))*scale, dtype)
                        if mode == "cancel":
                            r = quantize(-x + rng.uniform(-1e-3, 1e-3, (rows, d)), dtype)
                        elif mode == "zero":
                            r = -x
                        g = quantize(rng.uniform(.8, 1.2, d), dtype)
                        b = quantize(rng.uniform(-.3, .3, d), dtype)
                        y = x + r
                        reference = quantize(y / np.sqrt(
                            np.mean(y*y, axis=1, keepdims=True) + np.float32(eps))*g+b, dtype)
                        if d <= limit and d % 64 == 0:
                            rms = np.sqrt(sums_for_path(y, dtype) *
                                          np.float32(1.0/d) + np.float32(eps))
                            if tiny_path(rows, d, dtype) and d <= 1024:
                                got = quantize(y/rms[:, None]*g+b, dtype)
                            else:
                                got = quantize(y*(np.float32(1.0)/rms[:, None])*g+b, dtype)
                        else:
                            rms = np.sqrt(sums_for_path(y, dtype) /
                                          np.float32(d) + np.float32(eps))
                            got = quantize(y*(np.float32(1.0)/rms[:, None])*g+b, dtype)
                        tol = 1e-4 if dtype == "fp32" else 1e-3
                        fraction = np.mean(~np.isclose(got, reference, rtol=tol, atol=tol))
                        assert fraction <= .001, (dtype,d,rows,eps,mode,fraction)
                        max_fraction = max(max_fraction, float(fraction))
                        cases += 1
    # Exhaust all public widths: GM/UB byte strides and scratch bounds.
    layouts = 0
    max_ub = 0
    for element_bytes in [2,4]:
        limit = 6144 if element_bytes == 4 else 8192
        for d in range(64,32769):
            pitch = (d + 63)//64*64
            if d <= limit:
                rows = limit//pitch
                aligned = (d*element_bytes+31)//32*32
                gap = (pitch*element_bytes-aligned)//32
                assert aligned+gap*32 == pitch*element_bytes
                assert 0 <= aligned-d*element_bytes < 32
                scalars = (rows+7)//8*8
                ub = rows*pitch*(2*element_bytes+16) + rows*pitch//8*4+scalars*40
                assert rows*pitch//64 <= 255 and rows <= 255
            else:
                tile, cache, keep_row = wide_plan(d, element_bytes)
                out_bytes = 32 if element_bytes == 4 else tile*element_bytes
                ub = ((pitch if keep_row else tile)*4 + 4*tile*element_bytes
                      + out_bytes + tile*4 + tile//64*4 + 128*4 + 8*4
                      + (2*pitch*element_bytes if cache else 0))
                assert (d+tile-1)//tile <= 16
                assert tile//64 <= 64
                assert keep_row or element_bytes == 2
            assert ub <= 192*1024, (element_bytes,d,ub)
            if d <= limit and d % 64 == 0:
                tiny_ub = (4*d*element_bytes + 2*d*4 +
                           ((d+63)//64)*4 + 8*4)
                assert tiny_ub <= 192*1024
                if element_bytes == 2 and 2048 <= d <= 8192:
                    batch = 8192//d
                    capacity = batch*d
                    scalars = (batch+7)//8*8
                    # Normal rows retain parameters in source dtype.  Large
                    # row counts pre-expand parameters only through D=4096,
                    # where the additional FP32 copies still fit in UB.
                    for float_params in ([False, True] if d <= 4096 else [False]):
                        pipeline_ub = (4*capacity*element_bytes +
                                       capacity*element_bytes + 2*capacity*4 +
                                       2*d*(4 if float_params else element_bytes) +
                                       capacity//8*4 + scalars*40)
                        assert pipeline_ub <= 192*1024, (d, float_params, pipeline_ub)
                        max_ub = max(max_ub, pipeline_ub)
            max_ub = max(max_ub, ub)
            layouts += 1
    # Model the release/acquire protocol independently of tensor arithmetic.
    for tiles in range(1,105):
        ready = [False,False]
        released = [False,False]
        ready[0] = True
        for tile in range(tiles):
            slot = tile % 2
            assert ready[slot]
            ready[slot] = False
            if tile+1 < tiles:
                other = (tile+1)%2
                if tile:
                    assert released[other]
                    released[other] = False
                assert not ready[other]
                ready[other] = True
            assert not released[slot]
            released[slot] = True
        for slot in range(min(2,tiles)):
            assert released[slot]
            released[slot] = False
        assert not any(ready) and not any(released)
    print(f"Numerical contracts: {cases} PASS; worst mismatch fraction {max_fraction:.8f}")
    print(f"DMA/UB layouts: {layouts} PASS; double-buffer token lifecycles: 104 PASS")
    print(f"Maximum allocated UB: {max_ub} / {192*1024} bytes")
    print("No NPU compilation or timing is performed by this script.")

if __name__ == "__main__":
    main()
