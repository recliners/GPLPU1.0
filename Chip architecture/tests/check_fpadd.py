"""Packed FPADD regression. Run with Python 3 and Icarus Verilog."""
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SMC_ID = 3
TAG32 = 0x13579bdf
TAG16 = 0x2468


def add(a, b, width, mode, legacy):
    """Add in integer units of the smallest subnormal, then round once."""
    f = 23 if width == 32 else 10
    unit = 1 << f
    sign = 1 << (width - 1)
    inf = sign - unit
    x, y = a % sign, b % sign
    if max(x, y) > inf or (x == y == inf and a != b):
        if not legacy:
            return sign-1, 1
        source = a if x > inf or x == y == inf else b
        quiet = unit // 2
        snan = (x > inf and not (x & quiet)) or (y > inf and not (y & quiet))
        return ((source & sign) | inf | (0 if snan else quiet) |
                max(1, source % quiet)), 1
    if max(x, y) == inf:
        return (a if x == inf else b), 0

    def exact(bits):
        exp, mantissa = divmod(bits % sign, unit)
        if exp:
            mantissa = (mantissa + unit) << (exp-1)
        elif legacy:
            return 0
        return -mantissa if bits & sign else mantissa

    total = exact(a) + exact(b)
    if total == 0:
        return 0, 0
    negative = total < 0
    prefix = sign if negative else 0
    if legacy and abs(total) < unit:
        return prefix, 0x18
    if legacy:
        mode = 0
    drop = max(0, abs(total).bit_length()-f-1)
    step = 1 << drop
    q, r = divmod(abs(total), step)
    if mode == 0:
        up = 2*r > step or (2*r == step and q % 2 == 1)
    elif mode == 4:
        up = 2*r >= step
    else:
        up = r != 0 and mode == (2 if negative else 3)
    bits = drop*unit + q + int(up)
    if bits >= inf:
        saturate = mode == 1 or mode == (3 if negative else 2)
        return prefix | (inf - int(saturate)), 0x14
    return prefix | bits, 0x10 if r else 0


def compare(a, b, width):
    sign = 1 << (width-1)
    unit = 1 << (23 if width == 32 else 10)
    x, y = a % sign, b % sign
    if max(x, y) > sign-unit:
        return 1
    if a == b:
        return 2
    if width == 32 and (0 < x < unit or 0 < y < unit):
        return 4
    return 1 if (-x if a & sign else x) < (-y if b & sign else y) else 4


def model(ctrl, a, b, mode, status):
    if (ctrl & 6) not in (0, 6):
        return 0, 0, 0, status
    width = 32 if ctrl & 2 else 16
    mask = (1 << width)-1
    data = legacy_data = tagged = 0
    for offset in range(0, 128, width):
        x, y = (a >> offset) & mask, (b >> offset) & mask
        if ctrl & 8:
            status = (status & ~(7 << offset)) | (compare(x, y, width) << offset)
        if ctrl & 16:
            y ^= 1 << (width-1)
        tagged |= (x ^ y ^ (TAG32 if width == 32 else TAG16)) << offset
        for legacy in (False, True):
            bits, flags = add(x, y, width, mode, legacy and width == 32)
            packed = (bits << offset) | (flags << (128 + 5*(offset//width)))
            if legacy:
                legacy_data |= packed
            else:
                data |= packed
    return data, legacy_data, tagged, status


def pack(values, width):
    return sum(x << (i*width) for i, x in enumerate(values))


def vectors():
    rng = random.Random(927)
    yield 0, 0, 0, 0, 0
    base = (SMC_ID << 5) | 1
    yield 1, base | 6, 0x3f800000, 0x33000000, 3
    yield 1, 0, 0, 0, 0
    yield 1, 0, 0, 0, 0
    yield 1, base | 6, 0x7f800000, 0x40000000, 0
    for width, unit, one, inf in [(16, 0x400, 0x3c00, 0x7c00),
                                  (32, 0x800000, 0x3f800000, 0x7f800000)]:
        ctrl = base | (6 if width == 32 else 0)
        sign = 1 << (width-1)
        half_ulp = 0x33800000 if width == 32 else 0x1000
        edges = [0, 1, unit-1, unit, unit+1, half_ulp-1, half_ulp, half_ulp+1,
                 one-1, one, one+1, one+unit, inf-1, inf, inf+1, sign-1]
        edges += [x | sign for x in edges]
        lanes = 128 // width
        for a in edges:
            for j in range(0, len(edges), lanes):
                for op in (8, 24):
                    for mode in range(5):
                        yield 1, ctrl | op, pack([a]*lanes, width), pack(edges[j:j+lanes], width), mode
    for i in range(0, 65536, 8):
        a = range(i, i+8)
        b = [(x*40503+171) & 0xffff for x in a]
        yield 1, base | (i & 24), pack(a, 16), pack(b, 16), (i//8) % 5
    for i in range(12000):
        ctrl = rng.getrandbits(10) if i%4 == 0 else base | (6 if i%2 else 0) | (i & 24)
        a, b = rng.getrandbits(128), rng.getrandbits(128)
        if i%7 == 0:
            b = a ^ (rng.getrandbits(12) * 0x1000000010000000100000001)
        yield int(i%2048 != 17), ctrl, a, b, rng.randrange(5)
    for _ in range(4):
        yield 1, 0, 0, 0, 0


def generate(work):
    with (work / "vectors.txt").open("w", encoding="ascii") as stream:
        status = 0
        for count, (rst, ctrl, a, b, mode) in enumerate(vectors(), 1):
            if not rst:
                status = 0
            valid = rst and ctrl & 1 and ctrl >> 5 >= SMC_ID
            data, legacy, tag, status = model(ctrl if valid else 0, a, b, mode, status)
            print(rst, f"{ctrl:x} {a:x} {b:x}", mode, f"{data:x} {legacy:x} {tag:x} {status:x}", file=stream)
    return count


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        count = generate(work)
        rtl = sorted((SRC / "SMC/fpadd").glob("*.v"))
        for path in [*rtl, SRC / "SMC/define/fp32_defines.vh", SRC / "SMC/define/global_defines.vh",
                     SRC / "SMI/smi_iq_cru_widths.vh", Path(__file__).with_name("tb_fpadd.sv"), SRC / "SMC/RtoVR/RtoVR.v",
                     Path(__file__).with_name("tb_rtovr_fpadd.sv")]:
            shutil.copyfile(path, work / path.name)
        for top, flags in (("tb_fpadd", []), ("tb_fpadd", ["-DUSE_XILINX_FPADD"]),
                           ("tb_rtovr_fpadd", []), ("tb_rtovr_fpadd", ["-DUSE_RTOVR_SPARSE_MASK"])):
            extra = ["RtoVR.v"] if top == "tb_rtovr_fpadd" else []
            subprocess.run(["iverilog", "-g2012", "-s", top, f"-DNUM_CASES={count}",
                            *flags, "-o", "sim.vvp", *(p.name for p in rtl), *extra, top + ".sv"],
                           cwd=work, check=True)
            subprocess.run(["vvp", "sim.vvp"], cwd=work, check=True)


if __name__ == "__main__":
    main()
