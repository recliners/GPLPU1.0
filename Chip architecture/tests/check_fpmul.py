"""Native FPMUL regression. Use exact integer products, including subnormals."""
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SMC_ID = 3


def multiply(a, b, width, mode, ieee=True):
    """Return result bits and GPLPU flags. Tininess is tested after rounding."""
    f = 23 if width == 32 else 10
    bias = 127 if width == 32 else 15
    unit = 1 << f
    inf = (2*bias + 1) * unit
    sign_bit = 1 << (width - 1)
    sign = (a ^ b) & sign_bit
    a &= sign_bit - 1
    b &= sign_bit - 1
    if not ieee:
        a = 0 if a <= unit else a
        b = 0 if b <= unit else b
    if max(a, b) > inf or (max(a, b) == inf and min(a, b) == 0):
        return sign_bit - 1, 1
    if max(a, b) == inf:
        return sign | inf, 0
    if min(a, b) == 0:
        return sign, 0

    # Exact value is integer * 2**power. Choose the output ULP, then
    # round the quotient using the entire remainder, without host floats.
    ea, ma = divmod(a, unit)
    eb, mb = divmod(b, unit)
    integer = (ma + (unit if ea else 0)) * (mb + (unit if eb else 0))
    power = max(1, ea) + max(1, eb) - 2*(bias + f)
    exponent = max(1-bias, integer.bit_length()-1 + power)
    drop = exponent - f - power
    divisor = 1 << max(0, drop)
    q, r = divmod(integer << max(0, -drop), divisor)
    if mode == 0:
        up = 2*r > divisor or (2*r == divisor and q % 2 == 1)
    elif mode == 4:
        up = 2*r >= divisor
    else:
        up = r != 0 and mode == (2 if sign else 3)
    bits = (exponent + bias - 1)*unit + q + int(up)
    if bits >= inf:
        to_max = mode == 1 or mode == (3 if sign else 2)
        return sign | (inf - int(to_max)), 0x14
    flags = (0x18 if bits < unit else 0x10) if r else 0
    if not ieee and width == 32 and bits < unit:
        bits = 0
    return sign | bits, flags


def reference(ctrl, a, b, mode, ieee):
    if (ctrl & 6) not in (0, 6):
        return 0, 0
    width = 32 if ctrl & 2 else 16
    mask = (1 << width) - 1
    data = flags = 0
    for offset in range(0, 128, width):
        out, exc = multiply((a >> offset) & mask, (b >> offset) & mask, width, mode, ieee)
        data |= out << offset
        flags |= exc << (5 * (offset // 32))
    return data, flags


def pack(values, width):
    return sum(val << (i*width) for i, val in enumerate(values))


def vectors():
    rng = random.Random(503)
    yield 0, 0, 0, 0, 0
    fp32 = (SMC_ID << 3) | 7
    # RUP followed by an idle RNE, subnormal promotion, infinity times two.
    for a, b, mode in [(0x3f800001, 0x3f800001, 3), (0x00800000, 0x3f7fffff, 0),
                       (0x7f800000, 0x40000000, 0)]:
        yield 1, fp32, a, b, mode
        yield 1, 0, 0, 0, 0
    for width, unit, one, inf in [(16, 0x400, 0x3c00, 0x7c00),
                                  (32, 0x800000, 0x3f800000, 0x7f800000)]:
        sign = 1 << (width-1)
        ctrl = fp32 if width == 32 else fp32-6
        edges = [0, 1, 2, unit-1, unit, unit+1, one-unit, one-1, one, one+1,
                 one+unit//2, one+unit, inf-1, inf, inf+1, sign-1]
        edges += [x | sign for x in edges]
        lanes = 128 // width
        for a in edges:
            for j in range(0, len(edges), lanes):
                for mode in range(5):
                    yield 1, ctrl, pack([a]*lanes, width), pack(edges[j:j+lanes], width), mode
    # All half encodings on each port, eight pairs per cycle.
    for i in range(0, 65536, 8):
        a = range(i, i+8)
        b = [(x*40503+171) & 0xffff for x in a]
        yield 1, fp32-6, pack(a, 16), pack(b, 16), (i//8) % 5
    for i in range(12000):
        ctrl = rng.choice([fp32, fp32-6, rng.getrandbits(8)]) if i%4 < 2 else (fp32 if i%2 else fp32-6)
        yield int(i%2048 != 27), ctrl, rng.getrandbits(128), rng.getrandbits(128), rng.randrange(5)
    for _ in range(5):
        yield 1, 0, 0, 0, 0


def generate(work):
    with (work / "vectors.txt").open("w", encoding="ascii") as stream:
        for count, (rst, ctrl, a, b, mode) in enumerate(vectors(), 1):
            expected = []
            for ieee in (True, False):
                data, flags = reference(ctrl, a, b, mode, ieee)
                expected.append(f"{flags:05x}{data:032x}")
            print(rst, f"{ctrl:x} {a:x} {b:x}", mode, *expected, file=stream)
    return count


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        count = generate(work)
        paths = [SRC / "SMC/fpmul/fpmul.v", SRC / "SMI/smi_iq_cru_widths.vh",
                 SRC / "SMC/define/fp32_defines.vh", SRC / "SMC/define/global_defines.vh",
                 Path(__file__).with_name("tb_fpmul_ip.sv"),
                 Path(__file__).with_name("tb_fpmul.sv")]
        for path in paths:
            shutil.copyfile(path, work / path.name)
        for top, flags in (("tb_fpmul", [f"-DNUM_CASES={count}"]),
                           ("tb_fpmul_ip", ["-DUSE_XILINX_FPMUL"])):
            subprocess.run(["iverilog", "-g2012", "-s", top, *flags, "-o", "sim.vvp",
                            "fpmul.v", top + ".sv"], cwd=work, check=True)
            subprocess.run(["vvp", "sim.vvp"], cwd=work, check=True)


if __name__ == "__main__":
    main()
