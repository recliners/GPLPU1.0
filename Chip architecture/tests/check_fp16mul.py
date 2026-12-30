"""Run with Python 3 and Icarus Verilog. The IP test checks its inputs only."""
import math
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src/SMC"


def half(bits):
    return struct.unpack(">e", bits.to_bytes(2, "big"))[0]


def single(value):
    return int.from_bytes(struct.pack(">f", value), "big")


def widen(bits):
    value = half(bits)
    if math.isnan(value):
        return ((bits >> 15) << 31) | 0x7fc00000
    return single(value)


def product(a, b, ieee):
    if not ieee:
        # In this mode even the minimum normal is treated as signed zero.
        a = a & 0x8000 if (a & 0x7fff) <= 0x400 else a
        b = b & 0x8000 if (b & 0x7fff) <= 0x400 else b
    value = half(a) * half(b)
    # Concatenated {exception_flags, result} with the project's NaN policy.
    return 0x17fffffff if math.isnan(value) else single(value)


def vectors():
    rng = random.Random(716)
    yield 0, 0, 0, 0
    edges = [0, 1, 2, 0x1ff, 0x200, 0x3ff, 0x400, 0x401, 0x3800, 0x3c00,
             0x3c01, 0x7bff, 0x7c00, 0x7c01, 0x7e00, 0x7fff]
    edges += [x | 0x8000 for x in edges]
    for a in edges:
        for b in edges:
            yield 1, 1, a, b
    # The odd multiplier permutes all 16-bit patterns on the second port.
    for a in range(65536):
        yield 1, 1, a, (a * 40503 + 171) & 0xffff
    for i in range(8192):
        yield int(i % 1024 != 100), int(rng.randrange(4) != 0), rng.getrandbits(16), rng.getrandbits(16)
    for _ in range(4):
        yield 1, 0, 0, 0


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for path in [ROOT / "fp16mul/fp16tofp32_multiplier.v",
                     ROOT / "fptofp/fp16_to_fp32.v",
                     ROOT / "define/fp32_defines.vh", ROOT / "define/global_defines.vh",
                     Path(__file__).with_name("tb_fp16mul.sv")]:
            shutil.copyfile(path, work / path.name)
        with (work / "vectors.txt").open("w", encoding="ascii") as f:
            for count, (reset_n, valid, a, b) in enumerate(vectors(), 1):
                print(reset_n, valid, count % 5, f"{a:x} {b:x}",
                      f"{product(a, b, True):x} {product(a, b, False):x}",
                      f"{widen(a):x} {widen(b):x}", file=f)
        for flags in ([], ["-DUSE_XILINX_FP16MUL"]):
            subprocess.run(["iverilog", "-g2012", "-s", "tb_fp16mul", *flags,
                            f"-DNUM_CASES={count}", "-o", "sim.vvp", "tb_fp16mul.sv",
                            "fp16tofp32_multiplier.v", "fp16_to_fp32.v"], cwd=work, check=True)
            subprocess.run(["vvp", "sim.vvp"], cwd=work, check=True)


if __name__ == "__main__":
    main()
