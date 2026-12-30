"""Compare both tree normalizers with their pre-optimization RTL using Icarus."""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "c9784b63f6f406f14ee046814da06252c974e482"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for header in ("global_defines.vh", "fp32_defines.vh"):
            shutil.copyfile(ROOT / "src/SMC/define" / header, work / header)
        shutil.copyfile(Path(__file__).with_name("tb_fp32_normalizers.sv"), work / "tb.sv")
        for n in (5, 8):
            path = f"src/SMC/fp32addtree{n}to1/fp32_normalizer_rounder_{n}to1.v"
            old = subprocess.check_output(["git", "show", f"{BASE}:./{path}"], cwd=ROOT)
            (work / f"old{n}.v").write_bytes(
                old.replace(b"module fp32_normalizer_rounder_", b"module gold_", 1))
            shutil.copyfile(ROOT / path, work / f"final{n}.v")
        subprocess.run(["iverilog", "-g2012", "-s", "tb", "-o", "sim.vvp", "tb.sv",
                        "old5.v", "old8.v", "final5.v", "final8.v"], cwd=work, check=True)
        subprocess.run(["vvp", "sim.vvp"], cwd=work, check=True)


if __name__ == "__main__":
    main()
