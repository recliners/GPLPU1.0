"""Check packed integer conversions against Python's IEEE binary16/binary32."""
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMC_ID = 3


def to_bits(value, width):
    if width == 16 and abs(value) >= 65520:
        return 0xFC00 if value < 0 else 0x7C00
    return int.from_bytes(struct.pack(">e" if width == 16 else ">f", value), "big")


def model(ctrl, data, old):
    if not (ctrl & 1) or (ctrl >> 6) < SMC_ID:
        return old
    src = 32 if ctrl & 2 else 16
    dst = 32 if ctrl & 4 else 16
    result = old
    for lane in range(128 // max(src, dst)):
        src_off = lane * max(src, dst) + (16 if src < dst and ctrl & 16 else 0)
        dst_off = lane * max(src, dst) + (16 if src > dst and ctrl & 32 else 0)
        value = (data >> src_off) & ((1 << src) - 1)
        if ctrl & 8 and value >= (1 << (src - 1)):
            value -= 1 << src
        mask = ((1 << dst) - 1) << dst_off
        result = (result & ~mask) | (to_bits(value, dst) << dst_off)
    return result


def vectors():
    rng = random.Random(104)
    for signed in (0, 8):
        valid = (SMC_ID << 6) | signed | 1
        # All 16-bit encodings in both formats, including each source half.
        for start in range(0, 65536, 8):
            word = sum((start + i) << (16*i) for i in range(8))
            yield valid, word
            yield valid | 4, word
            yield valid | 4 | 16, word
        # Halfway cases, overflow, negative counterparts, and INT_MIN.
        for n in (0, 1, 2049, 2051, 65504, 65519, 65520, 65535, 65536,
                  2**24+1, 2**24+3, 2**31-1, 2**31, 2**32-1):
            word = sum((v & 0xffffffff) << (32*i)
                       for i, v in enumerate((n, -n, n-1, n+1)))
            for flags in (2, 34, 6):
                yield valid | flags, word
    # Change mode and SMC mask each cycle, with invalid and held lanes.
    for _ in range(8192):
        yield rng.getrandbits(9), rng.getrandbits(128)


TB = """
`timescale 1ns/1ps
module tb_inttofp;
    reg clk=0, rst_n=0;
    reg [10:0] ctrl;
    reg [127:0] data, expected;
    wire [10:0] forwarded;
    wire [127:0] result;
    inttofp #(.SMC_ID(3)) dut (
        .i_clk(clk), .i_rst_n(rst_n), .i_dvr_inttofp_s(data),
        .i_cru_inttofp(ctrl), .o_dr_inttofp_d(result), .o_cru_inttofp_o(forwarded)
    );
    always #5 clk=~clk;
    integer fd, n;
    initial begin
        fd=$fopen("vectors.txt","r");
        if(!fd) $fatal(1,"missing reference vectors");
        @(negedge clk);
        if({forwarded,result}!==139'd0) $fatal(1,"reset mismatch");
        rst_n=1;
        for(n=0; n<NUM_CASES; n=n+1) begin
            if ($fscanf(fd,"%h %h %h",ctrl,data,expected)!=3)
                $fatal(1,"missing vector %0d",n);
            @(negedge clk);
            if(result!==expected || forwarded!==ctrl)
                $fatal(1,"case %0d ctrl=%h got=%h expected=%h",n,ctrl,result,expected);
        end
        $display("PASS %0d packed conversions and CRU forwarding checks", n);
        $finish;
    end
endmodule
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        old = 0
        with (work / "vectors.txt").open("w", encoding="ascii") as stream:
            for count, (ctrl, data) in enumerate(vectors(), 1):
                old = model(ctrl, data, old)
                print(f"{ctrl:x} {data:032x} {old:032x}", file=stream)
        (work / "tb.sv").write_text(TB.replace("NUM_CASES", str(count)), encoding="ascii")
        files = sorted((ROOT / "src/SMC/inttofp").glob("*.v"))
        # Keep simulator arguments short and independent of space-containing paths.
        for path in [*files, ROOT / "src/SMI/smi_iq_cru_widths.vh"]:
            shutil.copyfile(path, work / path.name)
        subprocess.run(["iverilog", "-g2012", "-s", "tb_inttofp", "-o", "sim.vvp",
                        "tb.sv", *(p.name for p in files)], cwd=work, check=True)
        subprocess.run(["vvp", "sim.vvp"], cwd=work, check=True)


if __name__ == "__main__":
    main()
