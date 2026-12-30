# SMC arithmetic and user register regression

Run from `Chip architecture` with Python 3, Git, Icarus Verilog and vvp on PATH.

```sh
python tests/check_fp16mul.py
python tests/check_fp32_normalizers.py
iverilog -g2012 -Isrc/SMC/define -Isrc/SMI -s tb_fp16mul_array -o array.vvp tests/tb_fp16mul_array.sv src/SMC/fp16mul/fp16tofp32_multiplier.v src/SMC/fp16mul/fp16mul.v
vvp array.vvp
iverilog -g2012 -Isrc/SMC/define -s tb_ur_read -o ur.vvp tests/tb_ur_read.sv src/SMC/user_register/user_register.v src/SMC/user_register/bank_sram.v
vvp ur.vvp
```

* The scalar multiplier test uses Python binary16 decoding and binary32 packing.
  It sweeps every bit pattern on both ports using paired inputs, then injects
  bubbles and resets. It checks the two native modes, flags and four pipeline
  stages. The separate IP stub checks both widened inputs only. Testing actual
  Xilinx multiplication and latency requires the generated IP.
* The array test checks all 32 lanes and the additional DR capture edge.
* The normalizer test needs commit `c9784b63` in local Git history. It compares
  the two tree widths against that revision for 60,000 cycles including every
  leading-bit position, zeros, near cancellations and the five rounding modes.
  It checks preservation of the previous behavior, including exception flags.
* The UR test covers all four combinations of the read and write input pipeline
  switches, successive reads across banks, masked requests, output hold, reset
  and a subsequent URA read from another row in each bank.

## Generic synthesis

For a single native multiplier lane, run the following Yosys commands from
`Chip architecture` in each revision. The two extra source files allow the
same command to cover both versions.

```yosys
read_verilog -sv -Isrc/SMC/define src/SMC/fptofp/fp16_to_fp32.v src/SMC/fp16mul/fp16tofp32_multiplier.v src/SMC/common/leading_zero_counter_fp32_m.v
synth -top fp16tofp32_multiplier -flatten -noabc
abc -lut 6
stat
ltp -noff
```

Yosys 0.72 with the default IEEE mode gave 770 to 471 LUT6 cells, 227 to 137
flip-flops, and 14 to 13 logic levels. These are generic logic mappings.
DSP inference, placement, routing and device timing require a target build.

For the normalizers, set `IN_WIDTH` to 51 (5 inputs) or 53 (8 inputs) using
`chparam` before synthesis. The previous RTL has data-dependent loop bounds
that fail the Yosys Verilog frontend. The new RTL uses constant loop bounds.
