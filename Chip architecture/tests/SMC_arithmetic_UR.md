# SMC arithmetic and user register regression

Run from `Chip architecture` with Python 3, Git, Icarus Verilog and vvp on PATH.

```sh
python tests/check_fp16mul.py
python tests/check_fpmul.py
python tests/check_fpadd.py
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
* The separate FPMUL regression checks 22,124 cycles of packed FP32 and
  FP16 results, per-word flags, validity, forwarding and hold in both
  `IEEE_754` modes. It computes exact products and rounds integer quotients
  from the full remainder. It includes all half encodings on both ports,
  sampled FP32 pairs, five rounding modes, precision changes, masked
  instructions and reset during traffic. A second 4,096-cycle test uses
  tagged two-cycle interface doubles to check the Xilinx wrapper only.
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

## FPMUL behavior and measurements

The native FP16 and FP32 units keep the four-stage latency. The selected
result and flags hold on bubbles. A mixed-format instruction writes zero.
The native path retains the project's positive all-ones NaN payload and
invalid flag on any NaN or zero times infinity. Overflow sets inexact.
Underflow requires an inexact result that is tiny after rounding. Legacy
mode keeps its existing input zero threshold, including the minimum normal,
and flushes FP32 subnormal outputs after flag calculation. The Xilinx path
still uses its configured rounding behavior and reports zero flags.

Three directed FP32 cases from the regression illustrate the corrections.

| Inputs | Mode | Old behavior | New behavior |
|---|---|---|---|
| `3f800001 * 3f800001` then an idle cycle | RUP | `3f800002` | `3f800003` |
| `00800000 * 3f7fffff` | RNE | `00000000` | `00800000` |
| `7f800000 * 40000000` | RNE | overflow | infinity with no flags |

Generic Yosys 0.72 results compared with `eb455a9` at default parameters.
The array row covers the full native FPMUL, including both precisions.

| Top | LUT6 before / after | FF before / after | Logic levels before / after |
|---|---|---|---|
| fp32_multiplier | 1956 / 1633 | 302 / 189 | 26 / 20 |
| fp16_multiplier | 580 / 436 | 172 / 112 | 14 / 13 |
| fpmul | 12703 / 10100 | 2545 / 1539 | 27 / 25 |

```yosys
read_verilog -sv -Isrc/SMI -Isrc/SMC/define src/SMC/fpmul/fpmul.v src/SMC/common/leading_zero_counter_fp16_m.v src/SMC/common/leading_zero_counter_fp32_m.v
synth -top fpmul -flatten -noabc
abc -lut 6
stat
ltp -noff
```

For an interface-only estimate, read `verification/xilinx_ip_stubs.sv` using
`read_verilog -sv -lib` first and add `-DUSE_XILINX_FPMUL` to the RTL read.
The wrapper used 384 / 386 LUT6 and 658 / 401 FF, excluding the 12 IP cores.
This comparison assumes the two-cycle latency in both checked-in XCI files.

## FPADD arithmetic, comparison and feedback

The full-system file list now includes `fpadd/fp_add_core.v`. Projects with a
manual source list should compile it alongside both precision wrappers.
The instruction and operand ports are unchanged. Results, status and flags
commit on the fourth edge including issue, with one new instruction per
clock. Bubbles and masked instructions hold all three outputs. Mixed-format
instructions write zero data and flags and leave status unchanged.

Run `python tests/check_fpadd.py` for four simulations.

* The native test uses exact signed integers in units of the smallest
  subnormal and rounds from the full remainder. It checks both configurations
  for 24,041 cycles, including all half encodings on each port in pairs,
  sampled single-precision pairs, five rounding modes, cancellation, overflow,
  precision changes, forwarding, in-flight reset and partial status writes.
* The two-cycle Xilinx interface doubles use tagged data and poison invalid
  outputs. They check lane selection, sign inversion for subtraction, status
  and alignment over the same schedule. Vendor arithmetic requires the IP
  simulation models. The wrapper continues to return zero flags in this mode.
* Two tests route VIN operands through RtoVR, add them, then route the result
  back into a subtraction. They check the different permissions for status
  feedback with the dense and sparse masks.

In native mode exact zeros produce +0. NaNs and opposite infinities set
invalid. Finite overflow sets overflow and inexact. FP32 legacy mode keeps
round-to-nearest-even and its payload rules, treats subnormal inputs as zero,
and flushes subnormal outputs. Its previously undriven flags now report
underflow and inexact on a flushed nonzero result. FP16 is unchanged by the
legacy parameter. The status comparison uses the original second operand
even for subtraction. FP32 status updates leave odd 16-bit groups untouched.

Two cases reproduced on `a23746d` and covered by the regression are
`3f800000 + 33000000` with upward rounding followed by idle cycles (result
`3f800001`), and infinity plus two (infinity with clear flags).

### Generic FPADD synthesis

Yosys 0.72 with default parameters, compared with `a23746d`. The native
array includes all four FP32 and eight FP16 adders and comparison logic.

| Top | LUT6 before / after | FF before / after | Logic levels before / after |
|---|---|---|---|
| fp32_adder_pipeline | 1056 / 572 | 457 / 155 | 14 / 14 |
| fp16_adder_pipeline | 498 / 262 | 258 / 94 | 12 / 8 |
| fp_adder | 8653 / 4947 | 3311 / 1500 | 16 / 14 |

```yosys
read_verilog -sv -Isrc/SMI -Isrc/SMC/define src/SMC/fpadd/*.v
synth -top fp_adder -flatten -noabc
abc -lut 6
stat
ltp -noff
```

For the wrapper-only estimate, first read the stubs with
`read_verilog -sv -lib verification/xilinx_ip_stubs.sv` and define
`USE_XILINX_FPADD` when reading the RTL. The wrapper mapped to 1239 / 743
LUT6 and 499 / 373 FF, excluding IP internals. Logic depth does not predict
device frequency without placement and routing.
