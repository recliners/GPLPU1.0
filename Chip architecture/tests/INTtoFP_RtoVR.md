# Integer conversion and routing checks

Run the following from `Chip architecture` in Bash with Python 3.9+ and Icarus Verilog 13.

```bash
set -eu
python3 tests/check_inttofp.py
for mode in DENSE USE_RTOVR_SPARSE_MASK
do
  for src in tests/tb_rtovr_*.sv
  do
    tb=$(basename "$src" .sv)
    iverilog -g2012 -D"$mode" -DGPLPU_NO_WIDE_DEBUG -Isrc/SMC/define -Isrc/SMI \
      -s "$tb" -o "$tb.vvp" src/SMC/RtoVR/RtoVR.v src/SMC/fpadd/*.v "$src"
    vvp "$tb.vvp"
  done
done
```

The converter test exercises every signed and unsigned 16-bit input pattern, both halfword selections, signed and unsigned 32-bit extremes, ties, masked SMCs and held output halves. The expected values come from Python binary16 and binary32 packing. One registered instruction and one result are checked each cycle at SMC 3.

The matrix test drives all 34 source ports with changing 128-bit words and checks all 64 selector codes at each of 39 active destinations. Dense mode allows 1,326 combinations and sparse mode allows 204. It also checks reserved output 39, register holds, asynchronous reset, bypass behavior and one-cycle CRU forwarding. Three instances cover the default pipeline, alternating per-port input and output registers, and both global stages enabled.

The other tests cover the FPADD round trip, FPMUL writeback and SUB routes. Where needed, sparse tests model VIN/VOUT return data at the router boundary. They do not exercise the compiler or external return path.

## RtoVR area and control fanout

The router enumerates allowed sources at elaboration time. Wide routes use four-way local muxes, then combine up to three groups per bank. The `keep` attributes on group and bank data preserve those boundaries independently of the debug option. Check their effect on trimming unused signals in the full design.

Run from `Chip architecture` with Yosys 0.72 and the baseline commit available locally. The measurements use the default pipeline and debug settings.

```bash
set -eu
work=$(mktemp -d)
git show "0688bcfcf9aec01f9bda5cb99a0dc9352cec8506:Chip architecture/src/SMC/RtoVR/RtoVR.v" > "$work/old.v"
cp src/SMC/RtoVR/RtoVR.v "$work/new.v"
for mode in dense sparse
do
  flags=""
  if [ "$mode" = sparse ]; then flags="-DUSE_RTOVR_SPARSE_MASK"; fi
  for v in old new
  do
    yosys -p "read_verilog -sv -Isrc/SMC/define $flags $work/$v.v; synth -top RtoVR -flatten -noabc; abc -lut 6; stat; ltp -noff; write_json $work/$v-$mode.json" > "$work/$v-$mode.log"
    grep 'Longest topological path' "$work/$v-$mode.log"
  done
done
python3 tests/measure_rtovr.py "$work"/*.json
```

| Mode | Revision | LUT6 | FF | LUT levels | Control pins | Max control fanout | Max selector input fanout |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0688bcf | 90,675 | 5,272 | 4 | 183,736 | 129 | 45 |
| Dense | Grouped | 65,910 | 5,272 | 4 | 139,900 | 129 | 27 |
| Sparse | 0688bcf | 12,876 | 5,272 | 3 | 32,608 | 129 | 12 |
| Sparse | Grouped | 11,056 | 5,272 | 3 | 28,822 | 129 | 10 |

Control pins count LUT inputs and FF data and enable pins driven by CRU bits or LUTs derived solely from them. Selector input fanout excludes valid bits. A valid bit still drives 128 enables and one forwarding register. LUT levels come from `ltp -noff`. These standalone generic estimates do not predict placed device utilization, routing delay or Fmax.

## Build option

`GPLPU_NO_WIDE_DEBUG` removes the forced `mark_debug` and `keep` attributes from 29 128-bit probe declarations per SMC in RtoVR and SMC_ALL. It leaves control/status probes intact. Omit it for builds that depend on these ILA probe names. The flag does not change the route masks or the datapath. Check placed-and-routed timing before using the option for production.

## Equivalence and area comparison

The wide converter shares a staged normalizer for both destination widths. Each packed upper half has a separate 16-bit converter. The standalone int32tofp16 module remains available for existing users. Port widths and the one-cycle result latency are unchanged.

The following comparison needs the baseline commit available locally. Run from `Chip architecture` with Yosys 0.72. It copies files into a fresh directory and never changes the checkout.

```bash
set -eu
work=$(mktemp -d)
mkdir "$work/base" "$work/new"
cp src/SMI/smi_iq_cru_widths.vh "$work/"
for file in src/SMC/inttofp/*.v
do
  git show "0b73b471169b9e74f64083ee287175a4e8e0ec06:Chip architecture/$file" > "$work/base/$(basename "$file")"
  cp "$file" "$work/new/"
done
cd "$work"
for dir in base new
do
  yosys -p "read_verilog -sv -I. $dir/*.v; synth -top inttofp -flatten -noabc; abc -lut 6; stat; ltp -noff"
done
for id in 0 1 2 3 4 5 6 7
do
  yosys -p "
    read_verilog -sv -I. base/*.v
    chparam -set SMC_ID $id inttofp
    prep -top inttofp -flatten
    rename inttofp gold
    design -stash orig
    read_verilog -sv -I. new/*.v
    chparam -set SMC_ID $id inttofp
    prep -top inttofp -flatten
    rename inttofp gate
    design -copy-from orig gold
    equiv_make gold gate equiv
    hierarchy -top equiv
    async2sync
    opt_clean
    equiv_simple -seq 2
    equiv_induct -seq 1
    equiv_status -assert"
done
```

The generic LUT6 mapping for one inttofp at default SMC_ID used 3,783 LUTs before and 1,646 after. Longest combinational depth changed from 41 to 26 LUT levels. Both used 139 flip-flops. Mapping results can vary by tool version and optimization settings. These figures do not measure post-route delay, device utilization or system throughput. The equivalence check covers all 139 output bits for each SMC ID under the Yosys async2sync model.
