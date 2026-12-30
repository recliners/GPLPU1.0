# Data Shuffle regression

Run from `Chip architecture` with Icarus Verilog 12 or 13 and Bash.

```bash
set -eu
for tb in tb_ds_stream tb_ds_credit tb_reshape_rate
do
  iverilog -g2012 -s "$tb" -o "$tb.vvp" "tests/$tb.sv" src/SMC/ds/rtl/*/*.v
  vvp "$tb.vvp"
done
```

- `tb_ds_stream` checks contention, output stability, TID capture, simultaneous transpose issue and completion, the 32×32 INT4 case, partial tails and a 129-word transfer.
- `tb_ds_credit` connects eight DS instances like the accelerator. Four requests per batch target different SMC subsets. The test checks data and verifies exactly one ordered credit per instruction after all participants finish, including 4-bit ID wrap.
- `tb_reshape_rate` checks 1,622 frames against a packed-bit reference, with output stalls and long transfers that wrap the FIFO. Full-width frames of 8 and 128 beats must have no output bubbles when ready stays high.

## Interface assumptions

IQ92 issues at most four outstanding requests with distinct 4-bit IDs. The highest participating SMC index must be present in the configured array. Each participating SMC consumes a complete input frame per instruction. The two operation types share a stream and switch in instruction order. Two consecutive transposes can overlap using different banks.

Sources hold payload and routing stable until accepted, and assert TLAST on the final beat. TID and source stay fixed within a frame. Arbitration rotates at frame boundaries. The compiler must schedule contending sources in the intended instruction order, since TID alone does not identify the instruction.

Rows are dense and packed from bit zero. Each input beat has the configured number of elements. Reshape counts must be positive and each row must fit the bus. Both transpose dimensions must fit a single beat at the selected precision. The output keep mask rounds the final bit count up to bytes. Sparse input byte masks are not interpreted as a request to compact holes.

Reshape buffers until input TLAST or FIFO capacity. Long frames require concurrent output progress, so the producer must honor backpressure and the consumer must not wait for the entire input before accepting output. With 128-bit data, INT8 16→16 and a ready consumer, the first output handshake occurs two cycles after the final input handshake for frames up to 128 words. The tests measure RTL cycles, not routed FPGA timing.
