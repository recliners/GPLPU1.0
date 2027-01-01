`timescale 1ns/1ps
// Run via check_fpmul.py. Each vector has one packed expected answer per mode.
module tb_fpmul;
    reg clk=0, rst_n;
    reg [7:0] ctrl;
    reg [127:0] a, b;
    reg [2:0] mode;
    reg [147:0] ieee, legacy;
    wire [7:0] fwd, legacy_fwd;
    wire [147:0] out, legacy_out;
    fpmul #(.SMC_ID(3)) dut(clk, rst_n, a, b, ctrl, mode, fwd, out[127:0], out[147:128]);
    fpmul #(.SMC_ID(3), .IEEE_754(0)) alt(clk, rst_n, a, b, ctrl, mode, legacy_fwd,
                                         legacy_out[127:0], legacy_out[147:128]);

    reg [3:0] pending, fp16_valid, fp32_valid;
    reg [295:0] answers [0:3];
    reg [295:0] expected;
    reg [7:0] forwarded;
    integer fd, n, j;
    initial begin
        fd = $fopen("vectors.txt", "r");
        for (n=0; n<`NUM_CASES; n=n+1) begin
            if ($fscanf(fd, "%d %h %h %h %d %h %h", rst_n, ctrl, a, b, mode, ieee, legacy) != 7)
                $fatal(1, "Bad vector %0d", n);
            #4 clk=1;
            #1;
            forwarded = rst_n ? ctrl : 8'd0;
            pending = rst_n ? {pending[2:0], ctrl[0] && ctrl[7:3]>=3} : 4'd0;
            fp16_valid = rst_n ? {fp16_valid[2:0], pending[0] && ctrl[2:1]==0} : 0;
            fp32_valid = rst_n ? {fp32_valid[2:0], pending[0] && ctrl[2:1]==3} : 0;
            if (dut.v_lane_32[0] !== fp32_valid[3] ||
                dut.v_lane_16_high[0] !== fp16_valid[3] || dut.v_lane_16_low[0] !== fp16_valid[3])
                $fatal(1, "Precision valid mismatch at cycle %0d", n);
            for (j=3; j>0; j=j-1) answers[j] = answers[j-1];
            answers[0] = {ieee, legacy};
            if (!rst_n) expected = 0;
            else if (pending[3]) expected = answers[3];
            if ({fwd,legacy_fwd} !== {2{forwarded}})
                $fatal(1, "CRU forwarding at cycle %0d", n);
            if ({out,legacy_out} !== expected)
                $fatal(1, "Cycle %0d got %h / %h expected %h / %h", n, out, legacy_out,
                       expected[295:148], expected[147:0]);
            #5 clk=0;
        end
        $display("PASS %0d cycles of packed FP32/FP16 multiply in both modes", n);
        $finish;
    end
endmodule
