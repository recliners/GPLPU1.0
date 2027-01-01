`timescale 1ns/1ps
`ifdef USE_XILINX_FPADD
// Behavioral interface doubles only. Distinct XOR tags detect precision,
// lane and operand mixups. Invalid cycles intentionally corrupt tdata.
`define FPADD_STUB(NAME, WIDTH, TAG) \
module NAME ( \
    input wire aclk, aresetn, s_axis_a_tvalid, s_axis_b_tvalid, \
    input wire s_axis_operation_tvalid, input wire [7:0] s_axis_operation_tdata, \
    input wire [WIDTH-1:0] s_axis_a_tdata, s_axis_b_tdata, \
    output reg m_axis_result_tvalid, output reg [WIDTH-1:0] m_axis_result_tdata \
); \
    reg v; \
    reg [WIDTH-1:0] payload; \
    always @(posedge aclk) begin \
        if (!aresetn) begin \
            v <= 0; \
            m_axis_result_tvalid <= 0; \
        end else begin \
            if (s_axis_operation_tdata !== 0 || s_axis_operation_tvalid !== s_axis_a_tvalid || s_axis_a_tvalid !== s_axis_b_tvalid) $fatal(1, "Unpaired input"); \
            v <= s_axis_a_tvalid; \
            payload <= s_axis_a_tdata ^ s_axis_b_tdata ^ TAG; \
            m_axis_result_tvalid <= v; \
            m_axis_result_tdata <= v ? payload : {WIDTH{1'bx}}; \
        end \
    end \
endmodule
`FPADD_STUB(floating_point_Add_FP32_L3_FPADD, 32, 32'h13579bdf)
`FPADD_STUB(floating_point_Add_FP16_L3_FPADD, 16, 16'h2468)
`undef FPADD_STUB

`endif

module tb_fpadd;
    reg clk=0, rst_n;
    reg [9:0] ctrl;
    reg [127:0] a, b;
    reg [2:0] mode;
    wire [9:0] fwd;
    wire [167:0] out;
    wire [127:0] status;
    fp_adder #(.SMC_ID(3)) dut(clk, rst_n, a, b, ctrl, mode,
                              out[127:0], status, out[167:128], fwd);
`ifndef USE_XILINX_FPADD
    wire [9:0] legacy_fwd;
    wire [167:0] legacy_out;
    wire [127:0] legacy_status;
    fp_adder #(.SMC_ID(3), .IEEE_754(0)) alt(clk, rst_n, a, b, ctrl, mode,
        legacy_out[127:0], legacy_status, legacy_out[167:128], legacy_fwd);
`endif
    reg [3:0] pending;
    reg [167:0] ieee, legacy;
    reg [127:0] tag, cmp;
    reg [463:0] answers [0:3];
    reg [167:0] expected, expected_legacy;
    reg [127:0] expected_status;
    integer fd, n, j;
    initial begin
        fd = $fopen("vectors.txt", "r");
        for (n=0; n<`NUM_CASES; n=n+1) begin
            if ($fscanf(fd, "%d %h %h %h %d %h %h %h %h", rst_n, ctrl, a, b,
                        mode, ieee, legacy, tag, cmp) != 9)
                $fatal(1, "Bad vector %0d", n);
            #4 clk=1;
            #1;
            pending = rst_n ? {pending[2:0], ctrl[0] && ctrl[9:5]>=3} : 4'd0;
            for (j=3; j>0; j=j-1) answers[j] = answers[j-1];
`ifdef USE_XILINX_FPADD
            answers[0] = {40'd0, tag, 168'd0, cmp};
`else
            answers[0] = {ieee, legacy, cmp};
`endif
            if (!rst_n) {expected,expected_legacy,expected_status} = 0;
            else if (pending[3]) {expected,expected_legacy,expected_status} = answers[3];
            if (fwd !== (rst_n ? ctrl : 10'd0)) $fatal(1, "CRU at cycle %0d", n);
            if (out !== expected || status !== expected_status)
                $fatal(1, "Cycle %0d got %h / %h expected %h / %h",
                       n, out, status, expected, expected_status);
`ifndef USE_XILINX_FPADD
            if (legacy_out !== expected_legacy || legacy_status !== expected_status || legacy_fwd !== fwd)
                $fatal(1, "Legacy cycle %0d got %h / %h expected %h / %h",
                       n, legacy_out, legacy_status, expected_legacy, expected_status);
`endif
            #5 clk=0;
        end
`ifdef USE_XILINX_FPADD
        $display("PASS %0d cycles of FPADD IP interface alignment", n);
`else
        $display("PASS %0d cycles of packed FPADD in both modes", n);
`endif
        $finish;
    end
endmodule
