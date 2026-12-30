`timescale 1ns/1ps
// Run via check_fp16mul.py. No vendor arithmetic model is required.
`ifdef USE_XILINX_FP16MUL
module floating_point_Mul_FP32_L3_FP16MUL(
    input wire aclk, aresetn, s_axis_a_tvalid, s_axis_b_tvalid,
    input wire [31:0] s_axis_a_tdata, s_axis_b_tdata,
    output wire m_axis_result_tvalid, output wire [31:0] m_axis_result_tdata
);
    assign m_axis_result_tvalid = 0;
    assign m_axis_result_tdata = 0;
endmodule
`endif

module tb_fp16mul;
    reg clk=0, rst_n, valid;
    reg [2:0] mode;
    reg [15:0] a, b;
    reg [36:0] ieee, legacy;
    reg [31:0] wide_a, wide_b;
    wire v;
    wire [36:0] out;
    fp16tofp32_multiplier dut(clk, rst_n, valid, mode, a, b, v, out[31:0], out[36:32]);
`ifndef USE_XILINX_FP16MUL
    wire lv;
    wire [36:0] lout;
    fp16tofp32_multiplier #(.IEEE_754(0)) alt(
        clk, rst_n, valid, mode, a, b, lv, lout[31:0], lout[36:32]);
    reg [3:0] pending;
    reg [73:0] ref_data [0:3];
    reg [73:0] expected;
`endif
    integer fd, n, j;
    initial begin
        fd = $fopen("vectors.txt", "r");
        for (n=0; n<`NUM_CASES; n=n+1) begin
            if ($fscanf(fd, "%d %d %d %h %h %h %h %h %h", rst_n, valid, mode,
                        a, b, ieee, legacy, wide_a, wide_b) != 9)
                $fatal(1, "Bad vector %0d", n);
            #4 clk=1;
            #1;
`ifdef USE_XILINX_FP16MUL
            if ({dut.u_fp32_mul_ip.s_axis_a_tdata, dut.u_fp32_mul_ip.s_axis_b_tdata}
                !== {wide_a, wide_b})
                $fatal(1, "IP input mismatch at %0d: %h * %h", n, a, b);
`else
            pending = rst_n ? {pending[2:0], valid} : 4'b0;
            for (j=3; j>0; j=j-1)
                ref_data[j] = ref_data[j-1];
            ref_data[0] = {ieee, legacy};
            if (!rst_n) expected = 0;
            else if (pending[3]) expected = ref_data[3];
            if ({v,lv} !== {2{pending[3]}} || {out,lout} !== expected)
                $fatal(1, "Cycle %0d: valid %b/%b expected %b, data %h/%h expected %h/%h",
                       n, v, lv, pending[3], out, lout, expected[73:37], expected[36:0]);
`endif
            #5 clk=0;
        end
`ifdef USE_XILINX_FP16MUL
        $display("PASS %0d cycles of Xilinx operand conversion", n);
`else
        $display("PASS %0d cycles of FP16 multiply in both modes", n);
`endif
        $finish;
    end
endmodule
