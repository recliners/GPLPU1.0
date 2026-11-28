module floating_point_Add_FP32_L3_FPADD (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [31:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [31:0] s_axis_b_tdata,
    input wire s_axis_operation_tvalid, input wire [7:0] s_axis_operation_tdata,
    output wire m_axis_result_tvalid, output wire [31:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 32'b0;
endmodule

module floating_point_Add_FP16_L3_FPADD (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [15:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [15:0] s_axis_b_tdata,
    input wire s_axis_operation_tvalid, input wire [7:0] s_axis_operation_tdata,
    output wire m_axis_result_tvalid, output wire [15:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 16'b0;
endmodule

module floating_point_Add_FP32_L1_FP5TO1 (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [31:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [31:0] s_axis_b_tdata,
    output wire m_axis_result_tvalid, output wire [31:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 32'b0;
endmodule

module floating_point_Mul_FP16_L4_FPMUL (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [15:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [15:0] s_axis_b_tdata,
    output wire m_axis_result_tvalid, output wire [15:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 16'b0;
endmodule

module floating_point_Mul_FP32_L4_FPMUL (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [31:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [31:0] s_axis_b_tdata,
    output wire m_axis_result_tvalid, output wire [31:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 32'b0;
endmodule

module floating_point_Mul_FP32_L3_FP16MUL (
    input wire aclk, input wire aresetn,
    input wire s_axis_a_tvalid, input wire [31:0] s_axis_a_tdata,
    input wire s_axis_b_tvalid, input wire [31:0] s_axis_b_tdata,
    output wire m_axis_result_tvalid, output wire [31:0] m_axis_result_tdata
);
assign m_axis_result_tvalid = 1'b0;
assign m_axis_result_tdata = 32'b0;
endmodule

module bank_sram_xilinx (
    input wire clka, input wire ena, input wire [15:0] wea,
    input wire [7:0] addra, input wire [127:0] dina,
    output wire [127:0] douta,
    input wire clkb, input wire enb, input wire [15:0] web,
    input wire [7:0] addrb, input wire [127:0] dinb,
    output wire [127:0] doutb
);
assign douta = 128'b0;
assign doutb = 128'b0;
endmodule
