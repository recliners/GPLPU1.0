//----------------------------------------------------------------------------
// Filename: int_to_int_array.v
// Author: [Oliver]
// Date: 2025-8-28
// Version: 1.0
// Description: INT to INT conversion module
//----------------------------------------------------------------------------
`timescale 1ns / 1ps
`include "smi_iq_cru_widths.vh"
module int_to_int_array #(
    parameter SMC_ID = 0                // SMC ID for this module
)(
    input clk,                  // 时钟输入
    input rst_n,                // 低有效复位

    input wire [127:0] dvr_inttoint_s_in,    // 输入数据寄存器
    input wire `W_RANGE(`CRU_INTTOINT_W)  cru_inttoint_in,
    output reg [127:0] dr_inttoint_d_out,     // 输出数据寄存器
    output reg `W_RANGE(`CRU_INTTOINT_W)  cru_inttoint_out
);

// 微指令解析
wire [4:0] smc_id_en = cru_inttoint_in[11:7];
wire instr_vld_raw = cru_inttoint_in[0];      // 指令有效信号
wire src_prec_raw = cru_inttoint_in[1];       // 源寄存器精度：0=16bit，1=32bit
wire dst_prec_raw = cru_inttoint_in[2];       // 目的寄存器精度：0=16bit，1=32bit
wire src_signed_raw = cru_inttoint_in[3];     // 源数据符号位：0=无符号，1=有符号
wire dst_signed_raw = cru_inttoint_in[4];     // 目的数据符号位：0=无符号，1=有符号
wire src_pos_raw = cru_inttoint_in[5];        // 源数据位置：0=低位，1=高位（仅在非全精度时有效）
wire dst_pos_raw = cru_inttoint_in[6];        // 目的数据位置：0=低位，1=高位（仅在非全精度时有效）
wire instr_vld = instr_vld_raw && (SMC_ID[4:0] <= smc_id_en);
wire src_prec = instr_vld ? src_prec_raw : 1'b0;
wire dst_prec = instr_vld ? dst_prec_raw : 1'b0;
wire src_signed = instr_vld ? src_signed_raw : 1'b0;
wire dst_signed = instr_vld ? dst_signed_raw : 1'b0;
wire src_pos = instr_vld ? src_pos_raw : 1'b0;
wire dst_pos = instr_vld ? dst_pos_raw : 1'b0;

wire [127:0] dvr_inttoint_s_in_gated = instr_vld ? dvr_inttoint_s_in : 128'd0;
wire [31:0]  in_reg_0 = dvr_inttoint_s_in_gated[127:96];        // 输入寄存器0（整数）
wire [31:0]  in_reg_1 = dvr_inttoint_s_in_gated[95:64];         // 输入寄存器1（整数）
wire [31:0]  in_reg_2 = dvr_inttoint_s_in_gated[63:32];         // 输入寄存器2（整数）
wire [31:0]  in_reg_3 = dvr_inttoint_s_in_gated[31:0];          // 输入寄存器3（整数）

wire [31:0]  out_reg_0;       // 输出寄存器0（整数）
wire [31:0]  out_reg_1;       // 输出寄存器1（整数）
wire [31:0]  out_reg_2;       // 输出寄存器2（整数）
wire [31:0]  out_reg_3;       // 输出寄存器3（整数）

wire [3:0]   result_vld;     // 结果有效信号（4位）

int_to_int unit_0 (
    .instr_vld(instr_vld),
    .src_prec(src_prec),
    .dst_prec(dst_prec),
    .src_signed(src_signed),
    .dst_signed(dst_signed),
    .src_pos(src_pos),
    .dst_pos(dst_pos),
    .in_reg(in_reg_0),
    .out_reg(out_reg_0),
    .result_vld(result_vld[0])
);

int_to_int unit_1 (
    .instr_vld(instr_vld),
    .src_prec(src_prec),
    .dst_prec(dst_prec),
    .src_signed(src_signed),
    .dst_signed(dst_signed),
    .src_pos(src_pos),
    .dst_pos(dst_pos),
    .in_reg(in_reg_1),
    .out_reg(out_reg_1),
    .result_vld(result_vld[1])
);

int_to_int unit_2 (
    .instr_vld(instr_vld),
    .src_prec(src_prec),
    .dst_prec(dst_prec),
    .src_signed(src_signed),
    .dst_signed(dst_signed),
    .src_pos(src_pos),
    .dst_pos(dst_pos),
    .in_reg(in_reg_2),
    .out_reg(out_reg_2),
    .result_vld(result_vld[2])
);

int_to_int unit_3 (
    .instr_vld(instr_vld),
    .src_prec(src_prec),
    .dst_prec(dst_prec),
    .src_signed(src_signed),
    .dst_signed(dst_signed),
    .src_pos(src_pos),
    .dst_pos(dst_pos),
    .in_reg(in_reg_3),
    .out_reg(out_reg_3),
    .result_vld(result_vld[3])
);

// 输出寄存器更新
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        dr_inttoint_d_out <= 128'd0;
    end else if (instr_vld) begin
        dr_inttoint_d_out[127:96]   <= out_reg_0;
        dr_inttoint_d_out[95:64]    <= out_reg_1;
        dr_inttoint_d_out[63:32]    <= out_reg_2;
        dr_inttoint_d_out[31:0]     <= out_reg_3;
    end
end

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        cru_inttoint_out <= 12'd0;
    end else begin
        cru_inttoint_out <= cru_inttoint_in;
    end
end

endmodule