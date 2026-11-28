//----------------------------------------------------------------------------
// Filename: shift_up.v
// Author: [Oliver]
// Date: 2025-8-12
// Version: 1.0
// Description: Shift up.
//----------------------------------------------------------------------------
`timescale 1ns / 1ps
`include "smi_iq_cru_widths.vh"
module shift_up #(
    parameter SMC_ID = 0                // 当前SMC_ID 
)(
    input wire clk,        // Clock input
    input wire rst_n,      // Active low reset

    input wire `W_RANGE(`CRU_SHIFTUP_IQ_W) cru_shiftup_in,

    output wire [127:0] dr_shiftup_out, // 128,代表SHIFTUP的计算输出数据。
    output wire `W_RANGE(`CRU_SHIFTUP_IQ_W) cru_shiftup_out
);

reg  [127:0] dr_shiftup_reg; // 输出数据寄存器
reg  `W_RANGE(`CRU_SHIFTUP_IQ_W) cru_shiftup_reg; // 输出指令寄存器

assign dr_shiftup_out = dr_shiftup_reg;
assign cru_shiftup_out = cru_shiftup_reg;

// CRU bit mapping (align to v0.4.12 Table 5-44 SHIFTUP micro-instruction):
//   - vld        : bit 0
//   - data       : bit[128:1]
//   - broadcast  : bit 129
//   - smc_id_en  : bit[134:130]
wire            vld_in        = cru_shiftup_in[0];          // 'b1：指令有效; 'b0：指令无效，相关逻辑IDLE，目标寄存器不更新
wire [127:0]    data_in       = cru_shiftup_in[128:1];      // 写入数据
wire            broadcast_in  = cru_shiftup_in[129];        // 'b0：不广播; 'b1：广播
wire [4:0]      smc_id_en_in  = cru_shiftup_in[134:130];    // smc_id_en 如果 >= SMC_ID，则当前 SMC 被使能

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        cru_shiftup_reg <= 135'b0; // Reset output register
    end else if (vld_in && (SMC_ID[4:0] <= smc_id_en_in)) begin
        cru_shiftup_reg <= cru_shiftup_in; // Update output register
    end else begin
        cru_shiftup_reg <=  135'b0; // Hold current value
    end
end


always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        dr_shiftup_reg <= 128'b0; // Reset output register
    end else if (vld_in && !broadcast_in && (SMC_ID[4:0] == smc_id_en_in)) begin
        dr_shiftup_reg <= data_in; // Update output register
    end else if (vld_in && broadcast_in && (SMC_ID[4:0] <= smc_id_en_in)) begin
        dr_shiftup_reg <= data_in; // Update output register
    end else begin
        dr_shiftup_reg <= dr_shiftup_reg; // Hold current value
    end
end


endmodule

