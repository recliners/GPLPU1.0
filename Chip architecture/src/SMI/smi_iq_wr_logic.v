//=========================================================================
// Project:     AIACC
// File:        smi_iq_wr_logic.v
// Module:      smi_iq_wr_logic
// Description: Infrastructure logic for AXI-to-IQ data steering.
//=========================================================================
`timescale 1ns/1ps

module smi_iq_wr_logic #(
    parameter INST_WIDTH = 32,
    parameter ADDR_BASE  = 0,
    parameter ADDR_END   = 31,
    parameter PARA_IQ_ID = 0
)(
    input clk,
    input rst_n,

    // GIF (Global Interface) from Dispatcher
    input                     gif_valid,
    input [11:0]              gif_addr,
    input [127:0]             gif_wdata,
    input [15:0]              gif_wstrb,
    input                     gif_write,
    output                    gif_ready,

    // IQ Direct Connects
    output                    iq_wri_vld,
    output                    iq_wri_start,
    output                    iq_wri_end,
    output [1:0]              iq_subq_id,
    output [INST_WIDTH-1:0]   iq_wri_data
);

    // Address Hit Logic (Byte-address based comparison)
    wire is_hit = gif_valid && gif_write && (gif_addr >= ADDR_BASE) && (gif_addr <= ADDR_END);

    assign gif_ready    = 1'b1; // Always ready to receive writes
    assign iq_wri_vld   = is_hit;
    assign iq_wri_start = is_hit; 
    assign iq_wri_end   = is_hit;
    assign iq_subq_id   = 2'b00; // Default to sub-queue 0

    // Extract instruction payload. For widths > 128, it will be zero-padded by wrapper.
    // For FPADD (51-bit), it takes the required LSB bits from AXI WDATA.
    assign iq_wri_data  = gif_wdata[INST_WIDTH-1:0];

endmodule
