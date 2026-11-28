//----------------------------------------------------------------------------
// Filename: shift_down.v
// Description: SHIFTDN — v0.4.15 §5.3.14，CRD 129 = vld + data；端口小写命名
//----------------------------------------------------------------------------
`timescale 1ns / 1ps
`include "smi_iq_cru_widths.vh"
module shift_down #(
    parameter SMC_ID = 0
)(
    input wire clk,
    input wire rst_n,

    input  wire [127:0] dvr_shiftdn_s,    // DVR_SHIFTDN_S
    input  wire `W_RANGE(`CRD_SHIFTDN_W)        crd_shiftdn_i,
    input  wire `W_RANGE(`CRU_SHIFTDN_CTRL_W)   cru_shiftdn_i,
    output reg  `W_RANGE(`CRU_SHIFTDN_CTRL_W)   cru_shiftdn_o,
    output reg  `W_RANGE(`CRD_SHIFTDN_W)        crd_shiftdn_o
);

    wire vld_in = cru_shiftdn_i[0];
    wire broadcast_in = cru_shiftdn_i[1];
    wire [4:0]smc_id_en_in = cru_shiftdn_i[6:2];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cru_shiftdn_o <= 7'b0;
        end else if (vld_in && (smc_id_en_in >= SMC_ID)) begin
            cru_shiftdn_o <= cru_shiftdn_i;
        end
        else begin
            cru_shiftdn_o <= 7'b0;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            crd_shiftdn_o <= 129'b0;
        end else if (vld_in) begin
            if(~broadcast_in && (smc_id_en_in == SMC_ID)) begin 
                crd_shiftdn_o <= {dvr_shiftdn_s,1'b1};
            end
            else if (broadcast_in && (smc_id_en_in >= SMC_ID)) begin 
                crd_shiftdn_o <= {dvr_shiftdn_s,1'b1};
            end
        end 
        else if (crd_shiftdn_i[0]) begin 
            crd_shiftdn_o <= crd_shiftdn_i;
        end else begin
            crd_shiftdn_o <= 129'b0;
        end
    end

endmodule
