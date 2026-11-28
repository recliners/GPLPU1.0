//----------------------------------------------------------------------------
// Filename: int8_to_fp16_array.v
// Author: xiaoke
// Date: 2025-10-23
// Version: 1.0
// Description: INT8 to FP16 conversion array module (v0.4.12 mapping)
//              Top-level module with pipeline registers
//----------------------------------------------------------------------------

`timescale 1ns/1ps
`include "smi_iq_cru_widths.vh"

module int8_to_fp16_array #(
    parameter SMC_ID = 0                // SMC ID for this module
)(
    input wire clk,                  // Clock input
    input wire rst_n,                // Active low reset
    
    // Input data registers
    // S0/S1 each contain 16 lanes x 8-bit
    input wire [127:0] dvr_int8tofp16_s0,
    input wire [127:0] dvr_int8tofp16_s1,
    
    // Control instruction register
    input wire `W_RANGE(`CRU_INT8TOFP16_W) cru_int8tofp16,
    
    // Output data registers
    // D0/D1/D2/D3 each contain 8 lanes x 16-bit
    output wire [127:0] dr_int8tofp16_d0,
    output wire [127:0] dr_int8tofp16_d1,
    output wire [127:0] dr_int8tofp16_d2,
    output wire [127:0] dr_int8tofp16_d3,
    output reg  `W_RANGE(`CRU_INT8TOFP16_W)   cru_int8tofp16_o
);

    // Pipeline registers
    reg [127:0] dvr_s0_r, dvr_s1_r;  // Input data registers
    reg [127:0] dr_d0_r, dr_d1_r, dr_d2_r, dr_d3_r;  // Output data registers
    
    // Control signal decoding
    wire [4:0] smc_id_en = cru_int8tofp16[6:2];
    wire instruction_valid_raw = cru_int8tofp16[0];
    wire signed_mode_raw = cru_int8tofp16[1];
    wire instruction_valid = instruction_valid_raw && (SMC_ID[4:0] <= smc_id_en);
    wire signed_mode = instruction_valid ? signed_mode_raw : 1'b0;
    wire [127:0] dvr_int8tofp16_s0_gated = instruction_valid ? dvr_int8tofp16_s0 : 128'b0;
    wire [127:0] dvr_int8tofp16_s1_gated = instruction_valid ? dvr_int8tofp16_s1 : 128'b0;
    
    // Input data segmentation: S0/S1 each 16 x INT8
    wire [7:0] s0_input [0:15];
    wire [7:0] s1_input [0:15];
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_input
            assign s0_input[i] = dvr_s0_r[8*i +: 8];
            assign s1_input[i] = dvr_s1_r[8*i +: 8];
        end
    endgenerate
    
    // Output FP16 values
    wire [15:0] fp16_s0 [0:15];
    wire [15:0] fp16_s1 [0:15];
    
    // Instantiate 32 conversion units (16 from S0 + 16 from S1)
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_conv
            int8_to_fp16 u_conv_s0 (
                .int8_in(s0_input[i]),
                .signed_mode(signed_mode),
                .fp16_out(fp16_s0[i])
            );

            int8_to_fp16 u_conv_s1 (
                .int8_in(s1_input[i]),
                .signed_mode(signed_mode),
                .fp16_out(fp16_s1[i])
            );
        end
    endgenerate
    
    // Pipeline register update
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // Reset all pipeline registers
            dvr_s0_r <= 128'b0;
            dvr_s1_r <= 128'b0;
            cru_int8tofp16_o <= 7'b0;
            dr_d0_r <= 128'b0;
            dr_d1_r <= 128'b0;
            dr_d2_r <= 128'b0;
            dr_d3_r <= 128'b0;
        end else begin
            // Input pipeline stage
            dvr_s0_r <= dvr_int8tofp16_s0_gated;
            dvr_s1_r <= dvr_int8tofp16_s1_gated;
            cru_int8tofp16_o <= cru_int8tofp16;
            
            // Output pipeline stage (update only when instruction is valid)
            if (instruction_valid) begin
                // v0.4.12 lane mapping:
                // D0[x] = S0[x], D1[x] = S0[x+8], D2[x] = S1[x], D3[x] = S1[x+8], x=0..7
                dr_d0_r <= {fp16_s0[7],  fp16_s0[6],  fp16_s0[5],  fp16_s0[4],
                            fp16_s0[3],  fp16_s0[2],  fp16_s0[1],  fp16_s0[0]};
                dr_d1_r <= {fp16_s0[15], fp16_s0[14], fp16_s0[13], fp16_s0[12],
                            fp16_s0[11], fp16_s0[10], fp16_s0[9],  fp16_s0[8]};
                dr_d2_r <= {fp16_s1[7],  fp16_s1[6],  fp16_s1[5],  fp16_s1[4],
                            fp16_s1[3],  fp16_s1[2],  fp16_s1[1],  fp16_s1[0]};
                dr_d3_r <= {fp16_s1[15], fp16_s1[14], fp16_s1[13], fp16_s1[12],
                            fp16_s1[11], fp16_s1[10], fp16_s1[9],  fp16_s1[8]};
            end
        end
    end
    
    // Output assignment
    assign dr_int8tofp16_d0 = dr_d0_r;
    assign dr_int8tofp16_d1 = dr_d1_r;
    assign dr_int8tofp16_d2 = dr_d2_r;
    assign dr_int8tofp16_d3 = dr_d3_r;

endmodule
