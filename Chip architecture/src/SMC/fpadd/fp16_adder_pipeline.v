/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
**                                      **                                  **
** File name:  fp16_adder_pipeline.v    **             [Company]            **
** Designer :  [designer_name]         **  [Division]                      **
**                                      **                                  **
******************************************************************************
******************************************************************************
**                                                                          **
** Module Description:                                                      **
**                                                                          **
** FP16 floating-point adder with 4-stage pipeline for 100MHz operation.   **
** Supports denormal numbers, NaN, Inf, and all IEEE 754 FP16 operations.  **
**                                                                          **
** Pipeline Stages:                                                        **
**   Stage 0: Decode + Alignment (Field extraction, special value detection,**
**            NaN/Inf handling, mantissa preparation, exponent alignment)   **
**   Stage 1: Computation (Mantissa addition/subtraction, shared datapath) **
**   Stage 2: Normalization (Leading zero count, exponent adjustment,     **
**            mantissa shift)                                              **
**   Stage 3: Rounding + Output (Rounding logic, overflow/underflow,      **
**            final output selection)                                      **
**                                                                          **
******************************************************************************
******************************************************************************
**                                                                          **
** Hierarchy:                                                              **
**                                                                          **
** fp16_adder_pipeline                                                    **
**   - fp_add_core                                                          **
**                                                                          **
******************************************************************************
******************************************************************************
**                                                                          **
**   Revision        Date            By               Reason                **
** ------------   ------------   ------------      ------------             **
**     1.0                                           Creation               **
**                                                                          **
******************************************************************************
****************************************************************************** 
** This file has been provided pursuant to a License Agreement containing   **
** restrictions on its use. This data contains valuable trade secrets       **
** and proprietary information of [Company] and is protected                **
*****************************************************************************/
// $Revision: 1.0 $

`timescale 1ns/1ps

// Include rounding mode and exception flag definitions
`include "fp32_defines.vh"

//=========================================================================
// Standalone helper retained for existing users: FP16 Leading Zero Counter (18-bit sum_mant_raw signal)
//=========================================================================
module leading_zero_counter_fp16 #(
    parameter DATA_WIDTH   = 18,  // Adapt to FP16 sum_mant_raw[17:0] (18 bits total)
    parameter COUNT_WIDTH  = 5    // 18-bit data max 18 leading zeros, 5 bits sufficient (0~31)
)(
    input  [DATA_WIDTH-1:0] i_data_in,       // Input: FP16 mantissa addition result sum_mant_raw[17:0]
    output [COUNT_WIDTH-1:0] o_leading_zeros // Output: leading zero count (0~18)
);

    // Array chain structure: avoid multiple assignments to same signal in loop
    reg [COUNT_WIDTH-1:0] r_count_chain [0:DATA_WIDTH];  // Count chain: store leading zero count for each bit
    reg r_found_chain [0:DATA_WIDTH];                    // Flag chain: mark if first 1 found
    
    integer i;  // Loop variable

    always @(*) begin
        // Initialization: when all bits are 0, leading zero count = data width (18)
        r_count_chain[DATA_WIDTH] = DATA_WIDTH[COUNT_WIDTH-1:0];  // 18[4:0] = 5'b10010
        r_found_chain[DATA_WIDTH] = 1'b0;                         // Initially no 1 found

        // Traverse from MSB (i_data_in[17]) to LSB (i_data_in[0])
        for (i = DATA_WIDTH-1; i >= 0; i = i-1) begin
            // Mark: current bit or higher bits already found 1
            r_found_chain[i] = r_found_chain[i+1] | i_data_in[i];
            
            // If current bit is first 1 (no 1 found before and current bit is 1), count = distance from current to MSB
            if (i_data_in[i] && !r_found_chain[i+1]) begin
                r_count_chain[i] = (DATA_WIDTH - 1) - i;  // MSB index=17, distance=17-i
            end else begin
                // Otherwise, inherit count from higher bits
                r_count_chain[i] = r_count_chain[i+1];
            end
        end
    end

    // Final output: count at LSB position (leading zero count for entire data)
    assign o_leading_zeros = r_count_chain[0];

endmodule

//=========================================================================
// Main Module: FP16 Floating Point Adder (4-stage pipeline)
//=========================================================================
module fp16_adder_pipeline(
    // Clock and Reset
    input  wire        i_clk,
    input  wire        i_rst_n,
    input  wire        i_valid,
    input  wire [2:0]  i_rounding_mode,  // Rounding mode: 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    // Input Operands
    input  wire [15:0] i_a,   // 16-bit floating point input A
    input  wire [15:0] i_b,   // 16-bit floating point input B
    
    // Output Result
    output wire [15:0] o_sum,  // 16-bit floating point addition result
    output wire [4:0]  o_exception_flags  // Exception flags: [0]=Invalid, [1]=DivZero, [2]=Overflow, [3]=Underflow, [4]=Inexact
);

    //=========================================================================
    // Global Parameters
    //=========================================================================
    parameter FP16_BIAS      = 5'd15;  // FP16 exponent bias
    parameter MIN_NORM_EXP   = -14;    // Minimum normalized exponent

    fp_add_core #(.E(5), .F(10), .IEEE_754(1)) core (
        .clk(i_clk), .rst_n(i_rst_n), .valid(i_valid), .mode(i_rounding_mode),
        .a(i_a), .b(i_b), .sum(o_sum), .flags(o_exception_flags)
    );
endmodule
