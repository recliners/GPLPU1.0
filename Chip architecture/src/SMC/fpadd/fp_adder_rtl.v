/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
**                                      **                                  **
** File name:  fp_adder_rtl.v           **             [Company]            **
** Designer :  [designer_name]           **  [Division]                      **
**                                      **                                  **
******************************************************************************
******************************************************************************
**                                                                          **
** Module Description:                                                      **
**                                                                          **
** Packed FP16/FP32 add, subtract and comparison status.                    **
**                                                                          **
******************************************************************************
******************************************************************************
**                                                                          **
** Hierarchy:                                                               **
**                                                                          **
** fp_adder_rtl                                                             **
**   - fp16_comparator                                                     **
**   - cmp_fp32                                                             **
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
`include "smi_iq_cru_widths.vh"

//=========================================================================
// Packed FP32/FP16 add, subtract and optional comparison status.
// Four clocks to commit, one clock to forward the CRU instruction.
//=========================================================================

module fp_adder #(
    parameter PARAM_DR_FPADD_CNT = 4,  // Adder count: 32bit→4, 16bit→8
    parameter SMC_ID = 0,    // SMC ID for this module
    parameter IEEE_754 = 1    // IEEE 754 mode
)(
    // Clock and Reset
    input  wire        i_clk,
    input  wire        i_rst_n,
    
    // Source Operands
    input  wire [127:0] i_dvr_fpadd_s0,  // Source operand 0
    input  wire [127:0] i_dvr_fpadd_s1,  // Source operand 1
    
    // Control Interface
    input  wire `W_RANGE(`CRU_FPADD_W) i_cru_fpadd,      // micro-instruction
    input  wire [2:0]  i_rounding_mode,  // Rounding mode: 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    
    // Output Interface  
    output wire  [127:0] o_dr_fpadd_d,    // Addition/Subtraction result output
    output reg  [127:0] o_dr_fpadd_st,   // Status register output
    output wire [(2*PARAM_DR_FPADD_CNT)*5-1:0] o_exception_flags,  // Exception flags flattened: [4:0]=lane0, [9:5]=lane1, ... (no array port)
    
    // CRU-FPADD Output (10bit register, with smc_id_en)
    output wire `W_RANGE(`CRU_FPADD_W) o_cru_fpadd_o
);

    wire [4:0]  w_smc_id_en  = i_cru_fpadd[9:5];
    wire w_inst_valid  = i_cru_fpadd[0];
    wire w_src_prec    = i_cru_fpadd[1]; 
    wire w_dest_prec   = i_cru_fpadd[2];
    wire w_update_status = i_cru_fpadd[3];
    wire w_add_sub     = i_cru_fpadd[4];  // 0=addition, 1=subtraction
    wire w_inst_valid_eff = w_inst_valid && (SMC_ID[4:0] <= w_smc_id_en);
    wire issue32 = w_inst_valid_eff && w_src_prec && w_dest_prec;
    wire issue16 = w_inst_valid_eff && !w_src_prec && !w_dest_prec;
    wire compare = (issue16 || issue32) && w_update_status;
    reg [2:0] pending, status_pending;
    reg [1:0] format_q [0:2];
    reg [1:0] committed;
    reg [9:0] cru_q;
    assign o_cru_fpadd_o = cru_q;

    // A mixed-format instruction writes zero without issuing any lanes.
    // A masked instruction holds the previous result, flags and status.
    always @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            pending <= 0;
            status_pending <= 0;
            format_q[0] <= 0;
            format_q[1] <= 0;
            format_q[2] <= 0;
            committed <= 0;
            cru_q <= 0;
        end else begin
            pending <= {pending[1:0], w_inst_valid_eff};
            status_pending <= {status_pending[1:0], compare};
            if (w_inst_valid_eff) format_q[0] <= {issue32, issue16};
            if (pending[0]) format_q[1] <= format_q[0];
            if (pending[1]) format_q[2] <= format_q[1];
            if (pending[2]) committed <= format_q[2];
            cru_q <= i_cru_fpadd;
        end
    end

    wire [127:0] sum16, sum32;
    wire [10*PARAM_DR_FPADD_CNT-1:0] flags16;
    wire [5*PARAM_DR_FPADD_CNT-1:0] flags32;
    wire [23:0] comparison;
`ifdef USE_XILINX_FPADD
    wire [127:0] src0 = w_inst_valid_eff ? i_dvr_fpadd_s0 : 128'd0;
    wire [127:0] src1 = w_inst_valid_eff ? i_dvr_fpadd_s1 : 128'd0;
`else
    wire [127:0] src0 = i_dvr_fpadd_s0;
    wire [127:0] src1 = i_dvr_fpadd_s1;
`endif
    genvar i;
    generate
        for (i=0; i<PARAM_DR_FPADD_CNT; i=i+1) begin : gen_fp32
            wire [31:0] a = src0[32*i +: 32];
            wire [31:0] b = src1[32*i +: 32];
            wire [31:0] operand = {b[31] ^ w_add_sub, b[30:0]};
`ifdef USE_XILINX_FPADD
            wire ip_valid;
            floating_point_Add_FP32_L3_FPADD u_fp32_ip (
                .aclk(i_clk), .aresetn(i_rst_n),
                .s_axis_a_tvalid(issue32), .s_axis_a_tdata(a),
                .s_axis_b_tvalid(issue32), .s_axis_b_tdata(operand),
                .s_axis_operation_tvalid(issue32), .s_axis_operation_tdata(8'd0),
                .m_axis_result_tvalid(ip_valid), .m_axis_result_tdata(sum32[32*i +: 32])
            );
            assign flags32[5*i +: 5] = 5'd0;
`else
            fp32_adder_pipeline #(.IEEE_754(IEEE_754)) u_fp32 (
                .i_clk(i_clk), .i_rst_n(i_rst_n), .i_valid(issue32),
                .i_rounding_mode(i_rounding_mode), .i_a(a), .i_b(operand),
                .o_sum(sum32[32*i +: 32]), .o_exception_flags(flags32[5*i +: 5])
            );
`endif
            // Compare original operands even for a subtraction instruction.
            wire [2:0] cmp32, cmp_lo;
            cmp_fp32 u_fp32_comparator(.a(a), .b(b), .cmp_fp32_result(cmp32));
            fp16_comparator u_lo(.a(a[15:0]), .b(b[15:0]), .cmp_fp16_result(cmp_lo));
            fp16_comparator u_hi(.a(a[31:16]), .b(b[31:16]), .cmp_fp16_result(comparison[6*i+3 +: 3]));
            assign comparison[6*i +: 3] = w_src_prec ? cmp32 : cmp_lo;
        end

        for (i=0; i<2*PARAM_DR_FPADD_CNT; i=i+1) begin : gen_fp16
            wire [15:0] a = src0[16*i +: 16];
            wire [15:0] b = src1[16*i +: 16];
            wire [15:0] operand = {b[15] ^ w_add_sub, b[14:0]};
`ifdef USE_XILINX_FPADD
            wire ip_valid;
            floating_point_Add_FP16_L3_FPADD u_fp16_ip (
                .aclk(i_clk), .aresetn(i_rst_n),
                .s_axis_a_tvalid(issue16), .s_axis_a_tdata(a),
                .s_axis_b_tvalid(issue16), .s_axis_b_tdata(operand),
                .s_axis_operation_tvalid(issue16), .s_axis_operation_tdata(8'd0),
                .m_axis_result_tvalid(ip_valid), .m_axis_result_tdata(sum16[16*i +: 16])
            );
            assign flags16[5*i +: 5] = 5'd0;
`else
            fp16_adder_pipeline u_fp16 (
                .i_clk(i_clk), .i_rst_n(i_rst_n), .i_valid(issue16),
                .i_rounding_mode(i_rounding_mode), .i_a(a), .i_b(operand),
                .o_sum(sum16[16*i +: 16]), .o_exception_flags(flags16[5*i +: 5])
            );
`endif
        end
    endgenerate

    // FP32 writes only the even 16-bit status groups. Delay just the
    // 24 meaningful bits, and only on instructions requesting a status update.
    reg [23:0] cmp1, cmp2, cmp3;
    integer j;
    always @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            cmp1 <= 0;
            cmp2 <= 0;
            cmp3 <= 0;
            o_dr_fpadd_st <= 0;
        end else begin
            if (compare) cmp1 <= comparison;
            if (status_pending[0]) cmp2 <= cmp1;
            if (status_pending[1]) cmp3 <= cmp2;
            if (status_pending[2]) begin
                for (j=0; j<PARAM_DR_FPADD_CNT; j=j+1) begin
                    o_dr_fpadd_st[32*j +: 3] <= cmp3[6*j +: 3];
                    if (format_q[2][0])
                        o_dr_fpadd_st[32*j+16 +: 3] <= cmp3[6*j+3 +: 3];
                end
            end
        end
    end

`ifdef USE_XILINX_FPADD
    // C_LATENCY=2. Select the precision before the shared padding stage.
    reg [127:0] padded;
    always @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) padded <= 0;
        else if (pending[1])
            padded <= format_q[1][1] ? sum32 : format_q[1][0] ? sum16 : 128'd0;
    end
    wire [127:0] selected = padded;
`else
    wire [127:0] selected = format_q[2][1] ? sum32 : format_q[2][0] ? sum16 : 128'd0;
`endif
    reg [127:0] o_result;
    always @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) o_result <= 0;
        else if (pending[2]) o_result <= selected;
    end
    assign o_dr_fpadd_d = o_result;
    assign o_exception_flags = committed[1] ? {{(5*PARAM_DR_FPADD_CNT){1'b0}}, flags32} :
                               committed[0] ? flags16 : {(10*PARAM_DR_FPADD_CNT){1'b0}};
    (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fpadd_d;
    assign dbg_fpadd_d = o_dr_fpadd_d;
endmodule

module fp16_comparator(input wire [15:0] a, b, output wire [2:0] cmp_fp16_result);
    fpadd_compare #(.E(5), .F(10)) cmp(.a(a), .b(b), .code(cmp_fp16_result));
endmodule

module cmp_fp32(input wire [31:0] a, b, output wire [2:0] cmp_fp32_result);
    fpadd_compare #(.E(8), .F(23)) cmp(.a(a), .b(b), .code(cmp_fp32_result));
endmodule

// Preserve the existing encoded priority: NaNs select 001 even for equal
// payloads. Unequal signed zeros and FP32 subnormals fall back to 100.
module fpadd_compare #(parameter E=8, F=23)(
    input wire [E+F:0] a, b,
    output wire [2:0] code
);
    localparam [E+F-1:0] INF = {{E{1'b1}}, {F{1'b0}}};
    wire [E+F-1:0] ma = a[E+F-1:0];
    wire [E+F-1:0] mb = b[E+F-1:0];
    wire nan = (ma > INF) || (mb > INF);
    wire denorm = (F == 23) && ((ma[E+F-1:F] == 0 && |ma[F-1:0]) ||
                                (mb[E+F-1:F] == 0 && |mb[F-1:0]));
    wire both_zero = (ma == 0) && (mb == 0);
    wire less = (a[E+F] != b[E+F]) ? a[E+F] : (a[E+F] ? ma > mb : ma < mb);
    assign code = nan ? 3'b001 : (a == b) ? 3'b010 :
                  (both_zero || denorm) ? 3'b100 : less ? 3'b001 : 3'b100;
endmodule
