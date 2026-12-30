//=========================================================================//
// Project  : inttofp
// File     : inttofp.v
// Module   : inttofp
// Author   : cypher
// Modified : 2025-12-4  
// Version  : 0.28
//=========================================================================//
// Description:
// 整数转浮点类型转换模块，支持多种数据格式转换
//
// Features:
// - 支持16/32位整数到16/32位浮点转换
// - 支持有符号和无符号整数
// - 支持高低位选择
// - 支持SMC架构
//
//=========================================================================//

`include "smi_iq_cru_widths.vh"

module inttofp  #(
    parameter SMC_ID = 0                // SMC ID for this module
)(
    input  wire        i_clk,
    input  wire        i_rst_n,
    input  wire [127:0] i_dvr_inttofp_s,
    input  wire `W_RANGE(`CRU_INTTOFP_W) i_cru_inttofp,
    output reg  [127:0] o_dr_inttofp_d,
    output reg  `W_RANGE(`CRU_INTTOFP_W) o_cru_inttofp_o
);

    //=========================================================================
    // 微指令字段解码
    //=========================================================================
    wire [4:0] w_smc_id_en   = i_cru_inttofp[10:6];
    wire valid = i_cru_inttofp[0] && (SMC_ID[4:0] <= w_smc_id_en);
    wire src32 = i_cru_inttofp[1];
    wire dst32 = i_cru_inttofp[2];
    wire is_signed = i_cru_inttofp[3];
    wire src_high = i_cru_inttofp[4];
    wire dst_high = i_cru_inttofp[5];

    // The instruction always advances one SMC, even when this SMC is masked.
    always @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) o_cru_inttofp_o <= 0;
        else          o_cru_inttofp_o <= i_cru_inttofp;
    end

    // Four word lanes. The wide converter handles both 32-bit source modes,
    // either selected half for FP32, and the low half for packed FP16.
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : g_lane
            wire [31:0] src = valid ? i_dvr_inttofp_s[32*g +: 32] : 32'd0;
            wire [15:0] selected = (dst32 && src_high) ? src[31:16] : src[15:0];
            wire [31:0] extended = {{16{is_signed && selected[15]}}, selected};
            wire [31:0] single_result;
            wire [15:0] half_result, upper_result;
            inttofp_lane u_wide (
                .i_in(src32 ? src : extended), .i_is_signed(is_signed),
                .fp32(single_result), .fp16(half_result)
            );
            int2fp16 u_upper (
                .i_in((!src32 && !dst32) ? src[31:16] : 16'd0),
                .i_is_signed(is_signed), .o_out(upper_result)
            );

            // Narrowing writes one half only. Preserve the other half across
            // back-to-back instructions, including masked and invalid cycles.
            always @(posedge i_clk or negedge i_rst_n) begin
                if (!i_rst_n) begin
                    o_dr_inttofp_d[32*g +: 32] <= 32'd0;
                end else if (valid) begin
                    if (dst32)
                        o_dr_inttofp_d[32*g +: 32] <= single_result;
                    else if (!src32)
                        o_dr_inttofp_d[32*g +: 32] <= {upper_result, half_result};
                    else if (dst_high)
                        o_dr_inttofp_d[32*g+16 +: 16] <= half_result;
                    else
                        o_dr_inttofp_d[32*g +: 16] <= half_result;
                end
            end
        end
    endgenerate
endmodule
