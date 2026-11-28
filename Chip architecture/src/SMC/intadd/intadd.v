`timescale 1ns / 1ps
`include "smi_iq_cru_widths.vh"

module intadd #(
    parameter SMC_ID = 0                // SMC ID for this module
)(
    input         clk,
    input         rst_n,
    input  [127:0] src_reg0,
    input  [127:0] src_reg1,
    input  [127:0] src_reg2,
    input  `W_RANGE(`CRU_INTADD_W)  cru_intadd,
    output reg [127:0] dst_reg0,
    output reg [127:0] dst_reg1,
    output reg [127:0] st,          // 状态寄存器
    output reg `W_RANGE(`CRU_INTADD_W)  o_cru_intadd
);
/*
    // 从 cru_intadd 解码各字段（位顺序已反转）
    wire        inst_valid   = cru_intadd[0];
    wire        sign_d       = cru_intadd[1];
    wire        sign_s2      = cru_intadd[2];
    wire        sign_s1      = cru_intadd[3];
    wire        sign_s0      = cru_intadd[4];
    wire [1:0]  precision_s2 = cru_intadd[6:5];
    wire [1:0]  precision_s1 = cru_intadd[8:7];
    wire [1:0]  precision_s0 = cru_intadd[10:9];
    wire        update_st    = cru_intadd[11];
*/

    wire [4:0]  smc_id_en    = cru_intadd[17:13];
    wire        inst_valid   = cru_intadd[0];
    wire [1:0]  precision_s0 = cru_intadd[2:1];
    wire [1:0]  precision_s1 = cru_intadd[4:3];
    wire [1:0]  precision_s2 = cru_intadd[6:5];
    wire        sign_s0      = cru_intadd[7];
    wire        sign_s1      = cru_intadd[8];
    wire        sign_s2      = cru_intadd[9];
    wire        sign_d       = cru_intadd[10];
    wire        update_st    = cru_intadd[11];
    wire        sub_en       = cru_intadd[12];  // 减法使能：1=减法，0=加法
    wire        inst_valid_eff = inst_valid && (SMC_ID[4:0] <= smc_id_en);
    wire [127:0] src_reg0_gated = inst_valid_eff ? src_reg0 : 128'd0;
    wire [127:0] src_reg1_gated = inst_valid_eff ? src_reg1 : 128'd0;
    wire [127:0] src_reg2_gated = inst_valid_eff ? src_reg2 : 128'd0;
    wire         sign_s0_gated  = inst_valid_eff ? sign_s0 : 1'b0;
    wire         sign_s1_gated  = inst_valid_eff ? sign_s1 : 1'b0;
    wire         sign_s2_gated  = inst_valid_eff ? sign_s2 : 1'b0;
    wire         sign_d_gated   = inst_valid_eff ? sign_d : 1'b0;
    wire         sub_en_gated   = inst_valid_eff ? sub_en : 1'b0;
    
    // 模块输出（add8/add32 根据 sub_en 执行加法或减法）
    wire [127:0] add8_dst0, add8_dst1;
    wire [127:0] add32_dst, add32_st;

    // add8/add32 模块实例化（支持加法和减法）
    add8 add8_unit (
        .src0(src_reg0_gated),
        .src1(src_reg1_gated),
        .src2(src_reg2_gated),
        .sign_s0(sign_s0_gated),
        .sign_s1(sign_s1_gated),
        .sign_s2(sign_s2_gated),
        .i_sign_d(sign_d_gated),
        .sub_en(sub_en_gated),      // inst无效时强制输入为0以降功耗
        .dst0(add8_dst0),
        .dst1(add8_dst1)
    );
    
    add32 add32_unit (
        .src0(src_reg0_gated),
        .src1(src_reg1_gated),
        .sign_s0(sign_s0_gated),
        .sign_s1(sign_s1_gated),
        .i_sign_d(sign_d_gated),
        .sub_en(sub_en_gated),      // inst无效时强制输入为0以降功耗
        .dst(add32_dst),
        .st(add32_st)
    );

    // 状态寄存器
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= 128'd0;
        end else if (inst_valid_eff && update_st) begin
            if (precision_s0 == 2'b11 && precision_s1 == 2'b11) begin
                st <= add32_st; // 32bit模式（add32根据sub_en执行加法或减法）
            end else begin
                st <= st;  // 其他模式
            end
        end
        // 当update_st为0或inst_valid为0时，保持st_reg的当前值
        else begin
            st <= st;
        end
    end

    //align st and dst_reg0 dst_reg1    -zhuzl 20251027
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dst_reg0    <= 128'd0;
            dst_reg1    <= 128'd0;
        end else if(inst_valid_eff && precision_s0 == 2'b00 && precision_s1 == 2'b00 && precision_s2 == 2'b00) begin
            dst_reg0    <= add8_dst0;  // add8根据sub_en执行加法或减法
            dst_reg1    <= add8_dst1;
        end else if(inst_valid_eff && precision_s0 == 2'b11 && precision_s1 == 2'b11) begin
            dst_reg0    <= add32_dst;  // add32根据sub_en执行加法或减法
            dst_reg1    <= 128'd0;
        end else begin
            dst_reg0    <= dst_reg0;
            dst_reg1    <= dst_reg1;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_cru_intadd    <= 18'd0;
        end else begin
            o_cru_intadd    <= cru_intadd;
        end
    end



    // 数据输出选择
    // assign dst_reg0 = (inst_valid && precision_s0 == 2'b00 && precision_s1 == 2'b00 && precision_s2 == 2'b00)
    //                   ? add8_dst0 :
    //                   (inst_valid && precision_s0 == 2'b11 && precision_s1 == 2'b11)
    //                   ? add32_dst : 128'd0;

    // assign dst_reg1 = (inst_valid && precision_s0 == 2'b00 && precision_s1 == 2'b00 && precision_s2 == 2'b00)
    //                   ? add8_dst1 : 128'd0;

endmodule
