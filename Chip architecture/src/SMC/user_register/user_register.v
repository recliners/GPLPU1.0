`timescale 1ns / 1ps
//=========================================================
//File     : user_register.v
//Moudule  : User Register Module
//Author   : Oliver
//Email    :
//Created  : 2025-11-20
//Modified : 2025-11-20
//Version  : v1.0
//=========================================================
//Description:
//  用户寄存器模块
//
//Features:
//  1. 支持多读多写端口（不同时对同一个bank做操作）
//  2. 支持写入和读取流水线
//
//Architecture:
//  - 默认8个独立的BRAM Bank（Bank 0-7）
//  - 4个写端口（Write Port 0-3）
//  - 4个读端口（Read Port 0-3）
//  - 约束：同一时刻，多个端口不能访问同一个Bank
//    * 4个写端口必须访问不同的Bank
//    * 4个读端口必须访问不同的Bank
//    * 写端口和读端口可以同时访问不同的Bank（无冲突）
//    * 如果发生冲突，优先级为：Port 0 > Port 1 > Port 2 > Port 3
//
//Parameters:
//  SMC_ID                     : 片上模块ID
//  PARAM_UR_BYTE_CNT          : 用户寄存器字节数
//  PARAM_UR_WR_PORT_CNT       : 写端口数量
//  PARAM_UR_RD_PORT_CNT       : 读端口数量
//  PARAM_UR_BANK_CNT          : bank_sram 数量（默认 8），相关信号宽度与此一致
//  PARAM_UR_BANK_BIT_NUM      : 寄存器BANK编码位数
//  PARAM_UR_BANK_ADDR_BIT_NUM : 寄存器BANK地址位数
//  PARAM_UR_WRI_PIPE_CNT      : 写入流水线深度
//  PARAM_UR_RDI_PIPE_CNT      : 读取指令流水线深度
//  PARAM_UR_RDO_PIPE_CNT      : 读取数据流水线深度
//
//IO Ports:
//  i_clk              : 时钟信号
//  i_rst_n            : 复位信号，低有效
//  i_smc_id           : 无；使用参数 SMC_ID 与 CRU 内 smc_id_en 比较
//  o_ur_rdata_X       : 读端口X数据输出
//  i_uvr_wdata_X      : 写端口X数据输入
//  i_cru_ur           : 控制寄存器单元输入信号，位域见 i_cru_ur_mapping.md
//
//Dependencies:
//  None
//
//Called by:
//  Top Module
//=========================================================
//Revision History:
//Date        Version    Author      Description
//2025-11-20  v1.0       Oliver      Created file
//=========================================================
`include "fp32_defines.vh"
module user_register #(
    parameter SMC_ID                     = 5'd0,
    parameter PARAM_UR_BYTE_CNT          = 5'd16,
    parameter PARAM_UR_WR_PORT_CNT       = 3'd4,
    parameter PARAM_UR_RD_PORT_CNT      = 3'd4,
    parameter PARAM_UR_BANK_CNT          = 4'd8,   // bank_sram 数量，与相关信号宽度一致
    parameter PARAM_UR_BANK_BIT_NUM     = 2'd3,
    parameter PARAM_UR_BANK_ADDR_BIT_NUM = 4'd8,
    parameter PARAM_UR_WRI_PIPE_CNT     = 1'd0,
    parameter PARAM_UR_RDI_PIPE_CNT     = 1'd0,
    parameter PARAM_UR_RDO_PIPE_CNT     = 1'd0,
    // CRU_UR packed format (per v0.4.12 Table 5-62):
    // - WR port: {ur_we, ur_wbank, ur_waddr, ur_wbe, ur_smc_id_en_w}
    // - RD port: {ur_re, ur_rbank, ur_raddr, ur_smc_id_en_r}
    parameter PARAM_CRU_UR_WIDTH        = 4*(1+PARAM_UR_BANK_BIT_NUM+PARAM_UR_BANK_ADDR_BIT_NUM+PARAM_UR_BYTE_CNT+5) + 4*(1+PARAM_UR_BANK_BIT_NUM+PARAM_UR_BANK_ADDR_BIT_NUM+5)
)(
    input  wire                       i_clk,
    input  wire                       i_rst_n,
    input  wire [PARAM_CRU_UR_WIDTH-1:0] i_cru_ur,   // UR 上行指令寄存器
    `ifdef USE_XILINX_UR_BRAM
    input wire  [14:0]BRAM_PORTA_addr,
    input wire  [127:0]BRAM_PORTA_din,
    output wire [127:0]BRAM_PORTA_dout,
    input wire  BRAM_PORTA_en,
    input wire  [15:0]BRAM_PORTA_we,
    `else
    `endif
    // LDB Asynchronous Access Interfaces (URA)
    input  wire                       i_ura_re,
    input  wire [14:0]                i_ura_raddr,
    output wire [127:0]               o_ura_rdata,
    input  wire [15:0]                i_ura_we,
    input  wire [14:0]                i_ura_waddr,
    input  wire [127:0]               i_ura_wdata,

    input  wire [127:0]               i_uvr_wdata_0,
    input  wire [127:0]               i_uvr_wdata_1,
    input  wire [127:0]               i_uvr_wdata_2,
    input  wire [127:0]               i_uvr_wdata_3,

    output wire [127:0]               o_ur_rdata_0,
    output wire [127:0]               o_ur_rdata_1,
    output wire [127:0]               o_ur_rdata_2,
    output wire [127:0]               o_ur_rdata_3,

    output reg  [PARAM_CRU_UR_WIDTH-1:0] o_cru_ur
);
// ==========================================================================
// 1. 控制信号提取（布局与位宽见 i_cru_ur_mapping.md）
// 写端口：[ur_we, ur_wbank, ur_waddr, ur_wbe, ur_smc_id_en_w] = 33 位
// 读端口：[ur_re, ur_rbank, ur_raddr, ur_smc_id_en_r] = 17 位
// smc_id_en 使能语义：smc_id_en >= SMC_ID 时本 SMC 被该端口指令使能
//
// i_cru_ur 位宽计算（与 PARAM_CRU_UR_WIDTH 一致，无越界）：
//   WR_PORT_WIDTH = 1+BANK_BIT_NUM+BANK_ADDR_BIT_NUM+BYTE_CNT+5 = 33 (默认)
//   RD_PORT_WIDTH = 1+BANK_BIT_NUM+BANK_ADDR_BIT_NUM+5 = 17 (默认)
//   总位宽 = 4*33 + 4*17 = 200 → i_cru_ur[199:0]，o_cru_ur 同宽，赋值未超范围
// ==========================================================================
// 写端口0 [32:0]
wire        w_ur_we_0    = i_cru_ur[0];
wire [2:0]  w_ur_wbank_0 = i_cru_ur[3:1];
wire [7:0]  w_ur_waddr_0 = i_cru_ur[11:4];
wire [15:0] w_ur_wbe_0   = i_cru_ur[27:12];
wire [4:0]  w_ur_smc_id_en_w0 = i_cru_ur[32:28];
wire        w_ur_we_0_eff = w_ur_we_0 && (w_ur_smc_id_en_w0 >= SMC_ID);

// 写端口1 [65:33]
wire        w_ur_we_1    = i_cru_ur[33];
wire [2:0]  w_ur_wbank_1 = i_cru_ur[36:34];
wire [7:0]  w_ur_waddr_1 = i_cru_ur[44:37];
wire [15:0] w_ur_wbe_1   = i_cru_ur[60:45];
wire [4:0]  w_ur_smc_id_en_w1 = i_cru_ur[65:61];
wire        w_ur_we_1_eff = w_ur_we_1 && (w_ur_smc_id_en_w1 >= SMC_ID);

// 写端口2 [98:66]
wire        w_ur_we_2    = i_cru_ur[66];
wire [2:0]  w_ur_wbank_2 = i_cru_ur[69:67];
wire [7:0]  w_ur_waddr_2 = i_cru_ur[77:70];
wire [15:0] w_ur_wbe_2   = i_cru_ur[93:78];
wire [4:0]  w_ur_smc_id_en_w2 = i_cru_ur[98:94];
wire        w_ur_we_2_eff = w_ur_we_2 && (w_ur_smc_id_en_w2 >= SMC_ID);

// 写端口3 [131:99]
wire        w_ur_we_3    = i_cru_ur[99];
wire [2:0]  w_ur_wbank_3 = i_cru_ur[102:100];
wire [7:0]  w_ur_waddr_3 = i_cru_ur[110:103];
wire [15:0] w_ur_wbe_3   = i_cru_ur[126:111];
wire [4:0]  w_ur_smc_id_en_w3 = i_cru_ur[131:127];
wire        w_ur_we_3_eff = w_ur_we_3 && (w_ur_smc_id_en_w3 >= SMC_ID);

// 读端口0 [148:132]
wire        w_ur_re_0    = i_cru_ur[132];
wire [2:0]  w_ur_rbank_0 = i_cru_ur[135:133];
wire [7:0]  w_ur_raddr_0 = i_cru_ur[143:136];
wire [4:0]  w_ur_smc_id_en_r0 = i_cru_ur[148:144];
wire        w_ur_re_0_eff = w_ur_re_0 && (w_ur_smc_id_en_r0 >= SMC_ID);

// 读端口1 [165:149]
wire        w_ur_re_1    = i_cru_ur[149];
wire [2:0]  w_ur_rbank_1 = i_cru_ur[152:150];
wire [7:0]  w_ur_raddr_1 = i_cru_ur[160:153];
wire [4:0]  w_ur_smc_id_en_r1 = i_cru_ur[165:161];
wire        w_ur_re_1_eff = w_ur_re_1 && (w_ur_smc_id_en_r1 >= SMC_ID);

// 读端口2 [182:166]
wire        w_ur_re_2    = i_cru_ur[166];
wire [2:0]  w_ur_rbank_2 = i_cru_ur[169:167];
wire [7:0]  w_ur_raddr_2 = i_cru_ur[177:170];
wire [4:0]  w_ur_smc_id_en_r2 = i_cru_ur[182:178];
wire        w_ur_re_2_eff = w_ur_re_2 && (w_ur_smc_id_en_r2 >= SMC_ID);

// 读端口3 [199:183]
wire        w_ur_re_3    = i_cru_ur[183];
wire [2:0]  w_ur_rbank_3 = i_cru_ur[186:184];
wire [7:0]  w_ur_raddr_3 = i_cru_ur[194:187];
wire [4:0]  w_ur_smc_id_en_r3 = i_cru_ur[199:195];
wire        w_ur_re_3_eff = w_ur_re_3 && (w_ur_smc_id_en_r3 >= SMC_ID);

// ==========================================================================
// 2. pipeline寄存
// ==========================================================================
// 写入流水线寄存
reg         r_we_pipe[0:PARAM_UR_BANK_CNT-1];
reg [7:0]   r_waddr_pipe[0:PARAM_UR_BANK_CNT-1];
reg [15:0]  r_wbe_pipe[0:PARAM_UR_BANK_CNT-1];
reg [127:0] r_wdata_pipe[0:PARAM_UR_BANK_CNT-1];

// 声明为wire类型，用于连续赋值（与 bank_sram 数量一致）
wire [PARAM_UR_BANK_CNT-1:0]   w_bank_ena;
wire [PARAM_UR_BANK_CNT-1:0]   w_bank_enb;
wire [15:0]  w_bank_wbea [0:PARAM_UR_BANK_CNT-1];
wire [7:0]   w_bank_addra [0:PARAM_UR_BANK_CNT-1];
wire [7:0]   w_bank_addrb [0:PARAM_UR_BANK_CNT-1];
wire [127:0] w_bank_dina [0:PARAM_UR_BANK_CNT-1];
wire [127:0] w_bank_doutb [0:PARAM_UR_BANK_CNT-1];

// ==========================================================================
// ILA 调试镜像线：bank3 写口数据/地址（w4f16 上板排错用）。
// MARK_DEBUG+KEEP 保证综合后网名存活，供 u280_debug 探针流程按名抓取。
// ==========================================================================
(* mark_debug = "true", keep = "true" *) wire [31:0] dbg_bank3_dina;
(* mark_debug = "true", keep = "true" *) wire [7:0]  dbg_bank3_addra;

wire [127:0] w_bank3_dina_full;
assign w_bank3_dina_full = w_bank_dina[3];
assign dbg_bank3_dina  = w_bank3_dina_full[31:0];
assign dbg_bank3_addra = w_bank_addra[3];

// ---- 第二轮：bank7 写口全宽 + 读口 rdata_1 ----
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_bank7_dina;
(* mark_debug = "true", keep = "true" *) wire [7:0]   dbg_bank7_addra;
(* mark_debug = "true", keep = "true" *) wire         dbg_bank7_ena;
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_ur_rdata_1;

assign dbg_bank7_dina  = w_bank_dina[7];
assign dbg_bank7_addra = w_bank_addra[7];
assign dbg_bank7_ena   = w_bank_ena[7];
assign dbg_ur_rdata_1  = o_ur_rdata_1;

// ==========================================================================
// 写入流水线寄存逻辑
// 注意：如果多个写端口访问同一个Bank，只有优先级最高的端口生效
// 优先级：Port 0 > Port 1 > Port 2 > Port 3
// 约束：外部应确保4个写端口访问不同的Bank，避免冲突
// ==========================================================================
integer i;
always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        for (i = 0; i < PARAM_UR_BANK_CNT; i = i + 1) begin
            r_we_pipe[i]     <= 1'b0;
            r_waddr_pipe[i]  <= 8'd0;
            r_wbe_pipe[i]    <= 16'd0;
            r_wdata_pipe[i]  <= 128'd0;
        end
    end else begin
        for (i = 0; i < PARAM_UR_BANK_CNT; i = i + 1) begin
            // 优先级：Port 0 > Port 1 > Port 2 > Port 3
            if (w_ur_we_0_eff && (w_ur_wbank_0 == i)) begin
                r_we_pipe[i]     <= w_ur_we_0_eff;
                r_waddr_pipe[i]  <= w_ur_waddr_0;
                r_wbe_pipe[i]    <= w_ur_wbe_0;
                r_wdata_pipe[i]  <= i_uvr_wdata_0;
            end else if (w_ur_we_1_eff && (w_ur_wbank_1 == i)) begin
                r_we_pipe[i]     <= w_ur_we_1_eff;
                r_waddr_pipe[i]  <= w_ur_waddr_1;
                r_wbe_pipe[i]    <= w_ur_wbe_1;
                r_wdata_pipe[i]  <= i_uvr_wdata_1;
            end else if (w_ur_we_2_eff && (w_ur_wbank_2 == i)) begin
                r_we_pipe[i]     <= w_ur_we_2_eff;
                r_waddr_pipe[i]  <= w_ur_waddr_2;
                r_wbe_pipe[i]    <= w_ur_wbe_2;
                r_wdata_pipe[i]  <= i_uvr_wdata_2;
            end else if (w_ur_we_3_eff && (w_ur_wbank_3 == i)) begin
                r_we_pipe[i]     <= w_ur_we_3_eff;
                r_waddr_pipe[i]  <= w_ur_waddr_3;
                r_wbe_pipe[i]    <= w_ur_wbe_3;
                r_wdata_pipe[i]  <= i_uvr_wdata_3;
            end else begin
                r_we_pipe[i]     <= 0;
                r_waddr_pipe[i]  <= 0;
                r_wbe_pipe[i]    <= 0;
                r_wdata_pipe[i]  <= 0;
            end
        end
    end
end
// ==========================================================================
// CRU 读请求在两种存储实现中共用仲裁逻辑，优先级 0 > 1 > 2 > 3。
// 流水模式只寄存地址和使能。空闲拍清除使能，释放 Bank 给 URA。
// ==========================================================================
wire [PARAM_UR_BANK_CNT-1:0] cru_read;
wire [7:0] cru_row [0:PARAM_UR_BANK_CNT-1];
genvar j;
generate
    for (j = 0; j < PARAM_UR_BANK_CNT; j = j + 1) begin : read_request
        wire hit0 = w_ur_re_0_eff && (w_ur_rbank_0 == j);
        wire hit1 = w_ur_re_1_eff && (w_ur_rbank_1 == j);
        wire hit2 = w_ur_re_2_eff && (w_ur_rbank_2 == j);
        wire hit3 = w_ur_re_3_eff && (w_ur_rbank_3 == j);
        wire enable = hit0 | hit1 | hit2 | hit3;
        wire [7:0] row = hit0 ? w_ur_raddr_0 :
                         hit1 ? w_ur_raddr_1 :
                         hit2 ? w_ur_raddr_2 : w_ur_raddr_3;
        if (PARAM_UR_RDI_PIPE_CNT) begin : piped
            reg valid_q;
            reg [7:0] row_q;
            always @(posedge i_clk or negedge i_rst_n) begin
                if (!i_rst_n) begin
                    valid_q <= 1'b0;
                    row_q <= 8'd0;
                end else begin
                    valid_q <= enable;
                    if (enable) row_q <= row;
                end
            end
            assign cru_read[j] = valid_q;
            assign cru_row[j] = row_q;
        end else begin : direct
            assign cru_read[j] = enable;
            assign cru_row[j] = row;
        end
    end
endgenerate

// 每个端口的 {有效位, Bank} 跟随请求流水和同步 RAM 的一拍读延迟。
wire [15:0] read_route = {w_ur_re_3_eff, w_ur_rbank_3, w_ur_re_2_eff, w_ur_rbank_2,
                          w_ur_re_1_eff, w_ur_rbank_1, w_ur_re_0_eff, w_ur_rbank_0};
reg [15:0] route_q, response_q;
always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        route_q <= 16'd0;
        response_q <= 16'd0;
    end else begin
        route_q <= read_route;
        response_q <= PARAM_UR_RDI_PIPE_CNT ? route_q : read_route;
    end
end
wire [2:0] ur_rbank_c0, ur_rbank_c1, ur_rbank_c2, ur_rbank_c3;
wire w_ur_re_0_d, w_ur_re_1_d, w_ur_re_2_d, w_ur_re_3_d;
assign {w_ur_re_3_d, ur_rbank_c3, w_ur_re_2_d, ur_rbank_c2,
        w_ur_re_1_d, ur_rbank_c1, w_ur_re_0_d, ur_rbank_c0} = response_q;

`ifdef USE_XILINX_UR_BRAM

generate
    for (j = 0; j < PARAM_UR_BANK_CNT; j = j + 1) begin : bank_signals
        // BRAM_PORTA decode for this bank (用于 FPGA 上初始化/结果读取，假定与其它通道不并发冲突)
        wire bram_we_en = (BRAM_PORTA_addr[14:12] == j) ? (BRAM_PORTA_en && (|BRAM_PORTA_we)) : 1'b0;
        wire bram_re_en = (BRAM_PORTA_addr[14:12] == j) ? (BRAM_PORTA_en && !(|BRAM_PORTA_we)) : 1'b0;

        // URA decode for this bank
        wire ura_we_en = (i_ura_waddr[14:12] == j) ? (|i_ura_we) : 1'b0;
        wire ura_re_en = (i_ura_raddr[14:12] == j) ? i_ura_re : 1'b0;

        // CRU Write Enable Decode
        wire hit_w0 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_0_eff && (w_ur_wbank_0 == j);
        wire hit_w1 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_1_eff && (w_ur_wbank_1 == j);
        wire hit_w2 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_2_eff && (w_ur_wbank_2 == j);
        wire hit_w3 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_3_eff && (w_ur_wbank_3 == j);
        wire cru_we_en = PARAM_UR_WRI_PIPE_CNT ? r_we_pipe[j] : (hit_w0 | hit_w1 | hit_w2 | hit_w3);

        // 写入控制信号 (BRAM_PORTA / URA / CRU，假定不冲突；BRAM_PORTA 优先用于初始化)
        assign w_bank_ena[j] = bram_we_en | ura_we_en | cru_we_en;
        
        assign w_bank_wbea[j] = bram_we_en ? BRAM_PORTA_we :
                                 cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_wbe_pipe[j] :
            hit_w0 ? w_ur_wbe_0 :
            hit_w1 ? w_ur_wbe_1 :
            hit_w2 ? w_ur_wbe_2 :
            hit_w3 ? w_ur_wbe_3 : 16'd0
        ) : (ura_we_en ? i_ura_we : 16'd0);
        
        assign w_bank_addra[j] = bram_we_en ? BRAM_PORTA_addr[11:4] :
                                  cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_waddr_pipe[j] :
            hit_w0 ? w_ur_waddr_0 :
            hit_w1 ? w_ur_waddr_1 :
            hit_w2 ? w_ur_waddr_2 :
            hit_w3 ? w_ur_waddr_3 : 8'd0
        ) : (ura_we_en ? i_ura_waddr[11:4] : 8'd0);
        
        assign w_bank_dina[j] = bram_we_en ? BRAM_PORTA_din :
                                 cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_wdata_pipe[j] :
            hit_w0 ? i_uvr_wdata_0 :
            hit_w1 ? i_uvr_wdata_1 :
            hit_w2 ? i_uvr_wdata_2 :
            hit_w3 ? i_uvr_wdata_3 : 128'd0
        ) : (ura_we_en ? i_ura_wdata : 128'd0);

        assign w_bank_enb[j] = bram_re_en | cru_read[j] | ura_re_en;
        assign w_bank_addrb[j] = bram_re_en ? BRAM_PORTA_addr[11:4] :
                                 cru_read[j] ? cru_row[j] :
                                 ura_re_en ? i_ura_raddr[11:4] : 8'd0;
    end
endgenerate

`else 

generate
    for (j = 0; j < PARAM_UR_BANK_CNT; j = j + 1) begin : bank_signals
        // URA decode for this bank
        wire ura_we_en = (i_ura_waddr[14:12] == j) ? (|i_ura_we) : 1'b0;
        wire ura_re_en = (i_ura_raddr[14:12] == j) ? i_ura_re : 1'b0;

        // CRU Write Enable Decode
        wire hit_w0 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_0_eff && (w_ur_wbank_0 == j);
        wire hit_w1 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_1_eff && (w_ur_wbank_1 == j);
        wire hit_w2 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_2_eff && (w_ur_wbank_2 == j);
        wire hit_w3 = (!PARAM_UR_WRI_PIPE_CNT) && w_ur_we_3_eff && (w_ur_wbank_3 == j);
        wire cru_we_en = PARAM_UR_WRI_PIPE_CNT ? r_we_pipe[j] : (hit_w0 | hit_w1 | hit_w2 | hit_w3);

        // 写入控制信号 (CRU 与 URA 仲裁，假定不冲突则直接 OR)
        assign w_bank_ena[j] = cru_we_en | ura_we_en;
        
        assign w_bank_wbea[j] = cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_wbe_pipe[j] :
            hit_w0 ? w_ur_wbe_0 :
            hit_w1 ? w_ur_wbe_1 :
            hit_w2 ? w_ur_wbe_2 :
            hit_w3 ? w_ur_wbe_3 : 16'd0
        ) : (ura_we_en ? i_ura_we : 16'd0);
        
        assign w_bank_addra[j] = cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_waddr_pipe[j][7:0] :
            hit_w0 ? w_ur_waddr_0 :
            hit_w1 ? w_ur_waddr_1 :
            hit_w2 ? w_ur_waddr_2 :
            hit_w3 ? w_ur_waddr_3 : 8'd0
        ) : (ura_we_en ? i_ura_waddr[11:4] : 8'd0);
        
        assign w_bank_dina[j] = cru_we_en ? (
            PARAM_UR_WRI_PIPE_CNT ? r_wdata_pipe[j] :
            hit_w0 ? i_uvr_wdata_0 :
            hit_w1 ? i_uvr_wdata_1 :
            hit_w2 ? i_uvr_wdata_2 :
            hit_w3 ? i_uvr_wdata_3 : 128'd0
        ) : (ura_we_en ? i_ura_wdata : 128'd0);

        assign w_bank_enb[j] = cru_read[j] | ura_re_en;
        assign w_bank_addrb[j] = cru_read[j] ? cru_row[j] :
                                 ura_re_en ? i_ura_raddr[11:4] : 8'd0;
    end
endgenerate

`endif

// ==========================================================================
// 4.x BRAM_PORTA Read Data Output (仅 USE_XILINX_UR_BRAM；用于 FPGA 初始化/结果读取)
// ==========================================================================
`ifdef USE_XILINX_UR_BRAM
reg [2:0]   bram_rbank_d;
reg         bram_re_d;
reg [127:0] bram_dout_reg;

always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        bram_rbank_d  <= 3'd0;
        bram_re_d     <= 1'b0;
        bram_dout_reg <= 128'd0;
    end else begin
        bram_rbank_d  <= (BRAM_PORTA_en && !(|BRAM_PORTA_we)) ? BRAM_PORTA_addr[14:12] : bram_rbank_d;
        bram_re_d     <= (BRAM_PORTA_en && !(|BRAM_PORTA_we));
        bram_dout_reg <= bram_re_d ? w_bank_doutb[bram_rbank_d] : bram_dout_reg;
    end
end

assign BRAM_PORTA_dout = bram_re_d ? w_bank_doutb[bram_rbank_d] : bram_dout_reg;
`endif
// ==========================================================================
// 输出选择（先组合输出，再对组合结果打一拍保持）
// 注意：读数据输出不依赖于 smc_id_en，因为流水线中的数据可能来自之前的有效指令
// 注意：由于 memory 读数据延迟一拍，当 PARAM_UR_RDO_PIPE_CNT=0 时，需要使用打拍的 bank 索引
// ==========================================================================
reg [127:0] o_ur_rdata_0_reg;
reg [127:0] o_ur_rdata_1_reg;
reg [127:0] o_ur_rdata_2_reg;
reg [127:0] o_ur_rdata_3_reg;

assign o_ur_rdata_0 = w_ur_re_0_d ? w_bank_doutb[ur_rbank_c0] : o_ur_rdata_0_reg;
assign o_ur_rdata_1 = w_ur_re_1_d ? w_bank_doutb[ur_rbank_c1] : o_ur_rdata_1_reg;
assign o_ur_rdata_2 = w_ur_re_2_d ? w_bank_doutb[ur_rbank_c2] : o_ur_rdata_2_reg;
assign o_ur_rdata_3 = w_ur_re_3_d ? w_bank_doutb[ur_rbank_c3] : o_ur_rdata_3_reg;

always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        o_ur_rdata_0_reg <= 128'b0;
        o_ur_rdata_1_reg <= 128'b0;
        o_ur_rdata_2_reg <= 128'b0;
        o_ur_rdata_3_reg <= 128'b0;
    end else begin
        o_ur_rdata_0_reg <= o_ur_rdata_0;
        o_ur_rdata_1_reg <= o_ur_rdata_1;
        o_ur_rdata_2_reg <= o_ur_rdata_2;
        o_ur_rdata_3_reg <= o_ur_rdata_3;
    end
end

always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        o_cru_ur <= {PARAM_CRU_UR_WIDTH{1'b0}};
    end else begin
        o_cru_ur <= i_cru_ur;
    end
end

// ==========================================================================
// 4. 实例化BRAM BANK
// 每个Bank是独立的BRAM，支持同时读写（通过不同的端口）
// 注意：每个Bank在同一时刻只能被一个写端口和一个读端口访问
// ==========================================================================
genvar x;
generate
    for (x = 0; x < PARAM_UR_BANK_CNT; x = x + 1) begin : bram_bank_inst
    `ifdef USE_XILINX_UR_BRAM
        bank_sram_xilinx u_bank_sram (
            .clka(i_clk),
            .ena(w_bank_ena[x]),
            .wea(w_bank_wbea[x]),
            .addra(w_bank_addra[x]),
            .dina(w_bank_dina[x]),
            .douta(),
            .clkb(i_clk),
            .enb(w_bank_enb[x]),
            .web(16'b0),
            .addrb(w_bank_addrb[x]),
            .dinb(128'b0),
            .doutb(w_bank_doutb[x])
        );  
    `else 
        bank_sram u_bank_sram (
            .clk      (i_clk),
            .ena      (w_bank_ena[x]),      // 写使能（来自4个写端口的仲裁结果）
            .enb      (w_bank_enb[x]),      // 读使能（来自4个读端口的仲裁结果）
            .wea      (w_bank_wbea[x]),     // 写字节使能
            .addra    (w_bank_addra[x]),    // 写地址
            .addrb    (w_bank_addrb[x]),    // 读地址
            .dina     (w_bank_dina[x]),     // 写数据
            .doutb    (w_bank_doutb[x])     // 读数据
        );

    `endif
    end
endgenerate



// ==========================================================================
// 5. URA Read Data Output (LDB 异步读取通道输出)
// ==========================================================================
reg [2:0] ura_rbank_d;
reg       ura_re_d;
reg [127:0] o_ura_rdata_reg;

always @(posedge i_clk or negedge i_rst_n) begin
    if (!i_rst_n) begin
        ura_rbank_d <= 3'd0;
        ura_re_d <= 1'b0;
        o_ura_rdata_reg <= 128'd0;
    end else begin
        ura_rbank_d <= i_ura_re ? i_ura_raddr[14:12] : ura_rbank_d;
        ura_re_d <= i_ura_re;
        o_ura_rdata_reg <= o_ura_rdata;
    end
end
assign o_ura_rdata = ura_re_d ? w_bank_doutb[ura_rbank_d] : o_ura_rdata_reg;

endmodule
