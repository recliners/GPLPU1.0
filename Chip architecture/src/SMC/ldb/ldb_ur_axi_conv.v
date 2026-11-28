//=========================================================================
// Project:     AIACC
// File:        ldb_ur_axi_conv.v
// Module:      ldb_ur_axi_conv
// Author:      zhuzhenglong
// Email:       zhuzhenglong@inchitech.com
// Created:     2025-11-6
// Modified:    2025-11-6
// Version:     v0.1
//=========================================================================

// Description:
// Convert the user register interface to the AXI interface

// Parameters:
// - UR_BYTE_CNT  : Byte valid flag
// - DATA_WIDTH   : Data bus width in bits (default: 128)
// - ADDR_WIDTH   : Address bus width in bits (default: 40)
// - INTLV_STEP   : SMC interleave step

//=========================================================================
// Revision History:
// v0.1 - 2025-11-6  - Initial version
//
//=========================================================================
`timescale 1ns/1ps
module ldb_ur_axi_conv#( parameter DATA_WIDTH                     = 128,
                     parameter ADDR_WIDTH                     = 40,
                     parameter UR_BYTE_CNT                    = DATA_WIDTH/8,
                     parameter UR_ADDR_WIDTH                  = 15,
                     parameter UR_INTERFACE_ADDR_WIDTH        = 15,
                     parameter AXI_ID_WIDTH                   = 3,
                     parameter PARAM_UR_BYTE_CNT              = 16,
                     parameter PARAM_OUTSTANDING_INST_NUM     = 4,
                     parameter PARAM_AXI_EN                   = 1
    ) (
    input                           clk,
    input                           rst_n,

    //axi side signal
    output reg [AXI_ID_WIDTH-1:0]   o_mid,
    output reg [ADDR_WIDTH-1:0]     o_maddr,
    output reg                      o_mread,
    output reg                      o_mwrite,
    output reg [3:0]                o_mlen,
    output reg [2:0]                o_msize,
    output reg [1:0]                o_mburst,
    output reg [3:0]                o_mcache,
    output reg [2:0]                o_mprot,
    input                           i_saccept,
    input                           i_svalid,
    input                           i_slast,
    input      [DATA_WIDTH-1:0]     i_sdata,
    input      [2:0]                i_sresp,
    output reg                      o_mready,

    //ur side signal
    output reg [UR_BYTE_CNT-1:0]    ur_we,        
    output reg [UR_INTERFACE_ADDR_WIDTH-1:0]  ur_waddr, 
    output reg [DATA_WIDTH-1:0]     ur_wdata,

    //micro instruction
    input      [55:0]               cru_ldb_i,
    output reg [55:0]               cru_ldb_o,
    input      [103:0]              cru_ldbaxi_i,
    output reg [103:0]              cru_ldbaxi_o,
    input      [5:0]                crd_ldb_i,
    output reg [5:0]                crd_ldb_o,
    input      [6:0]                crd_ldbaxi_i,
    output reg [6:0]                crd_ldbaxi_o,

    input      [4:0]                smc_id,
    
    //AXI-Stream Master
    output reg                      axism_m_tvalid,
    input                           axism_m_tready,
    output reg [DATA_WIDTH-1:0]     axism_m_tdata,
    output reg [UR_BYTE_CNT-1:0]    axism_m_tstrb,
    output reg [UR_BYTE_CNT-1:0]    axism_m_tkeep,
    output reg                      axism_m_tlast,
    output reg [1:0]                axism_m_tid,
    output reg [3:0]                axism_m_tdest,
    output reg [DATA_WIDTH-1:0]     axism_m_tuser,

    //AXI-Stream Slave
    input                           axism_s_tvalid,
    output reg                      axism_s_tready,
    input [DATA_WIDTH-1:0]          axism_s_tdata,
    input [UR_BYTE_CNT-1:0]         axism_s_tstrb,
    input [UR_BYTE_CNT-1:0]         axism_s_tkeep,
    input                           axism_s_tlast,
    input [1:0]                     axism_s_tid,
    input [3:0]                     axism_s_tdest,
    input [DATA_WIDTH-1:0]          axism_s_tuser,

    // 2026-10-31 BAD-A 主口瘫痪诊断（v8 探针）：状态/sticky err 观测口，纯输出无功能影响
    output wire [4:0]                    o_dbg_ldbaxi_state,
    output wire [4:0]                    o_dbg_ldb_state,
    output wire                          o_dbg_axi_err_sticky

    // input                           axi_err    
);

localparam  LDBAXI_IDLE                = 5'b0_0001;
localparam  LDBAXI_WAIT_SACCEPT        = 5'b0_0010;
localparam  LDBAXI_RECV_DATA           = 5'b0_0100;
localparam  LDBAXI_DONE                = 5'b1_0000;

localparam  LDB_IDLE                   = 5'b0_0001;
localparam  LDB_RECV_DATA              = 5'b0_0100;
localparam  LDB_DONE                   = 5'b1_0000;

localparam  ARRAY_DEPTH                = 64;
localparam  AXI_SLVERR_R               = 3'd4;
// 2026-10-31 修正：GM sresp 编码 = {axi_resp[1:0], 是写}（DW_axi_gm_core.v 实证），
// 读 DECERR = 6。旧值 7 是写 DECERR 编码，读通道永不出现 → DECERR 读错判漏（err_ldbaxi 不拉）。
localparam  AXI_DECERR_R               = 3'd6;

reg                                    i_svalid_F;
reg  [DATA_WIDTH-1:0]                  i_sdata_F;

reg  [3:0]                             r_const_value_4bit;
reg  [7:0]                             r_const_value_8bit;
reg  [15:0]                            r_const_value_16bit;
reg  [31:0]                            r_const_value_32bit;

reg  [4:0]                             r_ldb_current_state;
reg  [4:0]                             r_ldb_next_state;
reg  [4:0]                             r_ldbaxi_current_state;
reg  [4:0]                             r_ldbaxi_next_state;

reg                                    r_micro_inst_ldb_u_valid;
reg  [14:0]                            r_micro_inst_ldb_u_ur_addr;
reg  [7:0]                             r_micro_inst_ldb_u_ur_wr_line_cnt;
reg  [8:0]                             r_micro_inst_ldb_u_line_byte_cnt;
reg  [5:0]                             r_micro_inst_ldb_u_line_stride;
reg  [5:0]                             r_micro_inst_ldb_u_const;
reg                                    r_micro_inst_ldb_u_pre_fill;
reg                                    r_micro_inst_ldb_u_post_fill;
reg  [3:0]                             r_micro_inst_ldb_u_inst_id;
reg  [4:0]                             r_micro_inst_ldb_u_smc_id_en;

// v9 (2026-11-02) §27 加固：合并槽溢出粘滞 err（正常在途 ≤4，置位即异常）
reg                                    r_err_crd_ldb_ovf;
reg                                    r_err_crd_ldbaxi_ovf;
(* mark_debug = "true", keep = "true" *) wire dbg_err_crd_ldb_ovf;
(* mark_debug = "true", keep = "true" *) wire dbg_err_crd_ldbaxi_ovf;
assign dbg_err_crd_ldb_ovf    = r_err_crd_ldb_ovf;
assign dbg_err_crd_ldbaxi_ovf = r_err_crd_ldbaxi_ovf;
reg                                    r_micro_inst_ldb_d_valid;
reg                                    r_micro_inst_ldb_d_done;
reg  [3:0]                             r_micro_inst_ldb_d_inst_id;

reg                                    r_micro_inst_ldbaxi_u_valid;
reg  [3:0]                             r_micro_inst_ldbaxi_u_first_byte_strb;
reg  [3:0]                             r_micro_inst_ldbaxi_u_last_byte_strb;
reg  [3:0]                             r_micro_inst_ldbaxi_u_brst;
reg  [ADDR_WIDTH-1:0]                  r_micro_inst_ldbaxi_u_gr_base_addr;   // outside sram addr
reg  [ADDR_WIDTH-1:0]                  r_micro_inst_ldbaxi_u_gr_intlv_addr;
reg  [3:0]                             r_micro_inst_ldbaxi_u_inst_id;
reg  [4:0]                             r_micro_inst_ldbaxi_u_smc_id_en;
reg  [1:0]                             r_micro_inst_ldbaxi_u_tid;
reg                                    r_micro_inst_ldbaxi_d_valid;
reg                                    r_micro_inst_ldbaxi_d_done;
reg  [3:0]                             r_micro_inst_ldbaxi_d_inst_id;
reg                                    r_micro_inst_ldbaxi_d_err;

wire                                   w_micro_inst_ldb_u_valid;
wire [14:0]                            w_micro_inst_ldb_u_ur_addr;
wire [7:0]                             w_micro_inst_ldb_u_ur_wr_line_cnt;
wire [8:0]                             w_micro_inst_ldb_u_line_byte_cnt;
wire [5:0]                             w_micro_inst_ldb_u_line_stride;
wire [5:0]                             w_micro_inst_ldb_u_const;
wire                                   w_micro_inst_ldb_u_pre_fill;
wire                                   w_micro_inst_ldb_u_post_fill;
wire [3:0]                             w_micro_inst_ldb_u_inst_id;
wire [4:0]                             w_micro_inst_ldb_u_smc_id_en;
wire                                   w_micro_inst_ldb_d_valid;
wire                                   w_micro_inst_ldb_d_done;
wire [3:0]                             w_micro_inst_ldb_d_inst_id;

wire                                   w_micro_inst_ldbaxi_u_valid;
wire [3:0]                             w_micro_inst_ldbaxi_u_first_byte_strb;
wire [3:0]                             w_micro_inst_ldbaxi_u_last_byte_strb;
wire [3:0]                             w_micro_inst_ldbaxi_u_brst;
wire [ADDR_WIDTH-1:0]                  w_micro_inst_ldbaxi_u_gr_base_addr;   // outside sram addr
wire [ADDR_WIDTH-1:0]                  w_micro_inst_ldbaxi_u_gr_intlv_addr;
wire [3:0]                             w_micro_inst_ldbaxi_u_inst_id;
wire [4:0]                             w_micro_inst_ldbaxi_u_smc_id_en;
wire [1:0]                             w_micro_inst_ldbaxi_u_tid;
wire                                   w_micro_inst_ldbaxi_d_valid;
wire                                   w_micro_inst_ldbaxi_d_done;
wire [3:0]                             w_micro_inst_ldbaxi_d_inst_id;
wire                                   w_micro_inst_ldbaxi_d_err;

wire [12:0]                            w_wr_ur_line_sum;    //need write UR line sum
reg  [12:0]                            r_wr_ur_line_sum;    //need write UR line sum
wire [5:0]                             w_sum_line_per_line;
reg  [5:0]                             r_sum_line_per_line;
reg  [5:0]                             r_wr_ur_per_line_cnt;
reg  [12:0]                            r_wr_ur_line_cnt;

wire                                   axi_err;

wire [15:0]                            w_first_mwstrb;
wire [15:0]                            w_last_mwstrb;
reg  [3:0]                             r_burst_send_len;
reg  [ADDR_WIDTH-1:0]                  r_ddr_base_addr;       //outside ram base address
reg  [UR_INTERFACE_ADDR_WIDTH-1:0]     r_ur_waddr;    //LDB data send to UR
wire [UR_INTERFACE_ADDR_WIDTH-1:0]     w_shift_line_stride;
reg  [5:0]                             r_axism_s_recv_byte_sum;
reg  [5:0]                             r_axism_s_residue_byte_sum=0;
reg  [5:0]                             r_axism_s_residue_byte_sum_F;
wire [UR_BYTE_CNT-1:0]                 w_axism_s_valid_byte;
wire [4:0]                             w_ur_send_byte_sum;
wire [9:0]                             w_send_byte_plus_pad_per_line;
reg  [9:0]                             r_send_byte_plus_pad_per_line;
reg  [7:0]                             r_data_array [ARRAY_DEPTH-1:0];
reg  [5:0]                             r_array_head_post;
reg  [5:0]                             r_array_tail_post;    //low address
reg  [7:0]                             r_axism_s_tdata_array [15:0];
// reg  [DATA_WIDTH*2-1:0]                r_axi_use_intf_data_first;
reg  [DATA_WIDTH-1:0]                  r_axi_use_intf_data_other;
wire [DATA_WIDTH*2-1:0]                w_axi_use_intf_data;
reg  [4:0]                             r_ur_send_byte_first_sum;
reg  [4:0]                             r_ur_send_byte_first_sum_lck;
reg  [4:0]                             r_ur_send_byte_last_sum;
reg  [4:0]                             r_ur_send_byte_last_sum_lck;
wire [8:0]                             w_sum_line_per_line_tmp;

reg  [UR_ADDR_WIDTH-1:0]               r_stride_base_addr;

reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldb_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldb_done;
reg  [3:0]                             r_upstream_smc_ldb_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldb_busy;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldb_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldb_done;
reg  [3:0]                             r_current_smc_ldb_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldb_busy;

reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldbaxi_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldbaxi_done;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldbaxi_err;
reg  [3:0]                             r_upstream_smc_ldbaxi_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_ldbaxi_busy;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldbaxi_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldbaxi_done;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldbaxi_err;
reg  [3:0]                             r_current_smc_ldbaxi_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_ldbaxi_busy;

reg  [55:0]                            r_ldb_inst_array [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [103:0]                           r_ldbaxi_inst_array [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [2:0]                             r_ldb_rd_cnt;
reg  [2:0]                             r_ldb_wr_cnt;
reg  [2:0]                             r_ldbaxi_rd_cnt;
reg  [2:0]                             r_ldbaxi_wr_cnt;

wire                                   w_ldb_array_empty;
wire                                   w_ldbaxi_array_empty;

assign w_ldb_array_empty                     = (r_ldb_rd_cnt == r_ldb_wr_cnt);
assign w_ldbaxi_array_empty                  = (r_ldbaxi_rd_cnt == r_ldbaxi_wr_cnt);

//restore instruction of ldb and ldbaxi
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_ldb_wr_cnt                                   <= 3'd0;
        r_ldbaxi_wr_cnt                                <= 3'd0;
    end else begin
        if(cru_ldb_i[0]) begin
            r_ldb_wr_cnt                               <= r_ldb_wr_cnt + 3'd1;
            r_ldb_inst_array[r_ldb_wr_cnt[1:0]]        <= cru_ldb_i;
        end

        if(cru_ldbaxi_i[0]) begin
            r_ldbaxi_wr_cnt                            <= r_ldbaxi_wr_cnt + 3'd1;
            r_ldbaxi_inst_array[r_ldbaxi_wr_cnt[1:0]]  <= cru_ldbaxi_i;
        end
    end
end

// ============================================================================
// v11 (2026-11-03 §35 修复⑥): 引擎侧异常粘滞（纯观测，不改行为）
//   pop_invalid: 弹出条目的 valid(bit0)=0 —— queen 发射位0腐蚀（V-a′ 主嫌疑机制）
//                若在引擎写闸门处被采成 0 则整写被跳过、此处看不到；此处捕获的是
//                "写进了但 bit0 后续被污染/指针错位" 的另一类落点。两路互补。
//   array_full : 4 深环形满时又来写（无条件覆盖最旧槽 = 指令丢失）。
//   四路粘滞全部 mark_debug，挂死态一次 ILA 捕获定段。
// ============================================================================
wire w_ldb_array_full;
wire w_ldbaxi_array_full;
assign w_ldb_array_full    = (r_ldb_wr_cnt[1:0]    == r_ldb_rd_cnt[1:0])    && (r_ldb_wr_cnt[2]    != r_ldb_rd_cnt[2]);
assign w_ldbaxi_array_full = (r_ldbaxi_wr_cnt[1:0] == r_ldbaxi_rd_cnt[1:0]) && (r_ldbaxi_wr_cnt[2] != r_ldbaxi_rd_cnt[2]);

(* mark_debug = "true", keep = "true" *) reg r_err_ldb_pop_invalid;
(* mark_debug = "true", keep = "true" *) reg r_err_ldbaxi_pop_invalid;
(* mark_debug = "true", keep = "true" *) reg r_err_ldb_array_full;
(* mark_debug = "true", keep = "true" *) reg r_err_ldbaxi_array_full;

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_err_ldb_pop_invalid     <= 1'b0;
        r_err_ldbaxi_pop_invalid  <= 1'b0;
        r_err_ldb_array_full      <= 1'b0;
        r_err_ldbaxi_array_full   <= 1'b0;
    end else begin
        if(cru_ldb_i[0]    && w_ldb_array_full)
            r_err_ldb_array_full      <= 1'b1;
        if(cru_ldbaxi_i[0] && w_ldbaxi_array_full)
            r_err_ldbaxi_array_full   <= 1'b1;

        // q27: IDLE 弹出但 entry[0]=0（FSM 走 else 静默吞：o_mread=0，rd_cnt 照样+1）
        if((r_ldbaxi_current_state == LDBAXI_IDLE) && !w_ldbaxi_array_empty
           && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id)
           && !r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][0])
            r_err_ldbaxi_pop_invalid  <= 1'b1;

        // q26: IDLE 弹出但 entry[0]=0（FSM 本就无 valid 检查，直接装载工作寄存器消费）
        if((r_ldb_current_state == LDB_IDLE) && !w_ldb_array_empty
           && (w_micro_inst_ldb_u_smc_id_en >= smc_id)
           && !r_ldb_inst_array[r_ldb_rd_cnt[1:0]][0])
            r_err_ldb_pop_invalid     <= 1'b1;
    end
end

// ============================================================================
// v11 (2026-11-03 §35.5①): 引擎侧逐 AR 记录（与 smi_top dbg_smi_q27_issue 对拍）
//   pop_evt=1 而 entry_vld=0 → 静默吞条目（本拍 rd_cnt+1 但 o_mread 不起）；
//   pop_evt=1 & entry_vld=1 & o_mread=1 → 正常 AR 发射，o_mlen=brst、inst_id=重编号 id。
// ============================================================================
(* mark_debug = "true", keep = "true" *) wire [18:0] dbg_ldbaxi_ar;
assign dbg_ldbaxi_ar = {r_err_ldbaxi_pop_invalid,                                     // [18]
                        r_err_ldbaxi_array_full,                                      // [17]
                        (r_ldbaxi_current_state == LDBAXI_IDLE) && !w_ldbaxi_array_empty
                            && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id),           // [16]    pop_evt
                        r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][0],                 // [15]    entry_vld
                        o_mread,                                                      // [14]    AR 发射
                        o_mlen,                                                       // [13:10] AR brst
                        w_micro_inst_ldbaxi_u_inst_id,                                // [9:6]   弹出 id
                        r_ldbaxi_rd_cnt,                                              // [5:3]
                        r_ldbaxi_wr_cnt};                                             // [2:0]

// v11: q26(LDB) 侧弹出记录（消费端对拍：q27 缺首槽小 AR → q26 供给模式变形在此可见）
(* mark_debug = "true", keep = "true" *) wire [13:0] dbg_ldb_pop;
assign dbg_ldb_pop = {r_err_ldb_pop_invalid,                                          // [13]
                      r_err_ldb_array_full,                                           // [12]
                      (r_ldb_current_state == LDB_IDLE) && !w_ldb_array_empty
                          && (w_micro_inst_ldb_u_smc_id_en >= smc_id),                // [11]    pop_evt
                      r_ldb_inst_array[r_ldb_rd_cnt[1:0]][0],                         // [10]    entry_vld
                      w_micro_inst_ldb_u_inst_id,                                     // [9:6]
                      r_ldb_rd_cnt,                                                   // [5:3]
                      r_ldb_wr_cnt};                                                  // [2:0]

// v11 (2026-11-03 G.5，降权为证伪组): residue 账目三元组——§33 R-RES 假说的直接读数
(* mark_debug = "true", keep = "true" *) wire [16:0] dbg_ldb_residue;
assign dbg_ldb_residue = {r_axism_s_residue_byte_sum_F,                               // [16:11] 账面余量
                          r_axism_s_recv_byte_sum,                                    // [10:5]  本拍收
                          w_ur_send_byte_sum};                                        // [4:0]   本拍发

assign axi_err                                   = ((i_sresp == AXI_SLVERR_R) || (i_sresp == AXI_DECERR_R));

assign w_micro_inst_ldb_u_valid                  = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][0] && (r_ldb_current_state == LDB_IDLE) && (!w_ldb_array_empty);
assign w_micro_inst_ldb_u_ur_addr                = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][15:1];
assign w_micro_inst_ldb_u_ur_wr_line_cnt         = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][23:16];
assign w_micro_inst_ldb_u_line_byte_cnt          = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][32:24];
assign w_micro_inst_ldb_u_line_stride            = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][38:33];
assign w_micro_inst_ldb_u_const                  = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][44:39];
assign w_micro_inst_ldb_u_pre_fill               = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][45];
assign w_micro_inst_ldb_u_post_fill              = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][46];
assign w_micro_inst_ldb_u_inst_id                = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][50:47];
assign w_micro_inst_ldb_u_smc_id_en              = r_ldb_inst_array[r_ldb_rd_cnt[1:0]][55:51];

assign w_micro_inst_ldb_d_valid                  = crd_ldb_i[0];
assign w_micro_inst_ldb_d_done                   = crd_ldb_i[1];
assign w_micro_inst_ldb_d_inst_id                = crd_ldb_i[5:2];

assign w_sum_line_per_line_tmp                   = w_micro_inst_ldb_u_ur_addr[3:0] + w_micro_inst_ldb_u_line_byte_cnt;
assign w_sum_line_per_line                       = w_sum_line_per_line_tmp[8:4] + 6'd1;
// assign w_sum_line_per_line                       = {w_micro_inst_ldb_u_ur_addr[3:0] + w_micro_inst_ldb_u_line_byte_cnt}[8:4] + 6'd1;
assign w_wr_ur_line_sum                          = w_micro_inst_ldb_u_ur_wr_line_cnt * w_sum_line_per_line;
assign w_shift_line_stride                       = (r_micro_inst_ldb_u_line_stride << 4);
assign w_micro_inst_ldbaxi_u_valid               = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][0] && (r_ldbaxi_current_state == LDBAXI_IDLE);
assign w_micro_inst_ldbaxi_u_first_byte_strb     = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][4:1];
assign w_micro_inst_ldbaxi_u_last_byte_strb      = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][8:5];
assign w_micro_inst_ldbaxi_u_brst                = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][12:9];
assign w_micro_inst_ldbaxi_u_gr_base_addr        = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][52:13];
assign w_micro_inst_ldbaxi_u_gr_intlv_addr       = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][92:53];
assign w_micro_inst_ldbaxi_u_inst_id             = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][96:93];
assign w_micro_inst_ldbaxi_u_smc_id_en           = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][101:97];
assign w_micro_inst_ldbaxi_u_tid                 = r_ldbaxi_inst_array[r_ldbaxi_rd_cnt[1:0]][103:102];
assign w_micro_inst_ldbaxi_d_valid               = crd_ldbaxi_i[0];
assign w_micro_inst_ldbaxi_d_done                = crd_ldbaxi_i[1];
assign w_micro_inst_ldbaxi_d_inst_id             = crd_ldbaxi_i[5:2];
assign w_micro_inst_ldbaxi_d_err                 = crd_ldbaxi_i[6];

//get last byte valid
assign w_last_mwstrb    = (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h0) ? 16'b1111_1111_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h1) ? 16'b0000_0000_0000_0001 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h2) ? 16'b0000_0000_0000_0011 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h3) ? 16'b0000_0000_0000_0111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h4) ? 16'b0000_0000_0000_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h5) ? 16'b0000_0000_0001_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h6) ? 16'b0000_0000_0011_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h7) ? 16'b0000_0000_0111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h8) ? 16'b0000_0000_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'h9) ? 16'b0000_0001_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'ha) ? 16'b0000_0011_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'hb) ? 16'b0000_0111_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'hc) ? 16'b0000_1111_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'hd) ? 16'b0001_1111_1111_1111 :
                          (r_micro_inst_ldbaxi_u_last_byte_strb == 4'he) ? 16'b0011_1111_1111_1111 : 16'b0111_1111_1111_1111;

//get first byte valid
assign w_first_mwstrb    = (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h0) ? 16'b1111_1111_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h1) ? 16'b0000_0000_0000_0001 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h2) ? 16'b0000_0000_0000_0011 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h3) ? 16'b0000_0000_0000_0111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h4) ? 16'b0000_0000_0000_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h5) ? 16'b0000_0000_0001_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h6) ? 16'b0000_0000_0011_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h7) ? 16'b0000_0000_0111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h8) ? 16'b0000_0000_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'h9) ? 16'b0000_0001_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'ha) ? 16'b0000_0011_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'hb) ? 16'b0000_0111_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'hc) ? 16'b0000_1111_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'hd) ? 16'b0001_1111_1111_1111 :
                           (r_micro_inst_ldbaxi_u_first_byte_strb == 4'he) ? 16'b0011_1111_1111_1111 : 16'b0111_1111_1111_1111;

always @(*) begin
    r_const_value_4bit                 = 4'd0;
    r_const_value_8bit                 = 8'd0;
    r_const_value_16bit                = 16'd0;
    r_const_value_32bit                = 32'd0;
    case(r_micro_inst_ldb_u_const)
        6'b000000: r_const_value_4bit  = 4'd0;                                                //0,  uint,              4bit
        6'b000001: r_const_value_8bit  = 8'd0;                                                //0,  uint,              8bit
        6'b000010: r_const_value_16bit = 16'd0;                                               //0,  uint,              16bit
        6'b000011: r_const_value_32bit = 32'd0;                                               //0,  uint,              32bit
        6'b000100: r_const_value_4bit  = 4'd0;                                                //0,  int,               4bit
        6'b000101: r_const_value_8bit  = 8'd0;                                                //0,  int,               8bit
        6'b000110: r_const_value_16bit = 16'd0;                                               //0,  int,               16bit
        6'b000111: r_const_value_32bit = 32'd0;                                               //0,  int,               32bit
        6'b100000: r_const_value_4bit  = 4'd0;                                                //min, uint,             4bit
        6'b100001: r_const_value_8bit  = 8'd0;                                                //min, uint,             8bit
        6'b100010: r_const_value_16bit = 16'd0;                                               //min, uint,             16bit
        6'b100011: r_const_value_32bit = 32'd0;                                               //min, uint,             32bit
        6'b100100: r_const_value_4bit  = 4'b1000;                                             //min, int,              4bit
        6'b100101: r_const_value_8bit  = 8'b1000_0000;                                        //min, int,              8bit
        6'b100110: r_const_value_16bit = 16'b1000_0000_0000_0000;                             //min, int,              16bit
        6'b100111: r_const_value_32bit = 32'b1000_0000_0000_0000_0000_0000_0000_0000;         //min, int,              32bit
        6'b101000: r_const_value_4bit  = 4'b1_10_1;                                           //min, normalized,       4bit
        6'b101001: r_const_value_8bit  = 8'b1_1110_111;                                       //min, normalized,       8bit
        6'b101010: r_const_value_16bit = 16'b1_11110_1111111111;                              //min, normalized,       16bit
        6'b101011: r_const_value_32bit = 32'b1_11111110_11111111111111111111111;              //min, normalized,       32bit
        6'b101100: r_const_value_4bit  = 4'b1_00_1;                                           //min, non-standardized, 4bit
        6'b101101: r_const_value_8bit  = 8'b1_0000_001;                                       //min, non-standardized, 8bit
        6'b101110: r_const_value_16bit = 16'b1_00000_0000000001;                              //min, non-standardized, 16bit
        6'b101111: r_const_value_32bit = 32'b1_00000000_00000000000000000000001;              //min, non-standardized, 32bit
        6'b110000: r_const_value_4bit  = 4'b1111;                                             //max, uint,             4bit
        6'b110001: r_const_value_8bit  = 8'b1111_1111;                                        //max, uint,             8bit
        6'b110010: r_const_value_16bit = 16'b1111_1111_1111_1111;                             //max, uint,             16bit
        6'b110011: r_const_value_32bit = 32'b1111_1111_1111_1111_1111_1111_1111_1111;         //max, uint,             32bit
        6'b110100: r_const_value_4bit  = 4'b0111;                                             //max, int,              4bit
        6'b110101: r_const_value_8bit  = 8'b0111_1111;                                        //max, int,              8bit
        6'b110110: r_const_value_16bit = 16'b0111_1111_1111_1111;                             //max, int,              16bit
        6'b110111: r_const_value_32bit = 32'b0111_1111_1111_1111_1111_1111_1111_1111;         //max, int,              32bit
        6'b101000: r_const_value_4bit  = 4'b0_10_1;                                           //max, normalized,       4bit
        6'b101001: r_const_value_8bit  = 8'b0_1110_111;                                       //max, normalized,       8bit
        6'b101010: r_const_value_16bit = 16'b0_11110_1111111111;                              //max, normalized,       16bit
        6'b101011: r_const_value_32bit = 32'b0_11111110_11111111111111111111111;              //max, normalized,       32bit
        6'b101100: r_const_value_4bit  = 4'b0_00_1;                                           //max, non-standardized, 4bit
        6'b101110: r_const_value_8bit  = 8'b0_0000_111;                                       //max, non-standardized, 8bit
        6'b101101: r_const_value_16bit = 16'b0_00000_1111111111;                              //max, non-standardized, 16bit
        6'b101111: r_const_value_32bit = 32'b0_00000000_11111111111111111111111;              //max, non-standardized, 32bit
    endcase
end

//base address of current SMC
always @(*) begin
    r_ddr_base_addr = {ADDR_WIDTH{1'b0}};

    case (smc_id)
        5'd0:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr;
        5'd1:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd2:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd3:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd4:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2);
        5'd5:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd6:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd7:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd8:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3);
        5'd9:     r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd10:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd11:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd12:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2);
        5'd13:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd14:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd15:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd16:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4);
        5'd17:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd18:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd19:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd20:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2);
        5'd21:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd22:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd23:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd24:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3);
        5'd25:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd26:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd27:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd28:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2);
        5'd29:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) +  w_micro_inst_ldbaxi_u_gr_intlv_addr;
        5'd30:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1);
        5'd31:    r_ddr_base_addr = w_micro_inst_ldbaxi_u_gr_base_addr + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 4) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 3) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 2) + (w_micro_inst_ldbaxi_u_gr_intlv_addr << 1) + w_micro_inst_ldbaxi_u_gr_intlv_addr;
    endcase
end

wire [3:0]                                  w_pre_fill_byte;
wire [3:0]                                  w_post_end_byte;
wire [15:0]                                 w_line_end_addr;
reg  [DATA_WIDTH-1:0]                       r_ur_wdata_pre_fill;
reg  [DATA_WIDTH-1:0]                       r_ur_wdata_post_fill;
wire [DATA_WIDTH-1:0]                       w_ur_wdata_fill_pre_and_post;
wire [9:0]                                  w_valid_addr_range;

assign w_pre_fill_byte                    = r_micro_inst_ldb_u_ur_addr[3:0];
assign w_valid_addr_range                 = w_pre_fill_byte + r_micro_inst_ldb_u_line_byte_cnt + 10'd1;

// generate
//     for (genvar i = 0; i < 16; i = i + 1) begin : GEN_PRE_BYTE
//         always @(*) begin
//             if (r_micro_inst_ldb_u_pre_fill && i < w_pre_fill_byte) begin
//                 case (r_micro_inst_ldb_u_const[1:0])
//                     2'b00: // 4-bit padding
//                         r_ur_wdata_pre_fill[i*8 +: 8] = {2{r_const_value_4bit}};
//                     2'b01: // 8-bit padding
//                         r_ur_wdata_pre_fill[i*8 +: 8] = r_const_value_8bit;
//                     2'b10: // 16-bit padding
//                         if (i % 2 == 0) begin
//                             r_ur_wdata_pre_fill[i*8 +: 16] = r_const_value_16bit;
//                         end else begin
//                             // handle unaligned daya
//                             r_ur_wdata_pre_fill[i*8 +: 8] = r_const_value_16bit[15:8];
//                         end
//                     2'b11: // 32-bit padding
//                         if (i % 4 == 0) begin
//                             r_ur_wdata_pre_fill[i*8 +: 32] = r_const_value_32bit;
//                         end else begin
//                             // handle unaligned data
//                             r_ur_wdata_pre_fill[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
//                         end
//                 endcase
//             end else begin
//                 // keep data unchanged
//                 r_ur_wdata_pre_fill[i*8 +: 8] = w_axi_use_intf_data[(i-w_pre_fill_byte)*8 +: 8];
//             end
//         end
//     end
// endgenerate

// always @(*) begin :GEN_PRE_FILL_DATA
//     integer i;

//     r_ur_wdata_pre_fill                                       = w_axi_use_intf_data;
    
//     if (r_micro_inst_ldb_u_pre_fill) begin
//         for (i = 0; i < w_pre_fill_byte; i = i + 1) begin
//             case (r_micro_inst_ldb_u_const[1:0])
//                 2'b00: // 4-bit padding
//                     r_ur_wdata_pre_fill[i*8 +: 8]       = {2{r_const_value_4bit}};
//                 2'b01: // 8-bit padding
//                     r_ur_wdata_pre_fill[i*8 +: 8]       = r_const_value_8bit;
//                 2'b10: // 16-bit padding, need handle byte align
//                     if (i < w_pre_fill_byte) begin
//                         r_ur_wdata_pre_fill[i*8 +: 16]  = r_const_value_16bit;
//                         i = i + 1; // skip next 1 byte
//                     end
//                 2'b11: // 32-bit padding
//                     if (i < w_pre_fill_byte) begin
//                         r_ur_wdata_pre_fill[i*8 +: 32]  = r_const_value_32bit;
//                         i = i + 3; // skip next 3 byte
//                     end
//             endcase
//         end
//     end
// end

always @(*) begin :GEN_PRE_FILL_DATA
    integer i;

    // r_ur_wdata_pre_fill                                       = w_axi_use_intf_data;
    
    for (i = 0; i < 16; i = i + 1) begin
        if (r_micro_inst_ldb_u_pre_fill && i < w_pre_fill_byte) begin
            case (r_micro_inst_ldb_u_const[1:0])
                2'b00: // 4-bit padding
                    r_ur_wdata_pre_fill[i*8 +: 8]       = {2{r_const_value_4bit}};
                2'b01: // 8-bit padding
                    r_ur_wdata_pre_fill[i*8 +: 8]       = r_const_value_8bit;
                2'b10: // 16-bit padding, need handle byte align
                    if (i % 2 == 0) begin
                        r_ur_wdata_pre_fill[i*8 +: 16] = r_const_value_16bit;
                    end else begin
                        r_ur_wdata_pre_fill[i*8 +: 8] = r_const_value_16bit[15:8];
                    end
                2'b11: // 32-bit padding
                    if (i % 4 == 0) begin
                        r_ur_wdata_pre_fill[i*8 +: 32] = r_const_value_32bit;
                    end else begin
                        // handle unaligned data
                        r_ur_wdata_pre_fill[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
                    end
            endcase
        end else begin
            if(r_micro_inst_ldb_u_pre_fill) begin
                // keep data unchanged
                r_ur_wdata_pre_fill[i*8 +: 8] = w_axi_use_intf_data[(i-w_pre_fill_byte)*8 +: 8];
            end else begin
                // keep data unchanged
                r_ur_wdata_pre_fill[i*8 +: 8] = w_axi_use_intf_data[i*8 +: 8];
            end
        end
    end
end

assign w_post_end_byte                                 = w_pre_fill_byte + r_micro_inst_ldb_u_line_byte_cnt[3:0] + 4'd1;
// generate
//     for (genvar i = 0; i < 16; i = i + 1) begin : GEN_POST_BYTE
//         always @(*) begin
//             if(r_micro_inst_ldb_u_post_fill && (w_post_end_byte != 4'd0) && (i >= w_post_end_byte)) begin
//                 case (r_micro_inst_ldb_u_const[1:0])
//                     2'b00: // 4-bit padding
//                         r_ur_wdata_post_fill[i*8 +: 8]      = {2{r_const_value_4bit}};
//                     2'b01: // 8-bit padding
//                         r_ur_wdata_post_fill[i*8 +: 8]      = r_const_value_8bit;
//                     2'b10: // 16-bit padding
//                         // if (i < 15) begin
//                         if (i % 2 == 0) begin
//                             r_ur_wdata_post_fill[i*8 +: 16] = r_const_value_16bit;
//                         end else begin
//                             // handle unaligned daya
//                             r_ur_wdata_post_fill[i*8 +: 8]  = r_const_value_16bit[15:8];
//                         end
//                         // end
//                     2'b11: // 32-bit padding
//                         // if (i < 13) begin
//                         if (i % 4 == 0) begin
//                             r_ur_wdata_post_fill[i*8 +: 32] = r_const_value_32bit;
//                         end else begin
//                             // handle unaligned data
//                             r_ur_wdata_post_fill[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
//                         end
//                         // end
//                 endcase
//             end else begin
//                 // keep data unchanged
//                 r_ur_wdata_post_fill[i*8 +: 8] = w_axi_use_intf_data[i*8 +: 8];
//             end
//         end
//     end
// endgenerate

always @(*) begin :GEN_POST_FILL_DATA
    integer i;
    r_ur_wdata_post_fill                                      = w_axi_use_intf_data;
    
    if (r_micro_inst_ldb_u_post_fill) begin
        for (i = 0; i < 16; i = i + 1) begin
            if(i >= w_post_end_byte[3:0]) begin
                case (r_micro_inst_ldb_u_const[1:0])
                    2'b00: // 4-bit padding
                        r_ur_wdata_post_fill[i*8 +: 8]      = {2{r_const_value_4bit}};
                    2'b01: // 8-bit padding
                        r_ur_wdata_post_fill[i*8 +: 8]      = r_const_value_8bit;
                    2'b10: // 16-bit padding
                        if (i % 2 == 0) begin
                            r_ur_wdata_post_fill[i*8 +: 16] = r_const_value_16bit;
                        end else begin
                            // handle unaligned daya
                            r_ur_wdata_post_fill[i*8 +: 8]  = r_const_value_16bit[15:8];
                        end
                    2'b11: // 32-bit padding
                        if (i % 4 == 0) begin
                            r_ur_wdata_post_fill[i*8 +: 32] = r_const_value_32bit;
                        end else begin
                            // handle unaligned data
                            r_ur_wdata_post_fill[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
                        end
                endcase
            end else begin
                r_ur_wdata_post_fill[i*8 +: 8]             = w_axi_use_intf_data[i*8 +: 8];
            end
        end
    end
end

reg [127:0]               r_pre_fill_data;
reg [127:0]               r_post_fill_data;

// generate
//     for (genvar i = 0; i < 16; i = i + 1) begin : GEN_PRE_AND_POST_PRE_BYTE
//         always @(*) begin
//             if (r_micro_inst_ldb_u_pre_fill && i < w_pre_fill_byte) begin
//                 case (r_micro_inst_ldb_u_const[1:0])
//                     2'b00: // 4-bit padding
//                         r_pre_fill_data[i*8 +: 8] = {2{r_const_value_4bit}};
//                     2'b01: // 8-bit padding
//                         r_pre_fill_data[i*8 +: 8] = r_const_value_8bit;
//                     2'b10: // 16-bit padding
//                         if (i % 2 == 0) begin
//                             r_pre_fill_data[i*8 +: 16] = r_const_value_16bit;
//                         end else begin
//                             // handle unaligned daya
//                             r_pre_fill_data[i*8 +: 8] = r_const_value_16bit[15:8];
//                         end
//                     2'b11: // 32-bit padding
//                         if (i % 4 == 0) begin
//                             r_pre_fill_data[i*8 +: 32] = r_const_value_32bit;
//                         end else begin
//                             // handle unaligned data
//                             r_pre_fill_data[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
//                         end
//                 endcase
//             end else begin
//                 // keep data unchanged
//                 r_pre_fill_data[i*8 +: 8] = w_axi_use_intf_data[(i-w_pre_fill_byte)*8 +: 8];
//             end
//         end
//     end
// endgenerate

//when r_micro_inst_ldb_u_line_byte_cnt < 15
//pre padding handle
always @(*) begin :GEN_PRE_POST_PRE_DATA
    integer i;

    r_pre_fill_data = w_axi_use_intf_data;
    
    // if (r_micro_inst_ldb_u_pre_fill) begin
    for (i = 0; i < 16; i = i + 1) begin
        if(r_micro_inst_ldb_u_pre_fill && i < w_pre_fill_byte) begin
            case (r_micro_inst_ldb_u_const[1:0])
                2'b00: // 4-bit padding
                    r_pre_fill_data[i*8 +: 8] = {2{r_const_value_4bit}};
                2'b01: // 8-bit padding
                    r_pre_fill_data[i*8 +: 8] = r_const_value_8bit;
                2'b10: // 16-bit padding, need handle byte align
                    if (i % 2 == 0) begin
                        r_pre_fill_data[i*8 +: 16] = r_const_value_16bit;
                    end else begin
                        // handle unaligned daya
                        r_pre_fill_data[i*8 +: 8] = r_const_value_16bit[15:8];
                    end
                2'b11: // 32-bit padding
                    if (i % 4 == 0) begin
                        r_pre_fill_data[i*8 +: 32] = r_const_value_32bit;
                    end else begin
                        // handle unaligned data
                        r_pre_fill_data[i*8 +: 8] = r_const_value_32bit[(i%4)*8 +: 8];
                    end
            endcase
        end else begin
            if(r_micro_inst_ldb_u_pre_fill) begin
                r_pre_fill_data[i*8 +: 8] = w_axi_use_intf_data[(i-w_pre_fill_byte)*8 +: 8];
            end else begin
                r_pre_fill_data[i*8 +: 8] = w_axi_use_intf_data[i*8 +: 8];
            end
        end
    end
    // end
end

wire [3:0] w_pre_and_post_end_byte;
assign w_pre_and_post_end_byte          = w_pre_fill_byte + r_micro_inst_ldb_u_line_byte_cnt[3:0] + 1;

// generate
//     for (genvar i = 0; i < 16; i = i + 1) begin : GEN_PRE_AND_POST_POST_BYTE
//         always @(*) begin
//             if(r_micro_inst_ldb_u_post_fill && (w_pre_and_post_end_byte != 4'd0) && (i >= w_pre_and_post_end_byte)) begin
//                 case (r_micro_inst_ldb_u_const[1:0])
//                     2'b00: // 4-bit padding
//                         r_post_fill_data[i*8 +: 8]      = {2{r_const_value_4bit}};
//                     2'b01: // 8-bit padding
//                         r_post_fill_data[i*8 +: 8]      = r_const_value_8bit;
//                     2'b10: // 16-bit padding
//                         // if (i < 15) begin
//                         if (i % 2 == 0) begin
//                             r_post_fill_data[i*8 +: 16] = r_const_value_16bit;
//                         end else begin
//                             // handle unaligned daya
//                             r_post_fill_data[i*8 +: 8]  = r_const_value_16bit[15:8];
//                         end
//                         // end
//                     2'b11: // 32-bit padding
//                         // if (i < 13) begin
//                         if (i % 4 == 0) begin
//                             r_post_fill_data[i*8 +: 32] = r_const_value_32bit;
//                         end else begin
//                             // handle unaligned data
//                             r_post_fill_data[i*8 +: 8]  = r_const_value_32bit[(i%4)*8 +: 8];
//                         end
//                         // end
//                 endcase
//             end else begin
//                 // keep data unchanged
//                 r_post_fill_data[i*8 +: 8] = r_pre_fill_data[i*8 +: 8];
//             end
//         end
//     end
// endgenerate

// post padding handle
always @(*) begin :GEN_PRE_POST_POST_DATA
    integer i;
    r_post_fill_data = r_pre_fill_data;
    
    if (r_micro_inst_ldb_u_post_fill) begin
        for (i = 0; i < 16; i = i + 1) begin
            if(i >= w_pre_and_post_end_byte) begin
                case (r_micro_inst_ldb_u_const[1:0])
                    2'b00: // 4-bit padding
                        r_post_fill_data[i*8 +: 8] = {2{r_const_value_4bit}};
                    2'b01: // 8-bit padding
                        r_post_fill_data[i*8 +: 8] = r_const_value_8bit;
                    2'b10: // 16-bit padding
                        if (i % 2 == 0) begin
                            r_post_fill_data[i*8 +: 16] = r_const_value_16bit;
                        end else begin
                            // handle unaligned daya
                            r_post_fill_data[i*8 +: 8]  = r_const_value_16bit[15:8];
                        end
                    2'b11: // 32-bit padding
                        if (i % 4 == 0) begin
                            r_post_fill_data[i*8 +: 32] = r_const_value_32bit;
                        end else begin
                            // handle unaligned data
                            r_post_fill_data[i*8 +: 8]  = r_const_value_32bit[(i%4)*8 +: 8];
                        end
                endcase
            end else begin
                r_post_fill_data[i*8 +: 8]              = r_pre_fill_data[i*8 +: 8];
            end
        end
    end
end

assign w_ur_wdata_fill_pre_and_post = r_post_fill_data;

//lock micro instruction
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_ldbaxi_u_valid                       <= 1'b0;
        r_micro_inst_ldbaxi_u_first_byte_strb             <= 4'd0;
        r_micro_inst_ldbaxi_u_last_byte_strb              <= 4'd0;
        r_micro_inst_ldbaxi_u_brst                        <= 4'd0;
        r_micro_inst_ldbaxi_u_gr_base_addr                <= {ADDR_WIDTH{1'b0}};
        r_micro_inst_ldbaxi_u_gr_intlv_addr               <= {ADDR_WIDTH{1'b0}};
        r_micro_inst_ldbaxi_u_inst_id                     <= 4'd0;
        r_micro_inst_ldbaxi_u_smc_id_en                   <= 5'd0;
        r_micro_inst_ldbaxi_u_tid                         <= 2'd0;
    end else if(w_micro_inst_ldbaxi_u_valid) begin
        r_micro_inst_ldbaxi_u_valid                       <= w_micro_inst_ldbaxi_u_valid          ;
        r_micro_inst_ldbaxi_u_first_byte_strb             <= w_micro_inst_ldbaxi_u_first_byte_strb;
        r_micro_inst_ldbaxi_u_last_byte_strb              <= w_micro_inst_ldbaxi_u_last_byte_strb ;
        r_micro_inst_ldbaxi_u_brst                        <= w_micro_inst_ldbaxi_u_brst           ;
        r_micro_inst_ldbaxi_u_gr_base_addr                <= w_micro_inst_ldbaxi_u_gr_base_addr   ;
        r_micro_inst_ldbaxi_u_gr_intlv_addr               <= w_micro_inst_ldbaxi_u_gr_intlv_addr  ;
        r_micro_inst_ldbaxi_u_inst_id                     <= w_micro_inst_ldbaxi_u_inst_id        ;
        r_micro_inst_ldbaxi_u_smc_id_en                   <= w_micro_inst_ldbaxi_u_smc_id_en      ;
        r_micro_inst_ldbaxi_u_tid                         <= w_micro_inst_ldbaxi_u_tid            ;
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n)
        r_ldbaxi_current_state    <= LDBAXI_IDLE;
    else
        r_ldbaxi_current_state    <= r_ldbaxi_next_state;
end

reg  [127:0]                           r_ur_data_reg_array[15:0];       //store LDBAXI data
reg  [4:0]                             r_rd_ur_array_cnt;
reg  [4:0]                             r_wr_ur_array_cnt;
wire                                   w_ur_reg_array_empty;
wire                                   w_ur_reg_array_full;
wire                                   w_ur_reg_array_afull;
wire [4:0]                             w_wr_ur_array_cnt_plus1;
wire [4:0]                             w_rd_ur_array_cnt_plus1;

assign w_wr_ur_array_cnt_plus1                   = r_wr_ur_array_cnt + 5'd1;
assign w_rd_ur_array_cnt_plus1                   = r_rd_ur_array_cnt + 5'd1;
assign w_ur_reg_array_empty                      = (r_rd_ur_array_cnt == r_wr_ur_array_cnt);
assign w_ur_reg_array_prefetch_empty             = (w_rd_ur_array_cnt_plus1 == r_wr_ur_array_cnt);
assign w_ur_reg_array_full                       = (r_rd_ur_array_cnt[3:0] == r_wr_ur_array_cnt[3:0]) && (r_rd_ur_array_cnt[4] ^ r_wr_ur_array_cnt[4]);
assign w_ur_reg_array_afull                      = ((r_rd_ur_array_cnt[3:0] == r_wr_ur_array_cnt[3:0]) && (r_rd_ur_array_cnt[4] ^ r_wr_ur_array_cnt[4])) || 
                                                   ((r_rd_ur_array_cnt[3:0] == w_wr_ur_array_cnt_plus1[3:0]) && (r_rd_ur_array_cnt[4] ^ w_wr_ur_array_cnt_plus1[4]));

always @(*) begin
    r_ldbaxi_next_state                                      = r_ldbaxi_current_state;
    case(r_ldbaxi_current_state)
        LDBAXI_IDLE: begin
            // if(w_micro_inst_ldbaxi_u_valid && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id)) begin
            if(!w_ldbaxi_array_empty && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id)) begin
                if(w_micro_inst_ldbaxi_u_valid) begin
                    r_ldbaxi_next_state                      = LDBAXI_WAIT_SACCEPT;
                end else begin
                    r_ldbaxi_next_state                      = LDBAXI_IDLE;
                end
            end
        end

        LDBAXI_WAIT_SACCEPT: begin
            if(i_saccept) begin
                r_ldbaxi_next_state                          = LDBAXI_RECV_DATA;
            end
        end

        LDBAXI_RECV_DATA: begin
            if(axism_m_tvalid && axism_m_tready) begin
                // brst uses AXI LEN encoding: brst == 0 is a single-beat
                // transfer.  Handle it before subtracting one to avoid the
                // 4-bit unsigned underflow 4'd0 - 4'd1 == 4'hf.
                if(r_micro_inst_ldbaxi_u_brst == 4'd0) begin
                    r_ldbaxi_next_state                      = LDBAXI_DONE;
                end else if(r_burst_send_len == (r_micro_inst_ldbaxi_u_brst-4'd1)) begin
                    r_ldbaxi_next_state                      = LDBAXI_DONE;
                end
            end
        end

        LDBAXI_DONE: begin
            if(((axism_m_tvalid && axism_m_tready) && (r_micro_inst_ldbaxi_u_brst >= 1)) || (r_micro_inst_ldbaxi_u_brst == 0)) begin
                r_ldbaxi_next_state                          = LDBAXI_IDLE;
            end
        end

        default: begin
            r_ldbaxi_next_state                              = LDBAXI_IDLE;
        end
    endcase
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        o_mid                                                 <= {AXI_ID_WIDTH{1'b0}};
        o_maddr                                               <= {ADDR_WIDTH{1'b0}};
        o_mread                                               <= 1'b0;
        o_mwrite                                              <= 1'b0;
        o_mlen                                                <= 4'd0;
        o_msize                                               <= 3'd0;
        o_mburst                                              <= 2'd0;
        o_mcache                                              <= 4'd0;
        o_mprot                                               <= 3'd0;
        r_micro_inst_ldbaxi_d_valid                           <= 1'b0;
        r_micro_inst_ldbaxi_d_done                            <= 1'b0;
        r_micro_inst_ldbaxi_d_inst_id                         <= 4'd0;
        // r_micro_inst_ldbaxi_d_smc_id_en                       <= 5'd0;
        axism_m_tid                                           <= 2'd0;
        axism_m_tdest                                         <= 4'd0;
        axism_m_tuser                                         <= {DATA_WIDTH{1'b0}};
        axism_m_tvalid                                        <= 1'b0;
        axism_m_tdata                                         <= {DATA_WIDTH{1'b0}};
        axism_m_tstrb                                         <= {UR_BYTE_CNT{1'b0}};
        axism_m_tkeep                                         <= {UR_BYTE_CNT{1'b0}};
        axism_m_tlast                                         <= 1'b0;
        
        o_mready                                              <= 1'b1;
        r_burst_send_len                                      <= 4'd0;

        r_ldbaxi_rd_cnt                                       <= 3'd0;
        r_rd_ur_array_cnt                                     <= 5'd0;
        r_wr_ur_array_cnt                                     <= 5'd0;
    end else begin
        case(r_ldbaxi_current_state)
            LDBAXI_IDLE: begin
                r_micro_inst_ldbaxi_d_valid                   <= 1'b0;
                r_micro_inst_ldbaxi_d_done                    <= 1'b0;

                axism_m_tid                                   <= w_micro_inst_ldbaxi_u_tid;
                axism_m_tkeep                                 <= {UR_BYTE_CNT{1'b1}};

                //read data from DDR
                // if(w_micro_inst_ldbaxi_u_valid && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id)) begin
                if(!w_ldbaxi_array_empty && (w_micro_inst_ldbaxi_u_smc_id_en >= smc_id)) begin
                    r_ldbaxi_rd_cnt                           <= r_ldbaxi_rd_cnt + 3'd1;

                    if(w_micro_inst_ldbaxi_u_valid) begin
                        o_mread                               <= 1'b1;
                        // o_maddr                               <= w_micro_inst_ldbaxi_u_gr_base_addr;
                        o_maddr                               <= r_ddr_base_addr;
                        o_mlen                                <= w_micro_inst_ldbaxi_u_brst;
                        o_msize                               <= 3'b100;                  //16Byte
                        o_mburst                              <= 2'b01;                   //INCR
                        o_mready                              <= 1'b0;
                        r_burst_send_len                      <= 4'd0;
                    end else begin
                        o_mread                               <= 1'b0;
                        o_mready                              <= 1'b0;
                    end
                end
            end

            LDBAXI_WAIT_SACCEPT: begin
                //read data from DDR
                if(i_saccept) begin
                    o_mread                                   <= 1'b0;
                    // o_mready                                  <= 1'b1;
                end
            end

            LDBAXI_RECV_DATA: begin
                // o_mread                                       <= 1'b0;
                // o_mready                                      <= axism_m_tready;

                if(~w_ur_reg_array_afull) begin
                    o_mready                  <= 1'b1;
                end else begin
                    o_mready                  <= 1'b0;
                end

                if(o_mready && i_svalid) begin
                    r_wr_ur_array_cnt                              <= r_wr_ur_array_cnt + 5'd1;
                    r_ur_data_reg_array[r_wr_ur_array_cnt[3:0]]    <= i_sdata;
                end

                if(axism_m_tvalid && axism_m_tready) begin
                    r_rd_ur_array_cnt                              <= r_rd_ur_array_cnt + 5'd1;
                end

                if(~w_ur_reg_array_prefetch_empty && axism_m_tvalid && axism_m_tready) begin
                    axism_m_tvalid                                 <= 1'b1;
                    axism_m_tdata                                  <= r_ur_data_reg_array[r_rd_ur_array_cnt[3:0] + 4'd1];
                end else if(axism_m_tvalid && axism_m_tready) begin
                    axism_m_tvalid                                 <= 1'b0;
                end else if(~w_ur_reg_array_empty) begin
                    axism_m_tvalid                                 <= 1'b1;
                    axism_m_tdata                                  <= r_ur_data_reg_array[r_rd_ur_array_cnt[3:0]];
                end

                axism_m_tstrb                                 <= w_first_mwstrb;

                if(r_micro_inst_ldbaxi_u_brst == 0) begin
                    axism_m_tlast                             <= 1'b1;
                end

                if(axism_m_tvalid && axism_m_tready) begin
                    if(r_burst_send_len == (r_micro_inst_ldbaxi_u_brst-1)) begin
                        axism_m_tstrb                             <= w_last_mwstrb;
                    end else begin
                        axism_m_tstrb                             <= {UR_BYTE_CNT{1'b1}};
                        r_burst_send_len                          <= r_burst_send_len + 4'd1;
                    end

                    if((r_burst_send_len == (r_micro_inst_ldbaxi_u_brst-1)) && (r_micro_inst_ldbaxi_u_brst >= 1)) begin
                        axism_m_tlast                             <= 1'b1;
                    end
                end

            end

            LDBAXI_DONE: begin
                if(((axism_m_tvalid && axism_m_tready) && (r_micro_inst_ldbaxi_u_brst >= 1)) || (r_micro_inst_ldbaxi_u_brst == 0)) begin
                    o_mread                                       <= 1'b0;
                    o_mwrite                                      <= 1'b0;
                    axism_m_tvalid                                <= 1'b0;
                    r_micro_inst_ldbaxi_d_valid                   <= 1'b1;
                    r_micro_inst_ldbaxi_d_done                    <= 1'b1;
                    r_micro_inst_ldbaxi_d_inst_id                 <= r_micro_inst_ldbaxi_u_inst_id;
                    // r_micro_inst_ldbaxi_d_smc_id_en               <= r_micro_inst_ldbaxi_u_smc_id_en;
                    axism_m_tlast                                 <= 1'b0;
                    o_mready                                      <= 1'b0;
                    r_rd_ur_array_cnt                             <= r_rd_ur_array_cnt + 4'd1;
                end
            end

            default: begin
                o_mread                                       <= 1'b0;
                o_mwrite                                      <= 1'b0;
                r_micro_inst_ldbaxi_d_valid                   <= 1'b0;
                r_micro_inst_ldbaxi_d_done                    <= 1'b0;
            end
        endcase
    end
end

//generate crd_ldbaxi_o
always @(posedge clk or negedge rst_n) begin :GEN_CRD_LDBAXI_O
    integer i;

    if(!rst_n) begin
        crd_ldbaxi_o                                             <= 7'd0;
        r_upstream_smc_ldbaxi_valid                              <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_ldbaxi_valid                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_upstream_smc_ldbaxi_busy                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_ldbaxi_busy                                <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_err_crd_ldbaxi_ovf                                     <= 1'b0;
    end else begin
        //save upstream SMC LDBAXI status
        if(smc_id == r_micro_inst_ldbaxi_u_smc_id_en) begin    //the last SMC
            crd_ldbaxi_o                                         <= {r_micro_inst_ldbaxi_d_err, r_micro_inst_ldbaxi_d_inst_id, r_micro_inst_ldbaxi_d_done, r_micro_inst_ldbaxi_d_valid};
        end else if(smc_id < r_micro_inst_ldbaxi_u_smc_id_en) begin
            if(w_micro_inst_ldbaxi_d_valid) begin
                if(!r_upstream_smc_ldbaxi_busy[0]) begin
                    r_upstream_smc_ldbaxi_valid[0]               <= w_micro_inst_ldbaxi_d_valid;
                    r_upstream_smc_ldbaxi_done[0]                <= w_micro_inst_ldbaxi_d_done;
                    r_upstream_smc_ldbaxi_inst_id[0]             <= w_micro_inst_ldbaxi_d_inst_id;
                    r_upstream_smc_ldbaxi_err[0]                 <= w_micro_inst_ldbaxi_d_err;
                    r_upstream_smc_ldbaxi_busy[0]                <= 1'b1;
                end else if(!r_upstream_smc_ldbaxi_busy[1]) begin
                    r_upstream_smc_ldbaxi_valid[1]               <= w_micro_inst_ldbaxi_d_valid;
                    r_upstream_smc_ldbaxi_done[1]                <= w_micro_inst_ldbaxi_d_done;
                    r_upstream_smc_ldbaxi_inst_id[1]             <= w_micro_inst_ldbaxi_d_inst_id;
                    r_upstream_smc_ldbaxi_err[1]                 <= w_micro_inst_ldbaxi_d_err;
                    r_upstream_smc_ldbaxi_busy[1]                <= 1'b1;
                end else if(!r_upstream_smc_ldbaxi_busy[2]) begin
                    r_upstream_smc_ldbaxi_valid[2]               <= w_micro_inst_ldbaxi_d_valid;
                    r_upstream_smc_ldbaxi_done[2]                <= w_micro_inst_ldbaxi_d_done;
                    r_upstream_smc_ldbaxi_inst_id[2]             <= w_micro_inst_ldbaxi_d_inst_id;
                    r_upstream_smc_ldbaxi_err[2]                 <= w_micro_inst_ldbaxi_d_err;
                    r_upstream_smc_ldbaxi_busy[2]                <= 1'b1;
                end else begin
                    // v9 (2026-11-02) §27 加固：同 LDB 链——槽 3 满时丢弃新项并拉粘滞 err。
                    if(!r_upstream_smc_ldbaxi_busy[3]) begin
                        r_upstream_smc_ldbaxi_valid[3]           <= w_micro_inst_ldbaxi_d_valid;
                        r_upstream_smc_ldbaxi_done[3]            <= w_micro_inst_ldbaxi_d_done;
                        r_upstream_smc_ldbaxi_inst_id[3]         <= w_micro_inst_ldbaxi_d_inst_id;
                        r_upstream_smc_ldbaxi_err[3]             <= w_micro_inst_ldbaxi_d_err;
                        r_upstream_smc_ldbaxi_busy[3]            <= 1'b1;
                    end else begin
                        r_err_crd_ldbaxi_ovf                     <= 1'b1;
                    end
                end
            end

            crd_ldbaxi_o[1:0]                                    <= 2'b00;

            //check whether current_smc_ldbaxi_inst_id == upstream_smc_ldbaxi_inst_id
            for(i = 0; i < PARAM_OUTSTANDING_INST_NUM; i = i+1) begin
                if(r_current_smc_ldbaxi_busy[i]) begin
                    if((r_current_smc_ldbaxi_inst_id[i] == r_upstream_smc_ldbaxi_inst_id[0]) && r_upstream_smc_ldbaxi_busy[0]) begin
                        r_current_smc_ldbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_ldbaxi_busy[0]            <= 1'b0;
                        crd_ldbaxi_o                             <= {r_current_smc_ldbaxi_err[i] | r_upstream_smc_ldbaxi_err[0], r_current_smc_ldbaxi_inst_id[i], r_current_smc_ldbaxi_done[i], r_current_smc_ldbaxi_valid[i]};
                    end else if((r_current_smc_ldbaxi_inst_id[i] == r_upstream_smc_ldbaxi_inst_id[1]) && r_upstream_smc_ldbaxi_busy[1]) begin
                        r_current_smc_ldbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_ldbaxi_busy[1]            <= 1'b0;
                        crd_ldbaxi_o                             <= {r_current_smc_ldbaxi_err[i] | r_upstream_smc_ldbaxi_err[1], r_current_smc_ldbaxi_inst_id[i], r_current_smc_ldbaxi_done[i], r_current_smc_ldbaxi_valid[i]};
                    end else if((r_current_smc_ldbaxi_inst_id[i] == r_upstream_smc_ldbaxi_inst_id[2]) && r_upstream_smc_ldbaxi_busy[2]) begin
                        r_current_smc_ldbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_ldbaxi_busy[2]            <= 1'b0;
                        crd_ldbaxi_o                             <= {r_current_smc_ldbaxi_err[i] | r_upstream_smc_ldbaxi_err[2], r_current_smc_ldbaxi_inst_id[i], r_current_smc_ldbaxi_done[i], r_current_smc_ldbaxi_valid[i]};
                    end else if((r_current_smc_ldbaxi_inst_id[i] == r_upstream_smc_ldbaxi_inst_id[3]) && r_upstream_smc_ldbaxi_busy[3]) begin
                        r_current_smc_ldbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_ldbaxi_busy[3]            <= 1'b0;
                        crd_ldbaxi_o                             <= {r_current_smc_ldbaxi_err[i] | r_upstream_smc_ldbaxi_err[3], r_current_smc_ldbaxi_inst_id[i], r_current_smc_ldbaxi_done[i], r_current_smc_ldbaxi_valid[i]};
                    end
                end
            end
        end else begin
            // v11 (2026-11-03)：同 GEN_CRD_LDB_O —— 排除态清 done/valid 防陈旧包冻结。
            crd_ldbaxi_o[1:0]                           <= 2'b00;
        end

        //save current SMC LDBAXI status
        if(r_micro_inst_ldbaxi_d_valid) begin
            if(!r_current_smc_ldbaxi_busy[0]) begin
                r_current_smc_ldbaxi_valid[0]                    <= r_micro_inst_ldbaxi_d_valid;
                r_current_smc_ldbaxi_done[0]                     <= r_micro_inst_ldbaxi_d_done;
                r_current_smc_ldbaxi_inst_id[0]                  <= r_micro_inst_ldbaxi_d_inst_id;
                r_current_smc_ldbaxi_err[0]                      <= r_micro_inst_ldbaxi_d_err;
                r_current_smc_ldbaxi_busy[0]                     <= 1'b1;
            end else if(!r_current_smc_ldbaxi_busy[1]) begin
                r_current_smc_ldbaxi_valid[1]                    <= r_micro_inst_ldbaxi_d_valid;
                r_current_smc_ldbaxi_done[1]                     <= r_micro_inst_ldbaxi_d_done;
                r_current_smc_ldbaxi_inst_id[1]                  <= r_micro_inst_ldbaxi_d_inst_id;
                r_current_smc_ldbaxi_err[1]                      <= r_micro_inst_ldbaxi_d_err;
                r_current_smc_ldbaxi_busy[1]                     <= 1'b1;
            end else if(!r_current_smc_ldbaxi_busy[2]) begin
                r_current_smc_ldbaxi_valid[2]                    <= r_micro_inst_ldbaxi_d_valid;
                r_current_smc_ldbaxi_done[2]                     <= r_micro_inst_ldbaxi_d_done;
                r_current_smc_ldbaxi_inst_id[2]                  <= r_micro_inst_ldbaxi_d_inst_id;
                r_current_smc_ldbaxi_err[2]                      <= r_micro_inst_ldbaxi_d_err;
                r_current_smc_ldbaxi_busy[2]                     <= 1'b1;
            end else begin
                r_current_smc_ldbaxi_valid[3]                    <= r_micro_inst_ldbaxi_d_valid;
                r_current_smc_ldbaxi_done[3]                     <= r_micro_inst_ldbaxi_d_done;
                r_current_smc_ldbaxi_inst_id[3]                  <= r_micro_inst_ldbaxi_d_inst_id;
                r_current_smc_ldbaxi_err[3]                      <= r_micro_inst_ldbaxi_d_err;
                r_current_smc_ldbaxi_busy[3]                     <= 1'b1;
            end 
        end
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_ldbaxi_d_err                                <= 1'b0;
    end else begin
        if((r_ldbaxi_current_state == LDBAXI_RECV_DATA) || (r_ldbaxi_current_state == LDBAXI_DONE) || (r_ldbaxi_current_state == LDBAXI_WAIT_SACCEPT)) begin
            if(axi_err) begin
                r_micro_inst_ldbaxi_d_err                        <= 1'b1;
            end
        end else begin
            r_micro_inst_ldbaxi_d_err                            <= 1'b0;
        end
    end
end

assign w_axism_s_valid_byte                 = axism_s_tkeep & axism_s_tstrb;
assign w_send_byte_plus_pad_per_line        = w_micro_inst_ldb_u_line_byte_cnt + w_micro_inst_ldb_u_ur_addr[3:0] + 10'd1;
assign w_ur_send_byte_sum                   = (r_wr_ur_per_line_cnt == 6'd0)                       ? r_ur_send_byte_first_sum_lck :
                                              (r_wr_ur_per_line_cnt == (r_sum_line_per_line-1))    ? r_ur_send_byte_last_sum_lck  : 5'd16;
// assign w_axi_use_intf_data                  = (r_wr_ur_per_line_cnt == 6'd0) ? r_axi_use_intf_data_first[127:0] : r_axi_use_intf_data_other;
assign w_axi_use_intf_data[127:0]           = r_axi_use_intf_data_other;

always @(*) begin
    if(w_send_byte_plus_pad_per_line >= 10'd16) begin
        r_ur_send_byte_first_sum                = 5'd16 - w_micro_inst_ldb_u_ur_addr[3:0];
        if( w_send_byte_plus_pad_per_line[3:0] == 4'd0) begin
            r_ur_send_byte_last_sum             = 5'd16;
        end else begin
            r_ur_send_byte_last_sum             = w_send_byte_plus_pad_per_line[3:0];
        end
    end else begin
        r_ur_send_byte_first_sum                = w_micro_inst_ldb_u_line_byte_cnt[4:0] + 5'd1;
        r_ur_send_byte_last_sum                 = w_micro_inst_ldb_u_line_byte_cnt[4:0] + 5'd1;
    end
end

generate
    for (genvar i = 0; i < 16; i = i + 1) begin
        always @(*) begin
            r_axism_s_tdata_array[i]       =  axism_s_tdata[8*i +: 8];
        end
    end
endgenerate

//axism slave receive data count
always @(*) begin
    case(w_axism_s_valid_byte)
        16'b0000_0000_0000_0000: r_axism_s_recv_byte_sum = 6'd0;
        16'b0000_0000_0000_0001: r_axism_s_recv_byte_sum = 6'd1;
        16'b0000_0000_0000_0011: r_axism_s_recv_byte_sum = 6'd2;
        16'b0000_0000_0000_0111: r_axism_s_recv_byte_sum = 6'd3;
        16'b0000_0000_0000_1111: r_axism_s_recv_byte_sum = 6'd4;
        16'b0000_0000_0001_1111: r_axism_s_recv_byte_sum = 6'd5;
        16'b0000_0000_0011_1111: r_axism_s_recv_byte_sum = 6'd6;
        16'b0000_0000_0111_1111: r_axism_s_recv_byte_sum = 6'd7;
        16'b0000_0000_1111_1111: r_axism_s_recv_byte_sum = 6'd8;
        16'b0000_0001_1111_1111: r_axism_s_recv_byte_sum = 6'd9;
        16'b0000_0011_1111_1111: r_axism_s_recv_byte_sum = 6'd10;
        16'b0000_0111_1111_1111: r_axism_s_recv_byte_sum = 6'd11;
        16'b0000_1111_1111_1111: r_axism_s_recv_byte_sum = 6'd12;
        16'b0001_1111_1111_1111: r_axism_s_recv_byte_sum = 6'd13;
        16'b0011_1111_1111_1111: r_axism_s_recv_byte_sum = 6'd14;
        16'b0111_1111_1111_1111: r_axism_s_recv_byte_sum = 6'd15;
        16'b1111_1111_1111_1111: r_axism_s_recv_byte_sum = 6'd16;
        default                : r_axism_s_recv_byte_sum = 6'd0;
    endcase
end

//vivado report multi-drive
// generate
//     for (genvar i = 0; i < 16; i = i + 1) begin
//         always @(posedge clk) begin
//             if(axism_s_tready && axism_s_tvalid) begin
//                 if(i < r_axism_s_recv_byte_sum) begin
//                     if((i+r_array_head_post) >= 64) begin
//                         r_data_array[i+r_array_head_post-64]                           <= r_axism_s_tdata_array[i];
//                     end else begin
//                         r_data_array[i+r_array_head_post]                              <= r_axism_s_tdata_array[i];
//                     end
//                 end
//             end
//         end
//     end
// endgenerate

always @(posedge clk) begin :WR_ARRAY
    integer i;
    if(axism_s_tready && axism_s_tvalid) begin
        for(i = 0; i < r_axism_s_recv_byte_sum; i = i + 1) begin
            if((i+r_array_head_post) >= 64) begin
                r_data_array[i+r_array_head_post-64]                           <= r_axism_s_tdata_array[i];
            end else begin
                r_data_array[i+r_array_head_post]                              <= r_axism_s_tdata_array[i];
            end
        end
    end
end

generate
    for (genvar i = 0; i < 16; i = i + 1) begin
        always @(*) begin
            if((i+r_array_tail_post) >= 64) begin
                r_axi_use_intf_data_other[i*8 +: 8]     = r_data_array[i+r_array_tail_post-64];
            end else begin
                r_axi_use_intf_data_other[i*8 +: 8]     = r_data_array[i+r_array_tail_post];
            end
        end
    end
endgenerate

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_array_head_post                            <= 6'd0;
        r_axism_s_residue_byte_sum_F                 <= 6'd0;
    end else begin
        axism_s_tready                               <= r_axism_s_residue_byte_sum < (ARRAY_DEPTH-16);    //if less than 128bit, go on receive data
        r_axism_s_residue_byte_sum_F                 <= r_axism_s_residue_byte_sum;
        if(axism_s_tready && axism_s_tvalid) begin
            r_array_head_post                        <= r_array_head_post + r_axism_s_recv_byte_sum;
        end
    end
end

//send byte count
always @(*) begin
    r_axism_s_residue_byte_sum = r_axism_s_residue_byte_sum_F;
    if(axism_s_tready && axism_s_tvalid) begin
        if ((r_axism_s_residue_byte_sum_F >= w_ur_send_byte_sum) && (w_ur_send_byte_sum != 0) && (r_ldb_current_state == LDB_RECV_DATA)) begin
            r_axism_s_residue_byte_sum               = r_axism_s_residue_byte_sum_F + r_axism_s_recv_byte_sum - w_ur_send_byte_sum;    //receiving while sending
        end else begin
            r_axism_s_residue_byte_sum               = r_axism_s_residue_byte_sum_F + r_axism_s_recv_byte_sum;    //only receive
        end
    end else if((r_axism_s_residue_byte_sum_F >= w_ur_send_byte_sum) && (w_ur_send_byte_sum != 0) && (r_ldb_current_state == LDB_RECV_DATA)) begin
        r_axism_s_residue_byte_sum                   = r_axism_s_residue_byte_sum_F - w_ur_send_byte_sum;    //only send
    end
end

reg  [UR_BYTE_CNT-1:0] r_ur_wr_en_tmp;
wire [UR_BYTE_CNT-1:0] w_ur_wr_en_pre_fill;

// assign w_ur_wr_en_pre_fill = {UR_BYTE_CNT{1'b1}} << r_micro_inst_ldb_u_ur_addr[3:0];
assign w_ur_wr_en_pre_fill = r_micro_inst_ldb_u_pre_fill ? {UR_BYTE_CNT{1'b1}} : {UR_BYTE_CNT{1'b1}} << r_micro_inst_ldb_u_ur_addr[3:0];
//get ur_wr_en signal
always @(*) begin
    if(r_wr_ur_per_line_cnt == 6'd0) begin
        if(r_send_byte_plus_pad_per_line >= 10'd16) begin
            r_ur_wr_en_tmp                         = w_ur_wr_en_pre_fill;

        end else begin
            if(r_micro_inst_ldb_u_pre_fill && r_micro_inst_ldb_u_post_fill) begin
                r_ur_wr_en_tmp                     = {UR_BYTE_CNT{1'b1}};
            end else if(r_micro_inst_ldb_u_post_fill) begin
                case (r_send_byte_plus_pad_per_line[3:0])
                    4'd0:  r_ur_wr_en_tmp              = w_ur_wr_en_pre_fill;
                    4'd1:  r_ur_wr_en_tmp              = {15'b111_1111_1111_1111, w_ur_wr_en_pre_fill[0]};
                    4'd2:  r_ur_wr_en_tmp              = {14'b11_1111_1111_1111, w_ur_wr_en_pre_fill[1:0]};
                    4'd3:  r_ur_wr_en_tmp              = {13'b1_1111_1111_1111, w_ur_wr_en_pre_fill[2:0]};
                    4'd4:  r_ur_wr_en_tmp              = {12'b1111_1111_1111, w_ur_wr_en_pre_fill[3:0]};
                    4'd5:  r_ur_wr_en_tmp              = {11'b111_1111_1111, w_ur_wr_en_pre_fill[4:0]};
                    4'd6:  r_ur_wr_en_tmp              = {10'b11_1111_1111, w_ur_wr_en_pre_fill[5:0]};
                    4'd7:  r_ur_wr_en_tmp              = {9'b1_1111_1111, w_ur_wr_en_pre_fill[6:0]};
                    4'd8:  r_ur_wr_en_tmp              = {8'b1111_1111, w_ur_wr_en_pre_fill[7:0]};
                    4'd9:  r_ur_wr_en_tmp              = {7'b111_1111, w_ur_wr_en_pre_fill[8:0]};
                    4'd10: r_ur_wr_en_tmp              = {6'b11_1111, w_ur_wr_en_pre_fill[9:0]};
                    4'd11: r_ur_wr_en_tmp              = {5'b1_1111, w_ur_wr_en_pre_fill[10:0]};
                    4'd12: r_ur_wr_en_tmp              = {4'b1111, w_ur_wr_en_pre_fill[11:0]};
                    4'd13: r_ur_wr_en_tmp              = {3'b111, w_ur_wr_en_pre_fill[12:0]};
                    4'd14: r_ur_wr_en_tmp              = {2'b11, w_ur_wr_en_pre_fill[13:0]};
                    4'd15: r_ur_wr_en_tmp              = {1'b1, w_ur_wr_en_pre_fill[14:0]};
                endcase
            end else begin
                case (r_send_byte_plus_pad_per_line[3:0])
                    4'd0:  r_ur_wr_en_tmp              = w_ur_wr_en_pre_fill;
                    4'd1:  r_ur_wr_en_tmp              = {15'b000_0000_0000_0000, w_ur_wr_en_pre_fill[0]};
                    4'd2:  r_ur_wr_en_tmp              = {14'b00_0000_0000_0000, w_ur_wr_en_pre_fill[1:0]};
                    4'd3:  r_ur_wr_en_tmp              = {13'b0_0000_0000_0000, w_ur_wr_en_pre_fill[2:0]};
                    4'd4:  r_ur_wr_en_tmp              = {12'b0000_0000_0000, w_ur_wr_en_pre_fill[3:0]};
                    4'd5:  r_ur_wr_en_tmp              = {11'b000_0000_0000, w_ur_wr_en_pre_fill[4:0]};
                    4'd6:  r_ur_wr_en_tmp              = {10'b00_0000_0000, w_ur_wr_en_pre_fill[5:0]};
                    4'd7:  r_ur_wr_en_tmp              = {9'b0_0000_0000, w_ur_wr_en_pre_fill[6:0]};
                    4'd8:  r_ur_wr_en_tmp              = {8'b0000_0000, w_ur_wr_en_pre_fill[7:0]};
                    4'd9:  r_ur_wr_en_tmp              = {7'b000_0000, w_ur_wr_en_pre_fill[8:0]};
                    4'd10: r_ur_wr_en_tmp              = {6'b00_0000, w_ur_wr_en_pre_fill[9:0]};
                    4'd11: r_ur_wr_en_tmp              = {5'b0_0000, w_ur_wr_en_pre_fill[10:0]};
                    4'd12: r_ur_wr_en_tmp              = {4'b0000, w_ur_wr_en_pre_fill[11:0]};
                    4'd13: r_ur_wr_en_tmp              = {3'b000, w_ur_wr_en_pre_fill[12:0]};
                    4'd14: r_ur_wr_en_tmp              = {2'b00, w_ur_wr_en_pre_fill[13:0]};
                    4'd15: r_ur_wr_en_tmp              = {1'b0, w_ur_wr_en_pre_fill[14:0]};
                endcase
            end
        end
    end else if(r_wr_ur_per_line_cnt == (r_sum_line_per_line-6'd1)) begin
        if(r_micro_inst_ldb_u_post_fill) begin
            r_ur_wr_en_tmp                             = {UR_BYTE_CNT{1'b1}};
        end else begin
            case (r_send_byte_plus_pad_per_line[3:0])
                4'd0:  r_ur_wr_en_tmp                  = 16'b1111_1111_1111_1111;
                4'd1:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0001;
                4'd2:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0011;
                4'd3:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0111;
                4'd4:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_1111;
                4'd5:  r_ur_wr_en_tmp                  = 16'b0000_0000_0001_1111;
                4'd6:  r_ur_wr_en_tmp                  = 16'b0000_0000_0011_1111;
                4'd7:  r_ur_wr_en_tmp                  = 16'b0000_0000_0111_1111;
                4'd8:  r_ur_wr_en_tmp                  = 16'b0000_0000_1111_1111;
                4'd9:  r_ur_wr_en_tmp                  = 16'b0000_0001_1111_1111;
                4'd10: r_ur_wr_en_tmp                  = 16'b0000_0011_1111_1111;
                4'd11: r_ur_wr_en_tmp                  = 16'b0000_0111_1111_1111;
                4'd12: r_ur_wr_en_tmp                  = 16'b0000_1111_1111_1111;
                4'd13: r_ur_wr_en_tmp                  = 16'b0001_1111_1111_1111;
                4'd14: r_ur_wr_en_tmp                  = 16'b0011_1111_1111_1111;
                4'd15: r_ur_wr_en_tmp                  = 16'b0111_1111_1111_1111;
            endcase
        end
    end else begin
        r_ur_wr_en_tmp                             = {UR_BYTE_CNT{1'b1}};
    end
end

// //get ur_wr_en signal
// always @(*) begin
//     if(r_wr_ur_per_line_cnt == 6'd0) begin
//         if(r_send_byte_plus_pad_per_line >= 10'd16) begin
//             r_ur_wr_en_tmp                         = w_ur_wr_en_pre_fill;
//         end else begin
//             case (r_send_byte_plus_pad_per_line[3:0])
//                 4'd0:  r_ur_wr_en_tmp                  = w_ur_wr_en_pre_fill;
//                 4'd1:  r_ur_wr_en_tmp                  = {15'd0, w_ur_wr_en_pre_fill[0]};
//                 4'd2:  r_ur_wr_en_tmp                  = {14'd0, w_ur_wr_en_pre_fill[1:0]};
//                 4'd3:  r_ur_wr_en_tmp                  = {13'd0, w_ur_wr_en_pre_fill[2:0]};
//                 4'd4:  r_ur_wr_en_tmp                  = {12'd0, w_ur_wr_en_pre_fill[3:0]};
//                 4'd5:  r_ur_wr_en_tmp                  = {11'd0, w_ur_wr_en_pre_fill[4:0]};
//                 4'd6:  r_ur_wr_en_tmp                  = {10'd0, w_ur_wr_en_pre_fill[5:0]};
//                 4'd7:  r_ur_wr_en_tmp                  = {9'd0, w_ur_wr_en_pre_fill[6:0]};
//                 4'd8:  r_ur_wr_en_tmp                  = {8'd0, w_ur_wr_en_pre_fill[7:0]};
//                 4'd9:  r_ur_wr_en_tmp                  = {7'd0, w_ur_wr_en_pre_fill[8:0]};
//                 4'd10: r_ur_wr_en_tmp                  = {6'd0, w_ur_wr_en_pre_fill[9:0]};
//                 4'd11: r_ur_wr_en_tmp                  = {5'd0, w_ur_wr_en_pre_fill[10:0]};
//                 4'd12: r_ur_wr_en_tmp                  = {4'd0, w_ur_wr_en_pre_fill[11:0]};
//                 4'd13: r_ur_wr_en_tmp                  = {3'd0, w_ur_wr_en_pre_fill[12:0]};
//                 4'd14: r_ur_wr_en_tmp                  = {2'd0, w_ur_wr_en_pre_fill[13:0]};
//                 4'd15: r_ur_wr_en_tmp                  = {1'd0, w_ur_wr_en_pre_fill[14:0]};
//             endcase
//         end
//     end else if(r_wr_ur_per_line_cnt == (r_sum_line_per_line-6'd1)) begin
//         case (r_send_byte_plus_pad_per_line[3:0])
//             4'd0:  r_ur_wr_en_tmp                  = 16'b1111_1111_1111_1111;
//             4'd1:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0001;
//             4'd2:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0011;
//             4'd3:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_0111;
//             4'd4:  r_ur_wr_en_tmp                  = 16'b0000_0000_0000_1111;
//             4'd5:  r_ur_wr_en_tmp                  = 16'b0000_0000_0001_1111;
//             4'd6:  r_ur_wr_en_tmp                  = 16'b0000_0000_0011_1111;
//             4'd7:  r_ur_wr_en_tmp                  = 16'b0000_0000_0111_1111;
//             4'd8:  r_ur_wr_en_tmp                  = 16'b0000_0000_1111_1111;
//             4'd9:  r_ur_wr_en_tmp                  = 16'b0000_0001_1111_1111;
//             4'd10: r_ur_wr_en_tmp                  = 16'b0000_0011_1111_1111;
//             4'd11: r_ur_wr_en_tmp                  = 16'b0000_0111_1111_1111;
//             4'd12: r_ur_wr_en_tmp                  = 16'b0000_1111_1111_1111;
//             4'd13: r_ur_wr_en_tmp                  = 16'b0001_1111_1111_1111;
//             4'd14: r_ur_wr_en_tmp                  = 16'b0011_1111_1111_1111;
//             4'd15: r_ur_wr_en_tmp                  = 16'b0111_1111_1111_1111;
//         endcase
//     end else begin
//         r_ur_wr_en_tmp                             = {UR_BYTE_CNT{1'b1}};
//     end
// end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n)
        r_ldb_current_state       <= LDB_IDLE;
    else
        r_ldb_current_state       <= r_ldb_next_state;
end

always @(*) begin
    r_ldb_next_state                                         = r_ldb_current_state;
    case(r_ldb_current_state)
        LDB_IDLE: begin
            // if((w_micro_inst_ldb_u_valid && (w_micro_inst_ldb_u_smc_id_en >= smc_id))) begin
            if((!w_ldb_array_empty && (w_micro_inst_ldb_u_smc_id_en >= smc_id))) begin
                if(w_micro_inst_ldb_u_valid) begin
                    r_ldb_next_state                         = LDB_RECV_DATA;
                end else begin
                    r_ldb_next_state                         = LDB_IDLE;
                end
            end
        end
        LDB_RECV_DATA: begin
            if((r_axism_s_residue_byte_sum_F >= w_ur_send_byte_sum) && (w_ur_send_byte_sum != 0) && (r_wr_ur_line_cnt == (r_wr_ur_line_sum-13'd1))) begin
                r_ldb_next_state                             = LDB_DONE;
            end
        end
        LDB_DONE: begin
            r_ldb_next_state                                 = LDB_IDLE;
        end
        default: begin
            r_ldb_next_state                                 = LDB_IDLE;
        end
    endcase
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        ur_we                                                 <= {UR_BYTE_CNT{1'b0}};
        ur_waddr                                              <= {UR_INTERFACE_ADDR_WIDTH{1'b0}};
        r_ur_waddr                                            <= {UR_INTERFACE_ADDR_WIDTH{1'b0}};
        // r_line_byte_cnt                                       <= 8'd0;
        r_array_tail_post                                     <= 6'd0;
        r_wr_ur_line_cnt                                      <= 13'd0;
        r_wr_ur_per_line_cnt                                  <= 6'd0;
        r_micro_inst_ldb_d_valid                              <= 1'b0;
        r_micro_inst_ldb_d_done                               <= 1'b0;
        r_ldb_rd_cnt                                          <= 3'd0;
    end else begin
        case(r_ldb_current_state)
            LDB_IDLE: begin
                r_micro_inst_ldb_d_valid                      <= 1'b0;
                r_micro_inst_ldb_d_done                       <= 1'b0;

                // if((w_micro_inst_ldb_u_valid && (w_micro_inst_ldb_u_smc_id_en >= smc_id))) begin
                if((!w_ldb_array_empty && (w_micro_inst_ldb_u_smc_id_en >= smc_id))) begin
                    r_ldb_rd_cnt                              <= r_ldb_rd_cnt + 3'd1;

                    //read data from DS to LDB
                    // r_line_byte_cnt                           <= 8'd0;
                    r_ur_waddr                                <= w_micro_inst_ldb_u_ur_addr;
                    r_stride_base_addr                        <= w_micro_inst_ldb_u_ur_addr;
                    // r_wr_ur_line_sum                          <= w_sum_line_per_line;
                    r_wr_ur_line_cnt                          <= 13'd0;
                    r_wr_ur_per_line_cnt                      <= 6'd0;
                end
            end

            LDB_RECV_DATA: begin
                if((r_axism_s_residue_byte_sum_F >= w_ur_send_byte_sum) && (w_ur_send_byte_sum != 0)) begin
                    r_array_tail_post                         <= r_array_tail_post + w_ur_send_byte_sum;
                    r_wr_ur_line_cnt                          <= r_wr_ur_line_cnt + 13'd1;
                    ur_we                                     <= r_ur_wr_en_tmp;
                    ur_waddr                                  <= r_ur_waddr;
                    // ur_wdata                                  <= w_axi_use_intf_data;
                    if(w_valid_addr_range >= 10'd16) begin
                        if(r_wr_ur_per_line_cnt == 6'd0) begin
                            ur_wdata                              <= r_ur_wdata_pre_fill;
                        end else if(r_wr_ur_per_line_cnt == (r_sum_line_per_line-6'd1)) begin
                            ur_wdata                              <= r_ur_wdata_post_fill;
                        end else begin
                            ur_wdata                              <= w_axi_use_intf_data[127:0];
                        end
                    end else begin
                        ur_wdata                                  <= w_ur_wdata_fill_pre_and_post;
                    end
                    
                    if(r_wr_ur_per_line_cnt == (r_sum_line_per_line-6'd1)) begin
                        r_wr_ur_per_line_cnt                  <= 6'd0;
                        r_ur_waddr                            <= r_stride_base_addr + w_shift_line_stride;
                        r_stride_base_addr                    <= r_stride_base_addr + w_shift_line_stride;
                    end else begin
                        r_wr_ur_per_line_cnt                  <= r_wr_ur_per_line_cnt + 6'd1;
                        r_ur_waddr                            <= r_ur_waddr + 15'd16;
                    end
                end else begin
                    ur_we                                     <= {UR_BYTE_CNT{1'b0}};
                end
            end

            LDB_DONE: begin
                ur_we                                         <= {UR_BYTE_CNT{1'b0}};
                r_micro_inst_ldb_d_valid                      <= 1'b1;
                r_micro_inst_ldb_d_done                       <= 1'b1;
                r_micro_inst_ldb_d_inst_id                    <= r_micro_inst_ldb_u_inst_id;
            end

            default: begin
                ur_we                                         <= {UR_BYTE_CNT{1'b0}};
                r_micro_inst_ldb_d_valid                      <= 1'b0;
                r_micro_inst_ldb_d_done                       <= 1'b0;
            end
        endcase
    end
end

//generate crd_ldb_o
always @(posedge clk or negedge rst_n) begin :GEN_CRD_LDB_O
    integer i;

    if(!rst_n) begin
        crd_ldb_o                                             <= 6'd0;
        r_upstream_smc_ldb_valid                              <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_ldb_valid                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_upstream_smc_ldb_busy                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_ldb_busy                                <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_err_crd_ldb_ovf                                     <= 1'b0;
    end else begin
        //save upstream SMC LDB status
        if(smc_id == r_micro_inst_ldb_u_smc_id_en) begin    //the last SMC
            crd_ldb_o                                         <= {r_micro_inst_ldb_d_inst_id, r_micro_inst_ldb_d_done, r_micro_inst_ldb_d_valid};
        end else if(smc_id < r_micro_inst_ldb_u_smc_id_en) begin
            if(w_micro_inst_ldb_d_valid) begin
                if(!r_upstream_smc_ldb_busy[0]) begin
                    r_upstream_smc_ldb_valid[0]               <= w_micro_inst_ldb_d_valid;
                    r_upstream_smc_ldb_done[0]                <= w_micro_inst_ldb_d_done;
                    r_upstream_smc_ldb_inst_id[0]             <= w_micro_inst_ldb_d_inst_id;
                    r_upstream_smc_ldb_busy[0]                <= 1'b1;
                end else if(!r_upstream_smc_ldb_busy[1]) begin
                    r_upstream_smc_ldb_valid[1]               <= w_micro_inst_ldb_d_valid;
                    r_upstream_smc_ldb_done[1]                <= w_micro_inst_ldb_d_done;
                    r_upstream_smc_ldb_inst_id[1]             <= w_micro_inst_ldb_d_inst_id;
                    r_upstream_smc_ldb_busy[1]                <= 1'b1;
                end else if(!r_upstream_smc_ldb_busy[2]) begin
                    r_upstream_smc_ldb_valid[2]               <= w_micro_inst_ldb_d_valid;
                    r_upstream_smc_ldb_done[2]                <= w_micro_inst_ldb_d_done;
                    r_upstream_smc_ldb_inst_id[2]             <= w_micro_inst_ldb_d_inst_id;
                    r_upstream_smc_ldb_busy[2]                <= 1'b1;
                end else begin
                    // v9 (2026-11-02) §27 加固：槽 3 已被占时不再无条件覆盖旧项（旧项被吃掉
                    // 会让配对永久缺半、credit 静默丢失）；改为丢弃新项并拉粘滞 err 供 ILA 取证。
                    // 正常在途 ≤4（dly_queen outstanding 上限），此分支本不应触发。
                    if(!r_upstream_smc_ldb_busy[3]) begin
                        r_upstream_smc_ldb_valid[3]           <= w_micro_inst_ldb_d_valid;
                        r_upstream_smc_ldb_done[3]            <= w_micro_inst_ldb_d_done;
                        r_upstream_smc_ldb_inst_id[3]         <= w_micro_inst_ldb_d_inst_id;
                        r_upstream_smc_ldb_busy[3]            <= 1'b1;
                    end else begin
                        r_err_crd_ldb_ovf                     <= 1'b1;
                    end
                end
            end

            crd_ldb_o[1:0]                                    <= 2'b00;

            //check whether current_smc_ldb_inst_id == upstream_smc_ldb_inst_id
            for(i = 0; i < PARAM_OUTSTANDING_INST_NUM; i = i+1) begin
                if(r_current_smc_ldb_busy[i]) begin
                    if((r_current_smc_ldb_inst_id[i] == r_upstream_smc_ldb_inst_id[0]) && r_upstream_smc_ldb_busy[0]) begin
                        r_current_smc_ldb_busy[i]             <= 1'b0;
                        r_upstream_smc_ldb_busy[0]            <= 1'b0;
                        crd_ldb_o                             <= {r_current_smc_ldb_inst_id[i], r_current_smc_ldb_done[i], r_current_smc_ldb_valid[i]};
                    end else if((r_current_smc_ldb_inst_id[i] == r_upstream_smc_ldb_inst_id[1]) && r_upstream_smc_ldb_busy[1]) begin
                        r_current_smc_ldb_busy[i]             <= 1'b0;
                        r_upstream_smc_ldb_busy[1]            <= 1'b0;
                        crd_ldb_o                             <= {r_current_smc_ldb_inst_id[i], r_current_smc_ldb_done[i], r_current_smc_ldb_valid[i]};
                    end else if((r_current_smc_ldb_inst_id[i] == r_upstream_smc_ldb_inst_id[2]) && r_upstream_smc_ldb_busy[2]) begin
                        r_current_smc_ldb_busy[i]             <= 1'b0;
                        r_upstream_smc_ldb_busy[2]            <= 1'b0;
                        crd_ldb_o                             <= {r_current_smc_ldb_inst_id[i], r_current_smc_ldb_done[i], r_current_smc_ldb_valid[i]};
                    end else if((r_current_smc_ldb_inst_id[i] == r_upstream_smc_ldb_inst_id[3]) && r_upstream_smc_ldb_busy[3]) begin
                        r_current_smc_ldb_busy[i]             <= 1'b0;
                        r_upstream_smc_ldb_busy[3]            <= 1'b0;
                        crd_ldb_o                             <= {r_current_smc_ldb_inst_id[i], r_current_smc_ldb_done[i], r_current_smc_ldb_valid[i]};
                    end
                end
            end
        end else begin
            // v11 (2026-11-03) §31 审计修复：smc_id > en（本指令排除此 SMC）时原代码无赋值，
            // crd_ldb_o 冻结保持。若冻结恰逢上一条指令的包拍，{id,done=1,valid=1} 陈旧包永久
            // 挂线 → 下游每拍重复记账 → outstanding 下溢挂死。排除态必须每拍吐空闲值
            // （id 位保持无害，协议空闲即 {last_id,0,0}）。
            crd_ldb_o[1:0]                              <= 2'b00;
        end

        //save current SMC LDB status
        if(r_micro_inst_ldb_d_valid) begin
            if(!r_current_smc_ldb_busy[0]) begin
                r_current_smc_ldb_valid[0]                    <= r_micro_inst_ldb_d_valid;
                r_current_smc_ldb_done[0]                     <= r_micro_inst_ldb_d_done;
                r_current_smc_ldb_inst_id[0]                  <= r_micro_inst_ldb_d_inst_id;
                r_current_smc_ldb_busy[0]                     <= 1'b1;
            end else if(!r_current_smc_ldb_busy[1]) begin
                r_current_smc_ldb_valid[1]                    <= r_micro_inst_ldb_d_valid;
                r_current_smc_ldb_done[1]                     <= r_micro_inst_ldb_d_done;
                r_current_smc_ldb_inst_id[1]                  <= r_micro_inst_ldb_d_inst_id;
                r_current_smc_ldb_busy[1]                     <= 1'b1;
            end else if(!r_current_smc_ldb_busy[2]) begin
                r_current_smc_ldb_valid[2]                    <= r_micro_inst_ldb_d_valid;
                r_current_smc_ldb_done[2]                     <= r_micro_inst_ldb_d_done;
                r_current_smc_ldb_inst_id[2]                  <= r_micro_inst_ldb_d_inst_id;
                r_current_smc_ldb_busy[2]                     <= 1'b1;
            end else begin
                r_current_smc_ldb_valid[3]                    <= r_micro_inst_ldb_d_valid;
                r_current_smc_ldb_done[3]                     <= r_micro_inst_ldb_d_done;
                r_current_smc_ldb_inst_id[3]                  <= r_micro_inst_ldb_d_inst_id;
                r_current_smc_ldb_busy[3]                     <= 1'b1;
            end 
        end
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        cru_ldbaxi_o                                          <= 104'd0;
    end else begin
        cru_ldbaxi_o                                          <= cru_ldbaxi_i;
    end
end

//lock micro instruction
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_ldb_u_valid                          <= 1'b0;
        r_micro_inst_ldb_u_ur_addr                        <= {UR_ADDR_WIDTH{1'b0}};
        r_micro_inst_ldb_u_ur_wr_line_cnt                 <= 8'd0;
        r_micro_inst_ldb_u_line_byte_cnt                  <= 9'd0;
        r_micro_inst_ldb_u_line_stride                    <= 6'd0;
        r_micro_inst_ldb_u_const                          <= 6'd0;
        r_micro_inst_ldb_u_pre_fill                       <= 1'b0;
        r_micro_inst_ldb_u_post_fill                      <= 1'b0;
        r_micro_inst_ldb_u_inst_id                        <= 4'd0;
        r_micro_inst_ldb_u_smc_id_en                      <= 5'd0;
    end else if(w_micro_inst_ldb_u_valid) begin
        r_micro_inst_ldb_u_valid                          <= w_micro_inst_ldb_u_valid;
        r_micro_inst_ldb_u_ur_addr                        <= w_micro_inst_ldb_u_ur_addr;
        r_micro_inst_ldb_u_ur_wr_line_cnt                 <= w_micro_inst_ldb_u_ur_wr_line_cnt;
        r_micro_inst_ldb_u_line_byte_cnt                  <= w_micro_inst_ldb_u_line_byte_cnt;
        r_micro_inst_ldb_u_line_stride                    <= w_micro_inst_ldb_u_line_stride;
        r_micro_inst_ldb_u_const                          <= w_micro_inst_ldb_u_const;
        r_micro_inst_ldb_u_pre_fill                       <= w_micro_inst_ldb_u_pre_fill;
        r_micro_inst_ldb_u_post_fill                      <= w_micro_inst_ldb_u_post_fill;
        r_micro_inst_ldb_u_inst_id                        <= w_micro_inst_ldb_u_inst_id;
        r_micro_inst_ldb_u_smc_id_en                      <= w_micro_inst_ldb_u_smc_id_en;
        
        r_ur_send_byte_first_sum_lck                      <= r_ur_send_byte_first_sum;
        r_ur_send_byte_last_sum_lck                       <= r_ur_send_byte_last_sum;
        r_sum_line_per_line                               <= w_sum_line_per_line;
        r_wr_ur_line_sum                                  <= w_wr_ur_line_sum;
        r_send_byte_plus_pad_per_line                     <= w_send_byte_plus_pad_per_line;
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        cru_ldb_o                                         <= 56'd0;
    end else begin
        cru_ldb_o                                         <= cru_ldb_i;
    end
end

// 2026-10-31 BAD-A 诊断（v8 探针）：sticky err + FSM 状态观测，无功能影响。
// sticky 解决"响应在 FSM 退出后才到"的采样盲区；判据经本次修正为 SLVERR=4/DECERR=6。
reg r_dbg_axi_err_sticky;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n)
        r_dbg_axi_err_sticky <= 1'b0;
    else if(i_svalid && axi_err)
        r_dbg_axi_err_sticky <= 1'b1;
end
assign o_dbg_axi_err_sticky = r_dbg_axi_err_sticky;
assign o_dbg_ldbaxi_state   = r_ldbaxi_current_state;
assign o_dbg_ldb_state      = r_ldb_current_state;

endmodule
