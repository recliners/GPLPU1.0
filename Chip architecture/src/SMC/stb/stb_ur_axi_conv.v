//=========================================================================
// Project:     AIACC
// File:        stb_ur_axi_conv.v
// Module:      stb_ur_axi_conv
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
// - ADDR_WIDTH   : Address bus width in bits (default: 32)
// - INTLV_STEP   : SMC interleave step

//=========================================================================
// Revision History:
// v0.1 - 2025-11-6  - Initial version
//
//=========================================================================

`timescale 1ns/1ps
module stb_ur_axi_conv#( parameter DATA_WIDTH                     = 128,
                     parameter ADDR_WIDTH                     = 40,
                     parameter UR_BYTE_CNT                    = DATA_WIDTH/8,
                     parameter UR_ADDR_WIDTH                  = 15,
                     parameter UR_INTERFACE_ADDR_WIDTH        = 15,
                     parameter AXI_ID_WIDTH                   = 3,
                     parameter PARAM_UR_BYTE_CNT              = 16,
                     parameter PARAM_OUTSTANDING_INST_NUM     = 4,
                     parameter PARAM_AXI_EN                   = 1
    ) (
    input                                     clk,
    input                                     rst_n,
          
    //axi side signal          
    output reg [AXI_ID_WIDTH-1:0]             o_mid,
    output reg [ADDR_WIDTH-1:0]               o_maddr,
    output reg                                o_mread,
    output reg                                o_mwrite,
    output reg [3:0]                          o_mlen,
    output reg [2:0]                          o_msize,
    output reg [1:0]                          o_mburst,
    output reg [3:0]                          o_mcache,
    output reg [2:0]                          o_mport,
    output reg [DATA_WIDTH-1:0]               o_mdata,
    output reg [UR_BYTE_CNT-1:0]              o_mwstrb,
    input                                     i_saccept,
    input      [2:0]                          i_sresp,
              
    input  [4:0]                              smc_id,

    //ur side signal
    output reg                                o_ur_re,        
    output reg [UR_INTERFACE_ADDR_WIDTH-1:0]  o_ur_addr, 
    input      [DATA_WIDTH-1:0]               i_ur_rdata,                    //random data input

    //micro instruction
    input      [49:0]                         cru_stb_i,
    output reg [49:0]                         cru_stb_o,
    input      [101:0]                        cru_stbaxi_i,
    output reg [101:0]                        cru_stbaxi_o,
    input      [5:0]                          crd_stb_i,
    output reg [5:0]                          crd_stb_o,
    input      [6:0]                          crd_stbaxi_i,
    output reg [6:0]                          crd_stbaxi_o,
    
    //AXI-Stream Master
    output reg                                axism_m_tvalid,
    input                                     axism_m_tready,
    output reg [DATA_WIDTH-1:0]               axism_m_tdata,
    output reg [UR_BYTE_CNT-1:0]              axism_m_tstrb,
    output reg [UR_BYTE_CNT-1:0]              axism_m_tkeep,
    output reg                                axism_m_tlast,
    output reg [1:0]                          axism_m_tid,
    output reg [3:0]                          axism_m_tdest,
    output reg [DATA_WIDTH-1:0]               axism_m_tuser,

    //AXI-Stream Slave
    input                                     axism_s_tvalid,
    output reg                                axism_s_tready,
    input      [DATA_WIDTH-1:0]               axism_s_tdata,
    input      [UR_BYTE_CNT-1:0]              axism_s_tstrb,
    input      [UR_BYTE_CNT-1:0]              axism_s_tkeep,
    input                                     axism_s_tlast,
    input      [1:0]                          axism_s_tid,
    input      [3:0]                          axism_s_tdest,
    input      [DATA_WIDTH-1:0]               axism_s_tuser,

    // 2026-10-31 BAD-A 主口瘫痪诊断（v8 探针）：状态/握手观测口，纯输出无功能影响
    input                                     i_svalid,   // GM 响应有效（stb_top 原悬空，接上仅用于 sticky err 观测）
    output wire [4:0]                         o_dbg_stbaxi_state,
    output wire [4:0]                         o_dbg_stb_state,
    output wire                               o_dbg_axi_err_sticky
);

localparam  STB_IDLE                   = 5'b0_0001;
localparam  STB_RECV_DATA              = 5'b0_0100;
localparam  STB_DONE                   = 5'b1_0000;

localparam  STBAXI_IDLE                = 5'b0_0001;
localparam  STBAXI_RECV_BUFFER         = 5'b0_0010;
localparam  STBAXI_RECV_DATA           = 5'b0_0100;
localparam  STBAXI_DONE                = 5'b1_0000;

localparam  ARRAY_DEPTH                = 64;
localparam  RD_WR_ARRAY_DEPTH          = $clog2(ARRAY_DEPTH);
// 2026-10-31 BAD-A 修复：GM(GIF) sresp={axi_resp[1:0],是写} 编码下
// 写 SLVERR=5、写 DECERR=7（6 是读 DECERR，旧判据把写 DECERR 判漏 → err 全隐身）
localparam  AXI_SLVERR_W               = 3'd5;
localparam  AXI_DECERR_W               = 3'd7;

reg                                    axism_s_tvalid_F;
reg  [DATA_WIDTH-1:0]                  axism_s_tdata_F;

// reg  [UR_INTERFACE_ADDR_WIDTH-1:0]     r_ur_raddr_axi;    //UR data send to DDR across AXI
reg  [UR_INTERFACE_ADDR_WIDTH-1:0]     r_ur_raddr_ldb;    //UR data send to LDB
      
reg  [4:0]                             r_stb_current_state;
reg  [4:0]                             r_stb_next_state;
reg  [4:0]                             r_stbaxi_current_state;
reg  [4:0]                             r_stbaxi_next_state;
reg                                    r_ur_re_sync1;
reg                                    r_ur_re_sync2;
reg                                    r_ur_re_sync3;
reg  [5:0]                             r_line_byte_cnt;
reg  [UR_BYTE_CNT-1:0]                 r_first_data_strb;
reg  [UR_BYTE_CNT-1:0]                 r_first_data_strb_lck;
reg  [UR_BYTE_CNT-1:0]                 r_first_data_strb_tmp;
reg  [UR_BYTE_CNT-1:0]                 r_last_data_strb;
reg  [UR_BYTE_CNT-1:0]                 r_last_data_strb_lck;
reg  [5:0]                             r_single_line_cnt;
wire [5:0]                             w_sum_line_per_line;
reg  [5:0]                             r_sum_line_per_line;

reg                                    r_micro_inst_stb_u_valid;
reg  [UR_ADDR_WIDTH-1:0]               r_micro_inst_stb_u_ur_addr;        //user addr
reg  [7:0]                             r_micro_inst_stb_u_ur_rd_line_cnt;
reg  [8:0]                             r_micro_inst_stb_u_line_byte_cnt;
reg  [5:0]                             r_micro_inst_stb_u_line_stride;
reg  [3:0]                             r_micro_inst_stb_u_inst_id;
reg  [4:0]                             r_micro_inst_stb_u_smc_id_en;
reg  [1:0]                             r_micro_inst_stb_u_tid;
reg                                    r_micro_inst_stb_d_valid;
reg                                    r_micro_inst_stb_d_done;
reg  [3:0]                             r_micro_inst_stb_d_inst_id;

// v11 (2026-11-03)：合并槽3 溢出粘滞 err（与 ldb v9 加固对称，供 ILA 取证）
reg                                    r_err_crd_stb_ovf;
reg                                    r_err_crd_stbaxi_ovf;
(* mark_debug = "true", keep = "true" *) wire dbg_err_crd_stb_ovf;
(* mark_debug = "true", keep = "true" *) wire dbg_err_crd_stbaxi_ovf;
assign dbg_err_crd_stb_ovf    = r_err_crd_stb_ovf;
assign dbg_err_crd_stbaxi_ovf = r_err_crd_stbaxi_ovf;

reg                                    r_micro_inst_stbaxi_u_valid;
reg  [3:0]                             r_micro_inst_stbaxi_u_first_byte_strb;
reg  [3:0]                             r_micro_inst_stbaxi_u_last_byte_strb;
reg  [3:0]                             r_micro_inst_stbaxi_u_brst;
reg  [ADDR_WIDTH-1:0]                  r_micro_inst_stbaxi_u_gr_base_addr;   // outside sram addr
reg  [ADDR_WIDTH-1:0]                  r_micro_inst_stbaxi_u_gr_intlv_addr;
reg  [3:0]                             r_micro_inst_stbaxi_u_inst_id;
reg  [4:0]                             r_micro_inst_stbaxi_u_smc_id_en;
reg                                    r_micro_inst_stbaxi_d_valid;
reg                                    r_micro_inst_stbaxi_d_done;
reg  [3:0]                             r_micro_inst_stbaxi_d_inst_id;
reg                                    r_micro_inst_stbaxi_d_err;

reg  [127:0]                           r_ur_data_reg_array[15:0];       //store UR data
reg  [4:0]                             r_rd_ur_array_cnt;
reg  [4:0]                             r_wr_ur_array_cnt;
reg  [4:0]                             r_wr_ur_array_cnt_F1;
reg  [4:0]                             r_wr_ur_array_cnt_F2;
reg  [4:0]                             r_wr_ur_array_cnt_F3;
reg  [4:0]                             r_wr_ur_array_cnt_F4;
reg  [UR_ADDR_WIDTH-1:0]               r_rd_ur_cnt_single_burst;
reg  [UR_ADDR_WIDTH-1:0]               r_wr_ur_cnt_single_burst;
reg  [DATA_WIDTH-1:0]                  r_ur_rdata_F1;
reg  [DATA_WIDTH-1:0]                  r_ur_rdata_F2;
reg  [DATA_WIDTH-1:0]                  r_ur_rdata_F2_sort;
wire                                   w_ur_reg_array_empty;
reg  [UR_ADDR_WIDTH-1:0]               r_stride_base_addr;
reg  [5:0]                             r_wr_ur_cnt;

reg  [3:0]                             r_burst_send_len;
reg  [ADDR_WIDTH-1:0]                  r_ddr_base_addr;       //outside ram base address

reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stb_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stb_done;
reg  [3:0]                             r_upstream_smc_stb_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stb_busy;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stb_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stb_done;
reg  [3:0]                             r_current_smc_stb_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stb_busy;

reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stbaxi_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stbaxi_done;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stbaxi_err;
reg  [3:0]                             r_upstream_smc_stbaxi_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_upstream_smc_stbaxi_busy;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stbaxi_valid;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stbaxi_done;
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stbaxi_err;
reg  [3:0]                             r_current_smc_stbaxi_inst_id [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0]  r_current_smc_stbaxi_busy;

wire                                   w_micro_inst_stb_u_valid;
wire [UR_ADDR_WIDTH-1:0]               w_micro_inst_stb_u_ur_addr;        //user addr
wire [7:0]                             w_micro_inst_stb_u_ur_rd_line_cnt;
wire [8:0]                             w_micro_inst_stb_u_line_byte_cnt;
wire [5:0]                             w_micro_inst_stb_u_line_stride;
wire [3:0]                             w_micro_inst_stb_u_inst_id;
wire [4:0]                             w_micro_inst_stb_u_smc_id_en;
wire [1:0]                             w_micro_inst_stb_u_tid;
wire                                   w_micro_inst_stb_d_valid;
wire                                   w_micro_inst_stb_d_done;
wire [3:0]                             w_micro_inst_stb_d_inst_id;

wire                                   w_micro_inst_stbaxi_u_valid;
wire [3:0]                             w_micro_inst_stbaxi_u_first_byte_strb;
wire [3:0]                             w_micro_inst_stbaxi_u_last_byte_strb;
wire [3:0]                             w_micro_inst_stbaxi_u_brst;
wire [ADDR_WIDTH-1:0]                  w_micro_inst_stbaxi_u_gr_base_addr;   // outside sram addr
wire [ADDR_WIDTH-1:0]                  w_micro_inst_stbaxi_u_gr_intlv_addr;
wire [3:0]                             w_micro_inst_stbaxi_u_inst_id;
wire [4:0]                             w_micro_inst_stbaxi_u_smc_id_en;
wire                                   w_micro_inst_stbaxi_d_valid;
wire                                   w_micro_inst_stbaxi_d_done;
wire [3:0]                             w_micro_inst_stbaxi_d_inst_id;
wire                                   w_micro_inst_stbaxi_d_err;
wire [8:0]                             w_sum_line_per_line_tmp;

wire                                   w_ur_data_valid;

wire [UR_INTERFACE_ADDR_WIDTH-1:0]     w_shift_line_stride;
reg  [UR_INTERFACE_ADDR_WIDTH-1:0]     r_shift_line_stride;
wire [UR_ADDR_WIDTH-1:0]               w_rd_ur_line_sum;    //need read UR line sum
reg  [UR_ADDR_WIDTH-1:0]               r_rd_ur_line_sum;    //need read UR line sum
wire [3:0]                             w_residue_addr_last_line;
wire [15:0]                            w_first_mwstrb;
wire [15:0]                            w_last_mwstrb;

reg   [5:0]                            r_axism_s_recv_byte_sum;
reg   [5:0]                            r_axism_s_residue_byte_sum=0;
reg   [5:0]                            r_axism_s_residue_byte_sum_F;
wire  [4:0]                            w_axi_send_byte_first_sum;
reg   [4:0]                            r_axi_send_byte_first_sum;
wire  [4:0]                            w_axi_send_byte_last_sum;
reg   [4:0]                            r_axi_send_byte_last_sum;
wire  [4:0]                            w_axi_send_byte_sum;
wire  [UR_BYTE_CNT-1:0]                w_axism_s_valid_byte;
reg   [7:0]                            r_data_array [ARRAY_DEPTH-1:0];
reg   [5:0]                            r_array_head_post;
reg   [5:0]                            r_array_tail_post;    //low address
reg   [7:0]                            r_axism_s_tdata_array [15:0];
reg   [DATA_WIDTH-1:0]                 r_axi_use_intf_data;

wire                                   axi_err;

reg  [49:0]                            r_stb_inst_array [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [101:0]                           r_stbaxi_inst_array [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [2:0]                             r_stb_rd_cnt;
reg  [2:0]                             r_stb_wr_cnt;
reg  [2:0]                             r_stbaxi_rd_cnt;
reg  [2:0]                             r_stbaxi_wr_cnt;

wire                                   w_stb_array_empty;
wire                                   w_stbaxi_array_empty;

assign w_stb_array_empty                     = (r_stb_rd_cnt == r_stb_wr_cnt);
assign w_stbaxi_array_empty                  = (r_stbaxi_rd_cnt == r_stbaxi_wr_cnt);

//restore instruction of stb and stbaxi
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_stb_wr_cnt                                   <= 3'd0;
        r_stbaxi_wr_cnt                                <= 3'd0;
    end else begin
        if(cru_stb_i[0]) begin
            r_stb_wr_cnt                               <= r_stb_wr_cnt + 3'd1;
            r_stb_inst_array[r_stb_wr_cnt[1:0]]        <= cru_stb_i;
        end

        if(cru_stbaxi_i[0]) begin
            r_stbaxi_wr_cnt                            <= r_stbaxi_wr_cnt + 3'd1;
            r_stbaxi_inst_array[r_stbaxi_wr_cnt[1:0]]  <= cru_stbaxi_i;
        end
    end
end

assign axi_err                                   = ((i_sresp == AXI_SLVERR_W) || (i_sresp == AXI_DECERR_W));

assign w_micro_inst_stb_u_valid                  = r_stb_inst_array[r_stb_rd_cnt[1:0]][0] && (r_stb_current_state == STB_IDLE) && (!w_stb_array_empty);
assign w_micro_inst_stb_u_ur_addr                = r_stb_inst_array[r_stb_rd_cnt[1:0]][15:1];
assign w_micro_inst_stb_u_ur_rd_line_cnt         = r_stb_inst_array[r_stb_rd_cnt[1:0]][23:16];
assign w_micro_inst_stb_u_line_byte_cnt          = r_stb_inst_array[r_stb_rd_cnt[1:0]][32:24];
assign w_micro_inst_stb_u_line_stride            = r_stb_inst_array[r_stb_rd_cnt[1:0]][38:33];
assign w_micro_inst_stb_u_inst_id                = r_stb_inst_array[r_stb_rd_cnt[1:0]][42:39];
assign w_micro_inst_stb_u_smc_id_en              = r_stb_inst_array[r_stb_rd_cnt[1:0]][47:43];
assign w_micro_inst_stb_u_tid                    = r_stb_inst_array[r_stb_rd_cnt[1:0]][49:48];

assign w_micro_inst_stb_d_valid                  = crd_stb_i[0];
assign w_micro_inst_stb_d_done                   = crd_stb_i[1];
assign w_micro_inst_stb_d_inst_id                = crd_stb_i[5:2];

assign w_shift_line_stride                       = (w_micro_inst_stb_u_line_stride << 4);
assign w_ur_reg_array_empty                      = (r_rd_ur_array_cnt == r_wr_ur_array_cnt_F4);    //UR data delay 2 cycle, flop 2 cycle

assign w_sum_line_per_line_tmp                   = w_micro_inst_stb_u_ur_addr[3:0] + w_micro_inst_stb_u_line_byte_cnt;
assign w_sum_line_per_line                       = w_sum_line_per_line_tmp[8:4] + 6'd1;
// assign w_sum_line_per_line                       = {w_micro_inst_stb_u_ur_addr[3:0] + w_micro_inst_stb_u_line_byte_cnt}[8:4] + 6'd1;
assign w_rd_ur_line_sum                          = w_micro_inst_stb_u_ur_rd_line_cnt * w_sum_line_per_line;
assign w_residue_addr_last_line                  = w_sum_line_per_line_tmp[3:0] + 4'd1;
// assign w_residue_addr_last_line                  = {w_micro_inst_stb_u_ur_addr[3:0] + w_micro_inst_stb_u_line_byte_cnt}[3:0] + 4'd1;

assign w_micro_inst_stbaxi_u_valid               = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][0] && (r_stbaxi_current_state == STBAXI_IDLE);
assign w_micro_inst_stbaxi_u_first_byte_strb     = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][4:1];
assign w_micro_inst_stbaxi_u_last_byte_strb      = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][8:5];
assign w_micro_inst_stbaxi_u_brst                = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][12:9];
assign w_micro_inst_stbaxi_u_gr_base_addr        = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][52:13];
assign w_micro_inst_stbaxi_u_gr_intlv_addr       = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][92:53];
assign w_micro_inst_stbaxi_u_inst_id             = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][96:93];
assign w_micro_inst_stbaxi_u_smc_id_en           = r_stbaxi_inst_array[r_stbaxi_rd_cnt[1:0]][101:97];

assign w_micro_inst_stbaxi_d_valid               = crd_stbaxi_i[0];
assign w_micro_inst_stbaxi_d_done                = crd_stbaxi_i[1];
assign w_micro_inst_stbaxi_d_inst_id             = crd_stbaxi_i[5:2];
assign w_micro_inst_stbaxi_d_err                 = crd_stbaxi_i[6];

//get last byte valid
assign w_last_mwstrb    = (r_micro_inst_stbaxi_u_last_byte_strb == 4'h0) ? 16'b1111_1111_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h1) ? 16'b0000_0000_0000_0001 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h2) ? 16'b0000_0000_0000_0011 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h3) ? 16'b0000_0000_0000_0111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h4) ? 16'b0000_0000_0000_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h5) ? 16'b0000_0000_0001_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h6) ? 16'b0000_0000_0011_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h7) ? 16'b0000_0000_0111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h8) ? 16'b0000_0000_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'h9) ? 16'b0000_0001_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'ha) ? 16'b0000_0011_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'hb) ? 16'b0000_0111_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'hc) ? 16'b0000_1111_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'hd) ? 16'b0001_1111_1111_1111 :
                          (r_micro_inst_stbaxi_u_last_byte_strb == 4'he) ? 16'b0011_1111_1111_1111 : 16'b0111_1111_1111_1111;

//get first byte valid
assign w_first_mwstrb    = (r_micro_inst_stbaxi_u_first_byte_strb == 4'h0) ? 16'b1111_1111_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h1) ? 16'b0000_0000_0000_0001 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h2) ? 16'b0000_0000_0000_0011 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h3) ? 16'b0000_0000_0000_0111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h4) ? 16'b0000_0000_0000_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h5) ? 16'b0000_0000_0001_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h6) ? 16'b0000_0000_0011_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h7) ? 16'b0000_0000_0111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h8) ? 16'b0000_0000_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'h9) ? 16'b0000_0001_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'ha) ? 16'b0000_0011_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'hb) ? 16'b0000_0111_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'hc) ? 16'b0000_1111_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'hd) ? 16'b0001_1111_1111_1111 :
                           (r_micro_inst_stbaxi_u_first_byte_strb == 4'he) ? 16'b0011_1111_1111_1111 : 16'b0111_1111_1111_1111;

//base address of current SMC
always @(*) begin
    r_ddr_base_addr = {ADDR_WIDTH{1'b0}};

    case (smc_id)
        5'd0:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr;
        5'd1:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd2:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd3:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd4:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2);
        5'd5:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd6:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd7:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd8:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3);
        5'd9:     r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd10:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd11:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd12:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2);
        5'd13:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd14:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd15:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd16:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4);
        5'd17:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd18:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd19:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd20:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2);
        5'd21:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd22:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd23:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd24:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3);
        5'd25:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd26:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd27:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd28:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2);
        5'd29:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        5'd30:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1);
        5'd31:    r_ddr_base_addr = r_micro_inst_stbaxi_u_gr_base_addr + (r_micro_inst_stbaxi_u_gr_intlv_addr << 4) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 3) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 2) + (r_micro_inst_stbaxi_u_gr_intlv_addr << 1) + r_micro_inst_stbaxi_u_gr_intlv_addr;
        // default:  r_ddr_base_addr = {ADDR_WIDTH{1'b0}};
    endcase
end

//lock micro instruction
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_stbaxi_u_valid                       <= 1'b0;
        r_micro_inst_stbaxi_u_first_byte_strb             <= 4'd0;
        r_micro_inst_stbaxi_u_last_byte_strb              <= 4'd0;
        r_micro_inst_stbaxi_u_brst                        <= 4'd0;
        r_micro_inst_stbaxi_u_gr_base_addr                <= {ADDR_WIDTH{1'b0}};
        r_micro_inst_stbaxi_u_gr_intlv_addr               <= {ADDR_WIDTH{1'b0}};
        r_micro_inst_stbaxi_u_inst_id                     <= 4'd0;
        r_micro_inst_stbaxi_u_smc_id_en                   <= 5'd0;
    end else if(w_micro_inst_stbaxi_u_valid) begin
        r_micro_inst_stbaxi_u_valid                       <= w_micro_inst_stbaxi_u_valid          ;
        r_micro_inst_stbaxi_u_first_byte_strb             <= w_micro_inst_stbaxi_u_first_byte_strb;
        r_micro_inst_stbaxi_u_last_byte_strb              <= w_micro_inst_stbaxi_u_last_byte_strb ;
        r_micro_inst_stbaxi_u_brst                        <= w_micro_inst_stbaxi_u_brst           ;
        r_micro_inst_stbaxi_u_gr_base_addr                <= w_micro_inst_stbaxi_u_gr_base_addr   ;
        r_micro_inst_stbaxi_u_gr_intlv_addr               <= w_micro_inst_stbaxi_u_gr_intlv_addr  ;
        r_micro_inst_stbaxi_u_inst_id                     <= w_micro_inst_stbaxi_u_inst_id        ;
        r_micro_inst_stbaxi_u_smc_id_en                   <= w_micro_inst_stbaxi_u_smc_id_en      ;
        
        r_axi_send_byte_first_sum                         <= w_axi_send_byte_first_sum;
        r_axi_send_byte_last_sum                          <= w_axi_send_byte_last_sum;
    end
end

//get user register address
// always @(*) begin
//     r_ur_raddr_axi                     = {UR_INTERFACE_ADDR_WIDTH{1'b0}};

//     case (r_burst_send_len)
//         4'd0  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr;             //duo to UR size = 8(bank)*256(depth)=2048, so shidt left 11
//         4'd1  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr +  w_shift_line_stride;
//         4'd2  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 1);
//         4'd3  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 1) +  w_shift_line_stride;
//         4'd4  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 2);
//         4'd5  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 2) +  w_shift_line_stride;
//         4'd6  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 2) + (w_shift_line_stride << 1);
//         4'd7  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 2) + (w_shift_line_stride << 1) +  w_shift_line_stride;
//         4'd8  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3);
//         4'd9  : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) +  w_shift_line_stride;
//         4'd10 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 1);
//         4'd11 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 1) +  w_shift_line_stride;
//         4'd12 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 2);
//         4'd13 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 2) +  w_shift_line_stride;
//         4'd14 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 2) + (w_shift_line_stride << 1);
//         4'd15 : r_ur_raddr_axi         = r_micro_inst_stb_u_ur_addr + (w_shift_line_stride << 3) + (w_shift_line_stride << 2) + (w_shift_line_stride << 1) + w_shift_line_stride;
//     endcase
// end

//first 
always @(*) begin
    // case (r_micro_inst_stb_u_ur_addr[3:0])
    case (w_micro_inst_stb_u_ur_addr[3:0])
        4'd0:  r_first_data_strb_tmp     = 16'b1111_1111_1111_1111;
        4'd1:  r_first_data_strb_tmp     = 16'b0111_1111_1111_1111;
        4'd2:  r_first_data_strb_tmp     = 16'b0011_1111_1111_1111;
        4'd3:  r_first_data_strb_tmp     = 16'b0001_1111_1111_1111;
        4'd4:  r_first_data_strb_tmp     = 16'b0000_1111_1111_1111;
        4'd5:  r_first_data_strb_tmp     = 16'b0000_0111_1111_1111;
        4'd6:  r_first_data_strb_tmp     = 16'b0000_0011_1111_1111;
        4'd7:  r_first_data_strb_tmp     = 16'b0000_0001_1111_1111;
        4'd8:  r_first_data_strb_tmp     = 16'b0000_0000_1111_1111;
        4'd9:  r_first_data_strb_tmp     = 16'b0000_0000_0111_1111;
        4'd10: r_first_data_strb_tmp     = 16'b0000_0000_0011_1111;
        4'd11: r_first_data_strb_tmp     = 16'b0000_0000_0001_1111;
        4'd12: r_first_data_strb_tmp     = 16'b0000_0000_0000_1111;
        4'd13: r_first_data_strb_tmp     = 16'b0000_0000_0000_0111;
        4'd14: r_first_data_strb_tmp     = 16'b0000_0000_0000_0011;
        4'd15: r_first_data_strb_tmp     = 16'b0000_0000_0000_0001;
    endcase
end

always @(*) begin
    case(w_micro_inst_stb_u_line_byte_cnt)
        9'd0:    r_first_data_strb        = {15'd0, r_first_data_strb_tmp[0]};
        9'd1:    r_first_data_strb        = {14'd0, r_first_data_strb_tmp[1:0]};
        9'd2:    r_first_data_strb        = {13'd0, r_first_data_strb_tmp[2:0]};
        9'd3:    r_first_data_strb        = {12'd0, r_first_data_strb_tmp[3:0]};
        9'd4:    r_first_data_strb        = {11'd0, r_first_data_strb_tmp[4:0]};
        9'd5:    r_first_data_strb        = {10'd0, r_first_data_strb_tmp[5:0]};
        9'd6:    r_first_data_strb        = {9'd0, r_first_data_strb_tmp[6:0]};
        9'd7:    r_first_data_strb        = {8'd0, r_first_data_strb_tmp[7:0]};
        9'd8:    r_first_data_strb        = {7'd0, r_first_data_strb_tmp[8:0]};
        9'd9:    r_first_data_strb        = {6'd0, r_first_data_strb_tmp[9:0]};
        9'd10:   r_first_data_strb        = {5'd0, r_first_data_strb_tmp[10:0]};
        9'd11:   r_first_data_strb        = {4'd0, r_first_data_strb_tmp[11:0]};
        9'd12:   r_first_data_strb        = {3'd0, r_first_data_strb_tmp[12:0]};
        9'd13:   r_first_data_strb        = {2'd0, r_first_data_strb_tmp[13:0]};
        9'd14:   r_first_data_strb        = {1'd0, r_first_data_strb_tmp[14:0]};
        9'd15:   r_first_data_strb        = r_first_data_strb_tmp[15:0];
        default: r_first_data_strb        = r_first_data_strb_tmp[15:0];
    endcase
end

//last 
always @(*) begin
    case (w_residue_addr_last_line[3:0])
        4'd0:  r_last_data_strb         = 16'b1111_1111_1111_1111;
        4'd1:  r_last_data_strb         = 16'b0000_0000_0000_0001;
        4'd2:  r_last_data_strb         = 16'b0000_0000_0000_0011;
        4'd3:  r_last_data_strb         = 16'b0000_0000_0000_0111;
        4'd4:  r_last_data_strb         = 16'b0000_0000_0000_1111;
        4'd5:  r_last_data_strb         = 16'b0000_0000_0001_1111;
        4'd6:  r_last_data_strb         = 16'b0000_0000_0011_1111;
        4'd7:  r_last_data_strb         = 16'b0000_0000_0111_1111;
        4'd8:  r_last_data_strb         = 16'b0000_0000_1111_1111;
        4'd9:  r_last_data_strb         = 16'b0000_0001_1111_1111;
        4'd10: r_last_data_strb         = 16'b0000_0011_1111_1111;
        4'd11: r_last_data_strb         = 16'b0000_0111_1111_1111;
        4'd12: r_last_data_strb         = 16'b0000_1111_1111_1111;
        4'd13: r_last_data_strb         = 16'b0001_1111_1111_1111;
        4'd14: r_last_data_strb         = 16'b0011_1111_1111_1111;
        4'd15: r_last_data_strb         = 16'b0111_1111_1111_1111;
    endcase
end

//new data valid byte is in LSB
always @(*) begin
    case (r_micro_inst_stb_u_ur_addr[3:0])
        4'd0:  r_ur_rdata_F2_sort         = r_ur_rdata_F2;
        4'd1:  r_ur_rdata_F2_sort         = {8'd0, r_ur_rdata_F2[127:8]};
        4'd2:  r_ur_rdata_F2_sort         = {16'd0, r_ur_rdata_F2[127:16]};
        4'd3:  r_ur_rdata_F2_sort         = {24'd0, r_ur_rdata_F2[127:24]};
        4'd4:  r_ur_rdata_F2_sort         = {32'd0, r_ur_rdata_F2[127:32]};
        4'd5:  r_ur_rdata_F2_sort         = {40'd0, r_ur_rdata_F2[127:40]};
        4'd6:  r_ur_rdata_F2_sort         = {48'd0, r_ur_rdata_F2[127:48]};
        4'd7:  r_ur_rdata_F2_sort         = {56'd0, r_ur_rdata_F2[127:56]};
        4'd8:  r_ur_rdata_F2_sort         = {64'd0, r_ur_rdata_F2[127:64]};
        4'd9:  r_ur_rdata_F2_sort         = {72'd0, r_ur_rdata_F2[127:72]};
        4'd10: r_ur_rdata_F2_sort         = {80'd0, r_ur_rdata_F2[127:80]};
        4'd11: r_ur_rdata_F2_sort         = {88'd0, r_ur_rdata_F2[127:88]};
        4'd12: r_ur_rdata_F2_sort         = {96'd0, r_ur_rdata_F2[127:96]};
        4'd13: r_ur_rdata_F2_sort         = {104'd0, r_ur_rdata_F2[127:104]};
        4'd14: r_ur_rdata_F2_sort         = {112'd0, r_ur_rdata_F2[127:112]};
        4'd15: r_ur_rdata_F2_sort         = {120'd0, r_ur_rdata_F2[127:120]};
    endcase
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_stb_current_state                                   <= STB_IDLE;
    end else begin
        r_stb_current_state                                   <= r_stb_next_state;
    end
end

always @(*) begin
    r_stb_next_state                                        = r_stb_current_state;
    case(r_stb_current_state)
        STB_IDLE: begin
            // if(w_micro_inst_stb_u_valid && (w_micro_inst_stb_u_smc_id_en >= smc_id)) begin
            if(!w_stb_array_empty && (w_micro_inst_stb_u_smc_id_en >= smc_id)) begin
                if(w_micro_inst_stb_u_valid) begin
                    r_stb_next_state                        = STB_RECV_DATA;
                end else begin
                    r_stb_next_state                        = STB_IDLE;
                end
            end
        end

        STB_RECV_DATA: begin
            if((axism_m_tvalid && axism_m_tready) && ((r_rd_ur_cnt_single_burst+15'd1) == r_rd_ur_line_sum)) begin
                r_stb_next_state                            = STB_DONE;
            end
        end

        STB_DONE: begin
            r_stb_next_state                                = STB_IDLE;
        end

        default: begin
            r_stb_next_state                                = STB_IDLE;
        end
    endcase
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        o_ur_re                                                <= 1'b0;
        o_ur_addr                                              <= {UR_INTERFACE_ADDR_WIDTH{1'b0}};
        r_line_byte_cnt                                       <= 6'd0;
        r_micro_inst_stb_d_valid                              <= 1'b0;
        r_micro_inst_stb_d_done                               <= 1'b0;
        r_micro_inst_stb_d_inst_id                            <= 4'd0;
        axism_m_tid                                           <= 2'd0;
        axism_m_tdest                                         <= 4'd0;
        axism_m_tuser                                         <= {DATA_WIDTH{1'b0}};
        axism_m_tvalid                                        <= 1'b0;
        axism_m_tdata                                         <= {DATA_WIDTH{1'b0}};
        axism_m_tstrb                                         <= {UR_BYTE_CNT{1'b0}};
        axism_m_tkeep                                         <= {UR_BYTE_CNT{1'b0}};
        axism_m_tlast                                         <= 1'b0;
        r_wr_ur_array_cnt                                     <= 5'd0;
        r_rd_ur_array_cnt                                     <= 5'd0;
        r_rd_ur_cnt_single_burst                              <= 15'd0;
        r_wr_ur_cnt_single_burst                              <= 15'd0;
        r_single_line_cnt                                     <= 8'd0;

        r_stb_rd_cnt                                          <= 3'd0;
    end else begin
        case(r_stb_current_state)
            STB_IDLE: begin
                r_micro_inst_stb_d_valid                      <= 1'b0;
                r_micro_inst_stb_d_done                       <= 1'b0;
                r_wr_ur_cnt                                   <= 6'd0;
                // if(w_micro_inst_stb_u_valid && (w_micro_inst_stb_u_smc_id_en >= smc_id)) begin
                if(!w_stb_array_empty && (w_micro_inst_stb_u_smc_id_en >= smc_id)) begin
                    r_stb_rd_cnt                              <= r_stb_rd_cnt + 3'd1;

                    if(w_micro_inst_stb_u_valid) begin
                        o_ur_re                               <= 1'b1;
                        o_ur_addr                             <= w_micro_inst_stb_u_ur_addr;
                        r_wr_ur_array_cnt                     <= r_wr_ur_array_cnt + 5'd1;
                        // r_line_byte_cnt                           <= 6'd1;
                        // r_line_byte_cnt                           <= 6'd0;
                        r_wr_ur_cnt_single_burst              <= 15'd0;
                        r_rd_ur_cnt_single_burst              <= 15'd0;
                        r_single_line_cnt                     <= 8'd1;
                        // r_single_line_cnt                         <= 8'd0;
                        // r_stride_base_addr                        <= w_micro_inst_stb_u_ur_addr;
                        r_sum_line_per_line                   <= w_sum_line_per_line;
                        
                        axism_m_tstrb                         <= r_first_data_strb;
                        axism_m_tkeep                         <= r_first_data_strb;
                        //read next UR address
                        if(w_sum_line_per_line == 6'd1) begin
                            r_ur_raddr_ldb                    <= w_micro_inst_stb_u_ur_addr + w_shift_line_stride;
                            r_stride_base_addr                <= w_micro_inst_stb_u_ur_addr + w_shift_line_stride;
                            r_line_byte_cnt                   <= 6'd0;
                            // r_single_line_cnt                     <= 8'd0;
                        end else begin
                            r_ur_raddr_ldb                    <= w_micro_inst_stb_u_ur_addr + 15'd16;
                            r_stride_base_addr                <= w_micro_inst_stb_u_ur_addr;
                            r_line_byte_cnt                   <= r_line_byte_cnt + 6'd1;
                            // r_single_line_cnt                     <= r_single_line_cnt + 8'd1;
                        end
                    end else begin
                        o_ur_re                               <= 1'b0;
                        o_ur_addr                             <= {UR_INTERFACE_ADDR_WIDTH{1'b0}};
                    end
                end else begin
                    o_ur_re                                   <= 1'b0;
                    o_ur_addr                                 <= {UR_INTERFACE_ADDR_WIDTH{1'b0}};
                end
            end

            STB_RECV_DATA: begin
                if(w_ur_data_valid) begin
                    if(r_wr_ur_cnt == 6'd0) begin
                        r_ur_data_reg_array[r_wr_ur_array_cnt_F4[3:0]]                  <= r_ur_rdata_F2_sort; 
                    end else begin
                        r_ur_data_reg_array[r_wr_ur_array_cnt_F4[3:0]]                  <= r_ur_rdata_F2; 
                    end
                    if(r_wr_ur_cnt == (r_sum_line_per_line-6'd1)) begin
                        r_wr_ur_cnt                           <= 6'd0;
                    end else begin
                        r_wr_ur_cnt                           <= r_wr_ur_cnt + 6'd1;
                    end
                end
                if(r_wr_ur_cnt_single_burst == (r_rd_ur_line_sum-15'd1)) begin
                    o_ur_re                                   <= 1'b0;
                end else begin
                    if((r_wr_ur_array_cnt[3:0] == r_rd_ur_array_cnt[3:0]) && (r_wr_ur_array_cnt[4] ^ r_rd_ur_array_cnt[4])) begin    //UR array is full
                        o_ur_re                               <= 1'b0;
                    end else begin    //UR array is not full
                        o_ur_re                               <= 1'b1;
                        o_ur_addr                             <= r_ur_raddr_ldb;
                        r_wr_ur_array_cnt                     <= r_wr_ur_array_cnt + 5'd1;
                        r_wr_ur_cnt_single_burst              <= r_wr_ur_cnt_single_burst + 15'd1;
                        // if(r_line_byte_cnt == (r_sum_line_per_line-6'd1)) begin
                        //     r_line_byte_cnt                   <= 6'd0;
                        //     r_ur_raddr_ldb                    <= r_stride_base_addr + r_shift_line_stride;
                        //     r_stride_base_addr                <= r_stride_base_addr + r_shift_line_stride;
                        // end else begin
                        //     r_line_byte_cnt                   <= r_line_byte_cnt + 6'd1;
                        //     r_ur_raddr_ldb                    <= r_ur_raddr_ldb + 15'd16;
                        // end
                        
                        if(r_line_byte_cnt == (r_sum_line_per_line-6'd1)) begin
                            r_line_byte_cnt                   <= 6'd0;
                            r_ur_raddr_ldb                    <= r_stride_base_addr + r_shift_line_stride;
                            r_stride_base_addr                <= r_stride_base_addr + r_shift_line_stride;
                        end else begin
                            r_line_byte_cnt                   <= r_line_byte_cnt + 6'd1;
                            r_ur_raddr_ldb                    <= r_ur_raddr_ldb + 15'd16;
                        end
                    end
                end
                //send reg array data to DS across AXI-Stream
                
                // axism_m_tkeep                                 <= {UR_BYTE_CNT{1'b1}};
                axism_m_tid                                   <= r_micro_inst_stb_u_tid;

                // if(axism_m_tvalid && axism_m_tready) begin
                //     if(r_single_line_cnt == 6'd0) begin
                //         r_single_line_cnt                     <= r_single_line_cnt + 6'd1;
                //         axism_m_tstrb                         <= r_first_data_strb_lck;
                //     end else if(r_single_line_cnt == (r_sum_line_per_line-6'd1)) begin
                //         r_single_line_cnt                     <= 6'd0;
                //         axism_m_tstrb                         <= r_last_data_strb_lck;
                //     end else begin
                //         r_single_line_cnt                     <= r_single_line_cnt + 6'd1;
                //         axism_m_tstrb                         <= {UR_BYTE_CNT{1'b1}};
                //     end
                // end

                // if(axism_m_tvalid && axism_m_tready) begin
                //     if(r_single_line_cnt == 6'd0) begin
                //         if(r_single_line_cnt == (r_sum_line_per_line-6'd1)) begin
                //             r_single_line_cnt                 <= 6'd0;
                //         end else begin
                //             r_single_line_cnt                 <= r_single_line_cnt + 6'd1;
                //         end

                //         axism_m_tstrb                         <= r_first_data_strb_lck;
                //     end else if(r_single_line_cnt == (r_sum_line_per_line-6'd1)) begin
                //         r_single_line_cnt                     <= 6'd0;
                //         axism_m_tstrb                         <= r_last_data_strb_lck;
                //     end else begin
                //         r_single_line_cnt                     <= r_single_line_cnt + 6'd1;
                //         axism_m_tstrb                         <= {UR_BYTE_CNT{1'b1}};
                //     end
                // end

                if(axism_m_tvalid && axism_m_tready) begin
                    if(r_sum_line_per_line == 6'd1) begin
                        axism_m_tstrb                         <= r_first_data_strb_lck;
                        axism_m_tkeep                         <= r_first_data_strb_lck;
                    end else begin
                        if(r_single_line_cnt == 6'd0) begin
                            // if(r_single_line_cnt == (r_sum_line_per_line-6'd1)) begin
                            //     r_single_line_cnt                 <= 6'd0;
                            // end else begin
                            //     r_single_line_cnt                 <= r_single_line_cnt + 6'd1;
                            // end
                            r_single_line_cnt                     <= r_single_line_cnt + 6'd1;
    
                            axism_m_tstrb                         <= r_first_data_strb_lck;
                            axism_m_tkeep                         <= r_first_data_strb_lck;
                        end else if(r_single_line_cnt == (r_sum_line_per_line-6'd1)) begin
                            r_single_line_cnt                     <= 6'd0;
                            axism_m_tstrb                         <= r_last_data_strb_lck;
                            axism_m_tkeep                         <= r_last_data_strb_lck;
                        end else begin
                            r_single_line_cnt                     <= r_single_line_cnt + 6'd1;
                            axism_m_tstrb                         <= {UR_BYTE_CNT{1'b1}};
                            axism_m_tkeep                         <= {UR_BYTE_CNT{1'b1}};
                        end
                    end
                end

                if((((r_rd_ur_cnt_single_burst == (r_rd_ur_line_sum-15'd2)) && (r_rd_ur_line_sum >= 15'd2)) && axism_m_tvalid && axism_m_tready) || (r_rd_ur_line_sum == 15'd1) ) begin
                    axism_m_tlast                             <= 1'b1;
                end else if(axism_m_tvalid && axism_m_tready) begin
                    axism_m_tlast                             <= 1'b0;
                end else if(axism_m_tlast && (r_rd_ur_line_sum == 15'd1)) begin
                    axism_m_tlast                             <= 1'b0;
                end

                if(!w_ur_reg_array_empty && !axism_m_tvalid) begin
                    axism_m_tvalid                            <= 1'b1;
                    axism_m_tdata                             <= r_ur_data_reg_array[r_rd_ur_array_cnt[3:0]];
                end else if(axism_m_tvalid & axism_m_tready) begin
                    if(r_rd_ur_cnt_single_burst < (r_rd_ur_line_sum-15'd1)) begin
                        r_rd_ur_array_cnt                     <= r_rd_ur_array_cnt + 5'd1;
                        r_rd_ur_cnt_single_burst              <= r_rd_ur_cnt_single_burst + 8'd1;
                        axism_m_tdata                         <= r_ur_data_reg_array[r_rd_ur_array_cnt[3:0] + 1'b1];
                    end else begin
                        r_rd_ur_array_cnt                     <= r_rd_ur_array_cnt + 5'd1;
                        axism_m_tvalid                        <= 1'b0;
                        // axism_m_tlast                         <= 1'b0;
                    end
                end else if(axism_m_tvalid & !axism_m_tready) begin
                    axism_m_tdata                             <= r_ur_data_reg_array[r_rd_ur_array_cnt[3:0]];
                end
            end

            STB_DONE: begin
                o_ur_re                                       <= 1'b0;
                r_micro_inst_stb_d_valid                      <= 1'b1;
                r_micro_inst_stb_d_done                       <= 1'b1;
                r_micro_inst_stb_d_inst_id                    <= r_micro_inst_stb_u_inst_id;
                axism_m_tvalid                                <= 1'b0;
                axism_m_tlast                                 <= 1'b0;
            end

            default: begin
                o_ur_re                                       <= 1'b0;
                r_micro_inst_stb_d_valid                      <= 1'b0;
                r_micro_inst_stb_d_done                       <= 1'b0;
                axism_m_tvalid                                <= 1'b0;
                axism_m_tlast                                 <= 1'b0;
            end
        endcase
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_stbaxi_current_state                                <= STBAXI_IDLE;
    end else begin
        r_stbaxi_current_state                                <= r_stbaxi_next_state;
    end
end

//generate crd_stb_o
always @(posedge clk or negedge rst_n) begin :GEN_CRD_STB_O
    integer i;

    if(!rst_n) begin
        crd_stb_o                                             <= 6'd0;
        r_upstream_smc_stb_valid                              <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_stb_valid                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_upstream_smc_stb_busy                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_stb_busy                                <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_err_crd_stb_ovf                                     <= 1'b0;
    end else begin
        //save upstream SMC stb status
        if(smc_id == r_micro_inst_stb_u_smc_id_en) begin    //the last SMC
            crd_stb_o                                         <= {r_micro_inst_stb_d_inst_id, r_micro_inst_stb_d_done, r_micro_inst_stb_d_valid};
        end else if(smc_id < r_micro_inst_stb_u_smc_id_en) begin
            if(w_micro_inst_stb_d_valid) begin
                if(!r_upstream_smc_stb_busy[0]) begin
                    r_upstream_smc_stb_valid[0]               <= w_micro_inst_stb_d_valid;
                    r_upstream_smc_stb_done[0]                <= w_micro_inst_stb_d_done;
                    r_upstream_smc_stb_inst_id[0]             <= w_micro_inst_stb_d_inst_id;
                    r_upstream_smc_stb_busy[0]                <= 1'b1;
                end else if(!r_upstream_smc_stb_busy[1]) begin
                    r_upstream_smc_stb_valid[1]               <= w_micro_inst_stb_d_valid;
                    r_upstream_smc_stb_done[1]                <= w_micro_inst_stb_d_done;
                    r_upstream_smc_stb_inst_id[1]             <= w_micro_inst_stb_d_inst_id;
                    r_upstream_smc_stb_busy[1]                <= 1'b1;
                end else if(!r_upstream_smc_stb_busy[2]) begin
                    r_upstream_smc_stb_valid[2]               <= w_micro_inst_stb_d_valid;
                    r_upstream_smc_stb_done[2]                <= w_micro_inst_stb_d_done;
                    r_upstream_smc_stb_inst_id[2]             <= w_micro_inst_stb_d_inst_id;
                    r_upstream_smc_stb_busy[2]                <= 1'b1;
                end else begin
                    // v11 (2026-11-03)：与 ldb v9 加固对称 —— 槽3 已被占时不再无条件覆盖旧项
                    // （旧项被吃掉会让配对永久缺半、credit 静默丢失）；改为丢弃新项并拉粘滞
                    // err 供 ILA 取证。正常在途 ≤4（dly_queen outstanding 上限），本不应触发。
                    if(!r_upstream_smc_stb_busy[3]) begin
                        r_upstream_smc_stb_valid[3]           <= w_micro_inst_stb_d_valid;
                        r_upstream_smc_stb_done[3]            <= w_micro_inst_stb_d_done;
                        r_upstream_smc_stb_inst_id[3]         <= w_micro_inst_stb_d_inst_id;
                        r_upstream_smc_stb_busy[3]            <= 1'b1;
                    end else begin
                        r_err_crd_stb_ovf                     <= 1'b1;
                    end
                end
            end

            crd_stb_o[1:0]                                    <= 2'b00;

            //check whether current_smc_stb_inst_id == upstream_smc_stb_inst_id
            for(i = 0; i < PARAM_OUTSTANDING_INST_NUM; i = i+1) begin
                if(r_current_smc_stb_busy[i]) begin
                    if((r_current_smc_stb_inst_id[i] == r_upstream_smc_stb_inst_id[0]) && r_upstream_smc_stb_busy[0]) begin
                        r_current_smc_stb_busy[i]             <= 1'b0;
                        r_upstream_smc_stb_busy[0]            <= 1'b0;
                        crd_stb_o                             <= {r_current_smc_stb_inst_id[i], r_current_smc_stb_done[i], r_current_smc_stb_valid[i]};
                    end else if((r_current_smc_stb_inst_id[i] == r_upstream_smc_stb_inst_id[1]) && r_upstream_smc_stb_busy[1]) begin
                        r_current_smc_stb_busy[i]             <= 1'b0;
                        r_upstream_smc_stb_busy[1]            <= 1'b0;
                        crd_stb_o                             <= {r_current_smc_stb_inst_id[i], r_current_smc_stb_done[i], r_current_smc_stb_valid[i]};
                    end else if((r_current_smc_stb_inst_id[i] == r_upstream_smc_stb_inst_id[2]) && r_upstream_smc_stb_busy[2]) begin
                        r_current_smc_stb_busy[i]             <= 1'b0;
                        r_upstream_smc_stb_busy[2]            <= 1'b0;
                        crd_stb_o                             <= {r_current_smc_stb_inst_id[i], r_current_smc_stb_done[i], r_current_smc_stb_valid[i]};
                    end else if((r_current_smc_stb_inst_id[i] == r_upstream_smc_stb_inst_id[3]) && r_upstream_smc_stb_busy[3]) begin
                        r_current_smc_stb_busy[i]             <= 1'b0;
                        r_upstream_smc_stb_busy[3]            <= 1'b0;
                        crd_stb_o                             <= {r_current_smc_stb_inst_id[i], r_current_smc_stb_done[i], r_current_smc_stb_valid[i]};
                    end
                end
            end
        end else begin
            // v11 (2026-11-03) §31 审计修复：smc_id > en（本指令排除此 SMC）时原代码无赋值，
            // crd_stb_o 冻结保持。若冻结恰逢上一条指令的包拍，{id,done=1,valid=1} 陈旧包永久
            // 挂线 → 下游每拍重复记账 → outstanding 下溢挂死。排除态必须每拍吐空闲值。
            crd_stb_o[1:0]                              <= 2'b00;
        end
        //save current SMC stb status
        if(r_micro_inst_stb_d_valid) begin
            if(!r_current_smc_stb_busy[0]) begin
                r_current_smc_stb_valid[0]                    <= r_micro_inst_stb_d_valid;
                r_current_smc_stb_done[0]                     <= r_micro_inst_stb_d_done;
                r_current_smc_stb_inst_id[0]                  <= r_micro_inst_stb_d_inst_id;
                r_current_smc_stb_busy[0]                     <= 1'b1;
            end else if(!r_current_smc_stb_busy[1]) begin
                r_current_smc_stb_valid[1]                    <= r_micro_inst_stb_d_valid;
                r_current_smc_stb_done[1]                     <= r_micro_inst_stb_d_done;
                r_current_smc_stb_inst_id[1]                  <= r_micro_inst_stb_d_inst_id;
                r_current_smc_stb_busy[1]                     <= 1'b1;
            end else if(!r_current_smc_stb_busy[2]) begin
                r_current_smc_stb_valid[2]                    <= r_micro_inst_stb_d_valid;
                r_current_smc_stb_done[2]                     <= r_micro_inst_stb_d_done;
                r_current_smc_stb_inst_id[2]                  <= r_micro_inst_stb_d_inst_id;
                r_current_smc_stb_busy[2]                     <= 1'b1;
            end else begin
                r_current_smc_stb_valid[3]                    <= r_micro_inst_stb_d_valid;
                r_current_smc_stb_done[3]                     <= r_micro_inst_stb_d_done;
                r_current_smc_stb_inst_id[3]                  <= r_micro_inst_stb_d_inst_id;
                r_current_smc_stb_busy[3]                     <= 1'b1;
            end 
        end
    end
end

assign w_axi_send_byte_first_sum            = (w_micro_inst_stbaxi_u_first_byte_strb == 4'd0) ? 5'd16 : w_micro_inst_stbaxi_u_first_byte_strb;
assign w_axi_send_byte_last_sum             = (w_micro_inst_stbaxi_u_last_byte_strb  == 4'd0) ? 5'd16 : w_micro_inst_stbaxi_u_last_byte_strb;
assign w_axi_send_byte_sum                  = (r_burst_send_len == 4'd0)                       ? r_axi_send_byte_first_sum :
                                              (r_burst_send_len == r_micro_inst_stbaxi_u_brst) ? r_axi_send_byte_last_sum  : 5'd16;
assign w_axism_s_valid_byte                 = axism_s_tkeep & axism_s_tstrb;

// always @(*) begin :GEN_DATA_CONVERSION
//     integer i;

//     for (i = 0; i < 16; i = i + 1) begin
//         r_axism_s_tdata_array[i]       =  axism_s_tdata[8*i +: 8];
//     end
// end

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

//send byte count
always @(*) begin
    r_axism_s_residue_byte_sum = r_axism_s_residue_byte_sum_F;
    if(axism_s_tready && axism_s_tvalid) begin
        if ((r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum) && i_saccept && ((r_stbaxi_current_state == STBAXI_RECV_BUFFER) || (r_stbaxi_current_state == STBAXI_RECV_DATA))) begin
            r_axism_s_residue_byte_sum               = r_axism_s_residue_byte_sum_F + r_axism_s_recv_byte_sum - w_axi_send_byte_sum;    //receiving while sending
        end else begin
            r_axism_s_residue_byte_sum               = r_axism_s_residue_byte_sum_F + r_axism_s_recv_byte_sum;    //only receive
        end
    end else if(i_saccept && (r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum) && ((r_stbaxi_current_state == STBAXI_RECV_BUFFER) || (r_stbaxi_current_state == STBAXI_RECV_DATA))) begin
        r_axism_s_residue_byte_sum                   = r_axism_s_residue_byte_sum_F - w_axi_send_byte_sum;    //only send
    end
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
                r_axi_use_intf_data[i*8 +: 8]     = r_data_array[i+r_array_tail_post-64];
            end else begin
                r_axi_use_intf_data[i*8 +: 8]     = r_data_array[i+r_array_tail_post];
            end
        end
    end
endgenerate

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_array_head_post                            <= 6'd0;
        r_axism_s_residue_byte_sum_F                 <= 6'd0;
        axism_s_tready                               <= 1'b0;    // 2026-10-31 补复位（本块单驱动，原 :1070 注释行属他块不可复位）
    end else begin
        axism_s_tready                               <= r_axism_s_residue_byte_sum < (ARRAY_DEPTH-32);    //if less than 128bit, go on receive data
        r_axism_s_residue_byte_sum_F                 <= r_axism_s_residue_byte_sum;
        if(axism_s_tready && axism_s_tvalid) begin
            r_array_head_post                        <= r_array_head_post + r_axism_s_recv_byte_sum;
        end
    end
end

always @(*) begin
    r_stbaxi_next_state                                        = r_stbaxi_current_state;
    case(r_stbaxi_current_state)
        STBAXI_IDLE: begin
            // if(w_micro_inst_stbaxi_u_valid && (w_micro_inst_stbaxi_u_smc_id_en >= smc_id)) begin
            if(!w_stbaxi_array_empty && (w_micro_inst_stbaxi_u_smc_id_en >= smc_id)) begin
                if(w_micro_inst_stbaxi_u_valid) begin
                    r_stbaxi_next_state                        = STBAXI_RECV_BUFFER;
                end else begin
                    r_stbaxi_next_state                        = STBAXI_IDLE;
                end
            end
        end

        STBAXI_RECV_BUFFER: begin
            // 2026-10-31 wrfix 配置骰子修复：必须与输出块/residue 记账同受
            // i_saccept 门控。saccept=0 拍停留本状态，不得推进任何指针。
            if(i_saccept && (r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum)) begin
                if(r_burst_send_len == r_micro_inst_stbaxi_u_brst) begin
                    r_stbaxi_next_state                        = STBAXI_DONE;
                end else begin
                    r_stbaxi_next_state                        = STBAXI_RECV_DATA;
                end
            end
        end

        STBAXI_RECV_DATA: begin
            if(i_saccept) begin
                if(r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum) begin
                    if(r_burst_send_len == r_micro_inst_stbaxi_u_brst) begin
                        r_stbaxi_next_state                    = STBAXI_DONE;
                    end
                end else begin
                    r_stbaxi_next_state                        = STBAXI_RECV_BUFFER;
                end
            end
        end

        STBAXI_DONE: begin
            if(i_saccept) begin
                r_stbaxi_next_state                            = STBAXI_IDLE;
            end
        end

        default: begin
            r_stbaxi_next_state                                = STBAXI_IDLE;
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
        o_mport                                               <= 3'd0;
        o_mdata                                               <= {DATA_WIDTH{1'b0}};
        o_mwstrb                                              <= {UR_BYTE_CNT{1'b0}};
        // axism_s_tready                                        <= 1'b0;
        r_array_tail_post                                     <= 6'd0;
        r_burst_send_len                                      <= 4'd0;   // 2026-10-31 补复位（原仅 IDLE 清零）
        r_micro_inst_stbaxi_d_valid                           <= 1'b0;
        r_micro_inst_stbaxi_d_done                            <= 1'b0;

        r_stbaxi_rd_cnt                                       <= 3'd0;
    end else begin
        case(r_stbaxi_current_state)
            STBAXI_IDLE: begin
                r_micro_inst_stbaxi_d_valid                  <= 1'b0;
                r_micro_inst_stbaxi_d_done                   <= 1'b0;

                //receive data from DS
                // if(w_micro_inst_stbaxi_u_valid && (w_micro_inst_stbaxi_u_smc_id_en >= smc_id)) begin
                if(!w_stbaxi_array_empty && (w_micro_inst_stbaxi_u_smc_id_en >= smc_id)) begin
                    r_stbaxi_rd_cnt                          <= r_stbaxi_rd_cnt + 3'd1;

                    // axism_s_tready                           <= 1'b0;
                    r_burst_send_len                         <= 4'd0;
                    o_msize                                  <= 3'b100;                  //16Byte
                    o_mburst                                 <= 2'b01;                   //INCR
                    o_mwrite                                 <= 1'b0;
                end
            end

            STBAXI_RECV_BUFFER: begin
                // 2026-10-31 wrfix 配置骰子修复：原代码未门控 i_saccept。
                // saccept=0 拍 GM 未收数，但 tail/r_burst_send_len/o_mwrite
                // 照走，而 residue 记账（组合块）有 saccept 门控 → 每命中一次
                // residue 虚增 16B → 缓冲假盈余 → 后续 burst 重放陈旧字节 /
                // tready 提前关闭堵死 DS。板上 8 SMC 共享 BMC 时 saccept=0
                // 覆盖 burst 首拍常态化（route2 密集流量），逐配置时序骰子
                // 决定命中与否 → 同 bit 逐配置随机失效。与 RECV_DATA 对齐门控。
                if(i_saccept) begin
                    if(r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum) begin
                        r_array_tail_post                    <= r_array_tail_post + w_axi_send_byte_sum;
                        o_mwrite                             <= 1'b1;
                        o_maddr                              <= r_ddr_base_addr;
                        o_mlen                               <= r_micro_inst_stbaxi_u_brst;
                        o_mdata                              <= r_axi_use_intf_data;
                        if(r_burst_send_len == r_micro_inst_stbaxi_u_brst) begin    //last data
                            o_mwstrb                         <= w_last_mwstrb;
                        end else if(r_burst_send_len == 4'd0) begin    //first data
                            o_mwstrb                         <= w_first_mwstrb;
                            r_burst_send_len                 <= r_burst_send_len + 4'd1;
                        end else begin
                            o_mwstrb                         <= {UR_BYTE_CNT{1'b1}};
                            r_burst_send_len                 <= r_burst_send_len + 4'd1;
                        end
                    end else begin
                        o_mwrite                             <= 1'b0;
                    end
                end
            end

            STBAXI_RECV_DATA: begin
                if(i_saccept) begin
                    if(r_axism_s_residue_byte_sum_F >= w_axi_send_byte_sum) begin
                        r_array_tail_post                    <= r_array_tail_post + w_axi_send_byte_sum;
                        o_mwrite                             <= 1'b1;
                        o_maddr                              <= r_ddr_base_addr;
                        o_mlen                               <= r_micro_inst_stbaxi_u_brst;
                        o_mdata                              <= r_axi_use_intf_data;
                        if(r_burst_send_len == r_micro_inst_stbaxi_u_brst) begin    //last data
                            o_mwstrb                         <= w_last_mwstrb;
                        end else if(r_burst_send_len == 4'd0) begin    //first data
                            o_mwstrb                         <= w_first_mwstrb;
                            r_burst_send_len                 <= r_burst_send_len + 4'd1;
                        end else begin
                            o_mwstrb                         <= {UR_BYTE_CNT{1'b1}};
                            r_burst_send_len                 <= r_burst_send_len + 4'd1;
                        end
                    end else begin
                        o_mwrite                             <= 1'b0;
                    end
                end
            end

            STBAXI_DONE: begin
                if(i_saccept) begin
                    o_mwrite                                 <= 1'b0;
                    r_micro_inst_stbaxi_d_valid              <= 1'b1;
                    r_micro_inst_stbaxi_d_done               <= 1'b1;
                    r_micro_inst_stbaxi_d_inst_id            <= r_micro_inst_stbaxi_u_inst_id;
                    // axism_s_tready                           <= 1'b0;
                    axism_s_tvalid_F                         <= 1'b0;
                end
            end

            default: begin
                o_mwrite                                     <= 1'b0;
                r_micro_inst_stbaxi_d_valid                  <= 1'b0;
                r_micro_inst_stbaxi_d_done                   <= 1'b0;
                // axism_s_tready                               <= 1'b0;
            end
        endcase
    end
end

//generate crd_stbaxi_o
always @(posedge clk or negedge rst_n) begin :GEN_CRD_STBAXI_O
    integer i;

    if(!rst_n) begin
        crd_stbaxi_o                                             <= 7'd0;
        r_err_crd_stbaxi_ovf                                     <= 1'b0;
        r_upstream_smc_stbaxi_valid                              <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_stbaxi_valid                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_upstream_smc_stbaxi_busy                               <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        r_current_smc_stbaxi_busy                                <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
    end else begin
        //save upstream SMC stbAXI status
        if(smc_id == r_micro_inst_stbaxi_u_smc_id_en) begin    //the last SMC
            crd_stbaxi_o                                         <= {r_micro_inst_stbaxi_d_err, r_micro_inst_stbaxi_d_inst_id, r_micro_inst_stbaxi_d_done, r_micro_inst_stbaxi_d_valid};
        end else if(smc_id < r_micro_inst_stbaxi_u_smc_id_en) begin
            if(w_micro_inst_stbaxi_d_valid) begin
                if(!r_upstream_smc_stbaxi_busy[0]) begin
                    r_upstream_smc_stbaxi_valid[0]               <= w_micro_inst_stbaxi_d_valid;
                    r_upstream_smc_stbaxi_done[0]                <= w_micro_inst_stbaxi_d_done;
                    r_upstream_smc_stbaxi_inst_id[0]             <= w_micro_inst_stbaxi_d_inst_id;
                    r_upstream_smc_stbaxi_err[0]                 <= w_micro_inst_stbaxi_d_err;
                    r_upstream_smc_stbaxi_busy[0]                <= 1'b1;
                end else if(!r_upstream_smc_stbaxi_busy[1]) begin
                    r_upstream_smc_stbaxi_valid[1]               <= w_micro_inst_stbaxi_d_valid;
                    r_upstream_smc_stbaxi_done[1]                <= w_micro_inst_stbaxi_d_done;
                    r_upstream_smc_stbaxi_inst_id[1]             <= w_micro_inst_stbaxi_d_inst_id;
                    r_upstream_smc_stbaxi_err[1]                 <= w_micro_inst_stbaxi_d_err;
                    r_upstream_smc_stbaxi_busy[1]                <= 1'b1;
                end else if(!r_upstream_smc_stbaxi_busy[2]) begin
                    r_upstream_smc_stbaxi_valid[2]               <= w_micro_inst_stbaxi_d_valid;
                    r_upstream_smc_stbaxi_done[2]                <= w_micro_inst_stbaxi_d_done;
                    r_upstream_smc_stbaxi_inst_id[2]             <= w_micro_inst_stbaxi_d_inst_id;
                    r_upstream_smc_stbaxi_err[2]                 <= w_micro_inst_stbaxi_d_err;
                    r_upstream_smc_stbaxi_busy[2]                <= 1'b1;
                end else begin
                    // v11 (2026-11-03)：与 ldb v9 加固对称 —— 槽3 满不再覆盖旧项，丢弃新项
                    // 并拉粘滞 err 供 ILA 取证。
                    if(!r_upstream_smc_stbaxi_busy[3]) begin
                        r_upstream_smc_stbaxi_valid[3]           <= w_micro_inst_stbaxi_d_valid;
                        r_upstream_smc_stbaxi_done[3]            <= w_micro_inst_stbaxi_d_done;
                        r_upstream_smc_stbaxi_inst_id[3]         <= w_micro_inst_stbaxi_d_inst_id;
                        r_upstream_smc_stbaxi_err[3]             <= w_micro_inst_stbaxi_d_err;
                        r_upstream_smc_stbaxi_busy[3]            <= 1'b1;
                    end else begin
                        r_err_crd_stbaxi_ovf                     <= 1'b1;
                    end
                end
            end

            crd_stbaxi_o[1:0]                                    <= 2'b00;

            //check whether current_smc_stbaxi_inst_id == upstream_smc_stbaxi_inst_id
            for(i = 0; i < PARAM_OUTSTANDING_INST_NUM; i = i+1) begin
                if(r_current_smc_stbaxi_busy[i]) begin
                    if((r_current_smc_stbaxi_inst_id[i] == r_upstream_smc_stbaxi_inst_id[0]) && r_upstream_smc_stbaxi_busy[0]) begin
                        r_current_smc_stbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_stbaxi_busy[0]            <= 1'b0;
                        crd_stbaxi_o                             <= {r_current_smc_stbaxi_err[i] | r_upstream_smc_stbaxi_err[0], r_current_smc_stbaxi_inst_id[i], r_current_smc_stbaxi_done[i], r_current_smc_stbaxi_valid[i]};
                    end else if((r_current_smc_stbaxi_inst_id[i] == r_upstream_smc_stbaxi_inst_id[1]) && r_upstream_smc_stbaxi_busy[1]) begin
                        r_current_smc_stbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_stbaxi_busy[1]            <= 1'b0;
                        crd_stbaxi_o                             <= {r_current_smc_stbaxi_err[i] | r_upstream_smc_stbaxi_err[1], r_current_smc_stbaxi_inst_id[i], r_current_smc_stbaxi_done[i], r_current_smc_stbaxi_valid[i]};
                    end else if((r_current_smc_stbaxi_inst_id[i] == r_upstream_smc_stbaxi_inst_id[2]) && r_upstream_smc_stbaxi_busy[2]) begin
                        r_current_smc_stbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_stbaxi_busy[2]            <= 1'b0;
                        crd_stbaxi_o                             <= {r_current_smc_stbaxi_err[i] | r_upstream_smc_stbaxi_err[2], r_current_smc_stbaxi_inst_id[i], r_current_smc_stbaxi_done[i], r_current_smc_stbaxi_valid[i]};
                    end else if((r_current_smc_stbaxi_inst_id[i] == r_upstream_smc_stbaxi_inst_id[3]) && r_upstream_smc_stbaxi_busy[3]) begin
                        r_current_smc_stbaxi_busy[i]             <= 1'b0;
                        r_upstream_smc_stbaxi_busy[3]            <= 1'b0;
                        crd_stbaxi_o                             <= {r_current_smc_stbaxi_err[i] | r_upstream_smc_stbaxi_err[3], r_current_smc_stbaxi_inst_id[i], r_current_smc_stbaxi_done[i], r_current_smc_stbaxi_valid[i]};
                    end
                end
            end
        end else begin
            // v11 (2026-11-03)：同 GEN_CRD_STB_O —— 排除态清 done/valid 防陈旧包冻结。
            crd_stbaxi_o[1:0]                           <= 2'b00;
        end

        //save current SMC stbAXI status
        if(r_micro_inst_stbaxi_d_valid) begin
            if(!r_current_smc_stbaxi_busy[0]) begin
                r_current_smc_stbaxi_valid[0]                    <= r_micro_inst_stbaxi_d_valid;
                r_current_smc_stbaxi_done[0]                     <= r_micro_inst_stbaxi_d_done;
                r_current_smc_stbaxi_inst_id[0]                  <= r_micro_inst_stbaxi_d_inst_id;
                r_current_smc_stbaxi_err[0]                      <= r_micro_inst_stbaxi_d_err;
                r_current_smc_stbaxi_busy[0]                     <= 1'b1;
            end else if(!r_current_smc_stbaxi_busy[1]) begin
                r_current_smc_stbaxi_valid[1]                    <= r_micro_inst_stbaxi_d_valid;
                r_current_smc_stbaxi_done[1]                     <= r_micro_inst_stbaxi_d_done;
                r_current_smc_stbaxi_inst_id[1]                  <= r_micro_inst_stbaxi_d_inst_id;
                r_current_smc_stbaxi_err[1]                      <= r_micro_inst_stbaxi_d_err;
                r_current_smc_stbaxi_busy[1]                     <= 1'b1;
            end else if(!r_current_smc_stbaxi_busy[2]) begin
                r_current_smc_stbaxi_valid[2]                    <= r_micro_inst_stbaxi_d_valid;
                r_current_smc_stbaxi_done[2]                     <= r_micro_inst_stbaxi_d_done;
                r_current_smc_stbaxi_inst_id[2]                  <= r_micro_inst_stbaxi_d_inst_id;
                r_current_smc_stbaxi_err[2]                      <= r_micro_inst_stbaxi_d_err;
                r_current_smc_stbaxi_busy[2]                     <= 1'b1;
            end else begin
                r_current_smc_stbaxi_valid[3]                    <= r_micro_inst_stbaxi_d_valid;
                r_current_smc_stbaxi_done[3]                     <= r_micro_inst_stbaxi_d_done;
                r_current_smc_stbaxi_inst_id[3]                  <= r_micro_inst_stbaxi_d_inst_id;
                r_current_smc_stbaxi_err[3]                      <= r_micro_inst_stbaxi_d_err;
                r_current_smc_stbaxi_busy[3]                     <= 1'b1;
            end 
        end
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_stbaxi_d_err                              <= 1'b0;
    end else begin
        if((r_stbaxi_current_state == STBAXI_RECV_BUFFER) || (r_stbaxi_current_state == STBAXI_RECV_DATA) || (r_stbaxi_current_state == STBAXI_DONE)) begin
            if(axi_err) begin
                r_micro_inst_stbaxi_d_err                       <= 1'b1;
            end
        end else begin
            r_micro_inst_stbaxi_d_err                           <= 1'b0;
        end
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        cru_stbaxi_o                                          <= 102'd0;
    end else begin
        cru_stbaxi_o                                          <= cru_stbaxi_i;
    end
end

//lock micro instruction
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_micro_inst_stb_u_valid                          <= 1'b0;
        r_micro_inst_stb_u_ur_addr                        <= {UR_ADDR_WIDTH{1'b0}};
        r_micro_inst_stb_u_ur_rd_line_cnt                 <= 8'd0;
        r_micro_inst_stb_u_line_byte_cnt                  <= 9'd0;
        r_micro_inst_stb_u_line_stride                    <= 6'd0;
        r_micro_inst_stb_u_inst_id                        <= 4'd0;
        r_micro_inst_stb_u_smc_id_en                      <= 5'd0;
        r_micro_inst_stb_u_tid                            <= 2'd0;
    end else if(w_micro_inst_stb_u_valid) begin
        r_micro_inst_stb_u_valid                          <= w_micro_inst_stb_u_valid          ;
        r_micro_inst_stb_u_ur_addr                        <= w_micro_inst_stb_u_ur_addr        ;
        r_micro_inst_stb_u_ur_rd_line_cnt                 <= w_micro_inst_stb_u_ur_rd_line_cnt ;
        r_micro_inst_stb_u_line_byte_cnt                  <= w_micro_inst_stb_u_line_byte_cnt  ;
        r_micro_inst_stb_u_line_stride                    <= w_micro_inst_stb_u_line_stride    ;
        r_micro_inst_stb_u_inst_id                        <= w_micro_inst_stb_u_inst_id        ;
        r_micro_inst_stb_u_smc_id_en                      <= w_micro_inst_stb_u_smc_id_en      ;
        r_micro_inst_stb_u_tid                            <= w_micro_inst_stb_u_tid            ;
        r_rd_ur_line_sum                                  <= w_rd_ur_line_sum;
        r_last_data_strb_lck                              <= r_last_data_strb;
        r_first_data_strb_lck                             <= r_first_data_strb;
        r_shift_line_stride                               <= w_shift_line_stride;
    end
end

assign w_ur_data_valid          = r_ur_re_sync3;

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_ur_re_sync1                                     <= 1'b0;
        r_ur_re_sync2                                     <= 1'b0;
        r_ur_re_sync3                                     <= 1'b0;
    end else begin
        r_ur_re_sync1                                     <= o_ur_re;
        r_ur_re_sync2                                     <= r_ur_re_sync1;
        r_ur_re_sync3                                     <= r_ur_re_sync2;
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_ur_rdata_F1                                     <= {DATA_WIDTH{1'b0}};
        r_ur_rdata_F2                                     <= {DATA_WIDTH{1'b0}};
    end else begin
        r_ur_rdata_F1                                     <= i_ur_rdata;
        r_ur_rdata_F2                                     <= r_ur_rdata_F1;
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        r_wr_ur_array_cnt_F1                              <= 5'd0;
        r_wr_ur_array_cnt_F2                              <= 5'd0;
        r_wr_ur_array_cnt_F3                              <= 5'd0;
        r_wr_ur_array_cnt_F4                              <= 5'd0;
    end else begin
        r_wr_ur_array_cnt_F1                              <= r_wr_ur_array_cnt;
        r_wr_ur_array_cnt_F2                              <= r_wr_ur_array_cnt_F1;
        r_wr_ur_array_cnt_F3                              <= r_wr_ur_array_cnt_F2;
        r_wr_ur_array_cnt_F4                              <= r_wr_ur_array_cnt_F3;
    end
end

always @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
        cru_stb_o                                         <= 50'd0;
    end else begin
        cru_stb_o                                         <= cru_stb_i;
    end
end

// 2026-10-31 BAD-A 诊断（v8 探针）：sticky err + FSM 状态观测，无功能影响。
// sticky 覆盖"单 beat 写 B 响应在 FSM 退出后才到"的采样盲区（:1273 窗只盖 FSM 活动期）。
reg r_dbg_axi_err_sticky;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n)
        r_dbg_axi_err_sticky <= 1'b0;
    else if(i_svalid && axi_err)
        r_dbg_axi_err_sticky <= 1'b1;
end
assign o_dbg_axi_err_sticky = r_dbg_axi_err_sticky;
assign o_dbg_stbaxi_state   = r_stbaxi_current_state;
assign o_dbg_stb_state      = r_stb_current_state;

endmodule
