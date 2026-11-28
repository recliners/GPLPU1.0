//=========================================================================
// Project:     AIACC
// File:        sbt_top.v
// Module:      sbt_top
// Author:      zhuzhenglong
// Email:       zhuzhenglong@inchitech.com
// Created:     2025-11-6
// Modified:    2025-11-6
// Version:     v0.1
//=========================================================================

// Description:
// sbt top

// Parameters:
// - BYTE_STRB     : Byte valid flag
// - DATA_WIDTH    : Data bus width in bits (default: 128)
// - ADDR_WIDTH    : Address bus width in bits (default: 32)
// - UR_ADDR_WIDTH : User register address bus width in bits (default: 11)
// - INTLV_STEP    : SMC interleave step

//=========================================================================
// Revision History:
// v0.1 - 2025-11-6  - Initial version
//
//=========================================================================
`timescale 1ns/1ps
module ldb_top #(
    parameter UR_ADDR_WIDTH                  = 15,
    parameter UR_INTERFACE_ADDR_WIDTH        = 15,
    parameter ADDR_WIDTH                     = 40,
    parameter DATA_WIDTH                     = 128,
    parameter BYTE_STRB                      = DATA_WIDTH/8,
    parameter AXI_ID_WIDTH                   = 3,
    parameter PARAM_UR_BYTE_CNT              = 16,
    parameter PARAM_OUTSTANDING_INST_NUM     = 4,
    parameter PARAM_AXI_EN                   = 1
) (
    input                           clk,
    input                           rst_n,

    //micro instruction
    input  [55:0]                   cru_ldb_i,
    output [55:0]                   cru_ldb_o,
    input  [103:0]                  cru_ldbaxi_i,
    output [103:0]                  cru_ldbaxi_o,
    input  [5:0]                    crd_ldb_i,
    output [5:0]                    crd_ldb_o,
    input  [6:0]                    crd_ldbaxi_i,
    output [6:0]                    crd_ldbaxi_o,

    output [BYTE_STRB-1:0]          ur_we,
    output [UR_INTERFACE_ADDR_WIDTH-1:0]      ur_waddr,
    output [DATA_WIDTH-1:0]         ur_wdata,
    input  [4:0]                    smc_id,

    // AXI write request
    // output [AXI_ID_WIDTH-1:0]       awid,
    // output                          awvalid,
    // output [ADDR_WIDTH-1:0]         awaddr,
    // output [3:0]                    awlen,
    // output [2:0]                    awsize,
    // output [1:0]                    awburst,
    // output [0:0]                    awlock,
    // output [3:0]                    awcache,
    // output [2:0]                    awprot,
    // input                           awready,

    // // AXI write data
    // output                          wvalid,
    // output                          wlast,
    // output [DATA_WIDTH-1:0]         wdata,
    // output [BYTE_STRB-1:0]          wstrb,
    // input                           wready,

    // // AXI write response
    // input [AXI_ID_WIDTH-1:0]        bid,
    // input                           bvalid,
    // input [1:0]                     bresp,
    // output                          bready,  
  
    // AXI read request
    output [AXI_ID_WIDTH-1:0]       arid,
    output                          arvalid,
    output [ADDR_WIDTH-1:0]         araddr,
    output [3:0]                    arlen,
    output [2:0]                    arsize,
    output [1:0]                    arburst,
    output [0:0]                    arlock,
    output [3:0]                    arcache,
    output [2:0]                    arprot,
    input                           arready,

    // AXI read response & read data
    input [AXI_ID_WIDTH-1:0]        rid,
    input                           rvalid,
    input                           rlast,
    input [DATA_WIDTH-1:0]          rdata,
    input [1:0]                     rresp,
    output                          rready,
    
    //AXI-Stream Master
    output                          axism_m_tvalid,
    input                           axism_m_tready,
    output [DATA_WIDTH-1:0]         axism_m_tdata,
    output [BYTE_STRB-1:0]          axism_m_tstrb,
    output [BYTE_STRB-1:0]          axism_m_tkeep,
    output                          axism_m_tlast,
    output [1:0]                    axism_m_tid,
    output [3:0]                    axism_m_tdest,
    output [DATA_WIDTH-1:0]         axism_m_tuser,

    //AXI-Stream Slave
    input                           axism_s_tvalid,
    output                          axism_s_tready,
    input [DATA_WIDTH-1:0]          axism_s_tdata,
    input [BYTE_STRB-1:0]           axism_s_tstrb,
    input [BYTE_STRB-1:0]           axism_s_tkeep,
    input                           axism_s_tlast,
    input [1:0]                     axism_s_tid,
    input [3:0]                     axism_s_tdest,
    input [DATA_WIDTH-1:0]          axism_s_tuser,

    // 2026-10-31 BAD-A 诊断（v8 探针）：{ldbaxi_state[4:0], ldb_state[4:0],
    //   gm_mread, gm_saccept, gm_svalid, axi_err_sticky}，纯观测无功能影响
    output [13:0]                   dbg_ldb_diag
);

wire   [AXI_ID_WIDTH-1:0]       w_gm_mid;
wire   [ADDR_WIDTH-1:0]         w_gm_maddr;
wire                            w_gm_mread;
wire                            w_gm_mwrite;
wire   [3:0]                    w_gm_mlen;
wire   [2:0]                    w_gm_msize;
wire   [1:0]                    w_gm_mburst;
wire   [3:0]                    w_gm_mcache;
wire   [2:0]                    w_gm_mprot;
wire                            w_gm_saccept;
wire                            w_gm_svalid;
wire                            w_gm_slast;
wire   [DATA_WIDTH-1:0]         w_gm_sdata;
wire   [2:0]                    w_gm_sresp;
wire                            w_gm_mready;
wire   [4:0]                    w_dbg_ldbaxi_state;
wire   [4:0]                    w_dbg_ldb_state;
wire                            w_dbg_axi_err_sticky;

// 2026-10-31 BAD-A 诊断（v8 探针）
assign dbg_ldb_diag = {w_dbg_ldbaxi_state, w_dbg_ldb_state,
                       w_gm_mread, w_gm_saccept, w_gm_svalid, w_dbg_axi_err_sticky};

// wire                            w_axi_err;

// assign w_axi_err  = rvalid & rready & rresp[1];

ldb_ur_axi_conv #(
    .DATA_WIDTH      (DATA_WIDTH),
    .ADDR_WIDTH      (ADDR_WIDTH),
    .UR_ADDR_WIDTH   (UR_ADDR_WIDTH),
    .UR_INTERFACE_ADDR_WIDTH (UR_INTERFACE_ADDR_WIDTH),
    .PARAM_AXI_EN    (PARAM_AXI_EN)
) u_ldb_ur_axi_conv(
    .clk                          (clk),
    .rst_n                        (rst_n),
    .o_mid                        (w_gm_mid),
    .o_maddr                      (w_gm_maddr),
    .o_mread                      (w_gm_mread),
    .o_mwrite                     (w_gm_mwrite),
    .o_mlen                       (w_gm_mlen),
    .o_msize                      (w_gm_msize),
    .o_mburst                     (w_gm_mburst),
    .o_mcache                     (w_gm_mcache),
    .o_mprot                      (w_gm_mprot),
    .i_saccept                    (w_gm_saccept),
    .i_svalid                     (w_gm_svalid),
    .i_slast                      (w_gm_slast),
    .i_sdata                      (w_gm_sdata),
    .i_sresp                      (w_gm_sresp),
    .o_mready                     (w_gm_mready),

    .ur_we                        (ur_we),
    .ur_waddr                     (ur_waddr),
    .ur_wdata                     (ur_wdata),
    .smc_id                       (smc_id),

    .cru_ldb_i                    (cru_ldb_i),
    .cru_ldb_o                    (cru_ldb_o),
    .cru_ldbaxi_i                 (cru_ldbaxi_i),
    .cru_ldbaxi_o                 (cru_ldbaxi_o),
    .crd_ldb_i                    (crd_ldb_i),
    .crd_ldb_o                    (crd_ldb_o),
    .crd_ldbaxi_i                 (crd_ldbaxi_i),
    .crd_ldbaxi_o                 (crd_ldbaxi_o),

    .axism_m_tvalid               (axism_m_tvalid),
    .axism_m_tready               (axism_m_tready),
    .axism_m_tdata                (axism_m_tdata),
    .axism_m_tstrb                (axism_m_tstrb),
    .axism_m_tkeep                (axism_m_tkeep),
    .axism_m_tlast                (axism_m_tlast),
    .axism_m_tid                  (axism_m_tid),
    .axism_m_tdest                (axism_m_tdest),
    .axism_m_tuser                (axism_m_tuser),

    .axism_s_tvalid               (axism_s_tvalid),
    .axism_s_tready               (axism_s_tready),
    .axism_s_tdata                (axism_s_tdata),
    .axism_s_tstrb                (axism_s_tstrb),
    .axism_s_tkeep                (axism_s_tkeep),
    .axism_s_tlast                (axism_s_tlast),
    .axism_s_tid                  (axism_s_tid),
    .axism_s_tdest                (axism_s_tdest),
    .axism_s_tuser                (axism_s_tuser),

    .o_dbg_ldbaxi_state           (w_dbg_ldbaxi_state),
    .o_dbg_ldb_state              (w_dbg_ldb_state),
    .o_dbg_axi_err_sticky         (w_dbg_axi_err_sticky)

    // .axi_err                      (w_axi_err)
);


DW_axi_gm u_DW_axi_gm(
    .aclk                         (clk),
    .aresetn                      (rst_n),
    .gclken                       (1'b1),

    .mid                          (w_gm_mid),
    .maddr                        (w_gm_maddr),
    .mread                        (w_gm_mread),
    .mwrite                       (w_gm_mwrite),
    .mlen                         (w_gm_mlen),
    .msize                        (w_gm_msize),
    .mburst                       (w_gm_mburst),
    .mcache                       (w_gm_mcache),
    .mprot                        (w_gm_mprot),
    .mdata                        (),
    .mwstrb                       (),
    .saccept                      (w_gm_saccept),

    .sid                          (),
    .svalid                       (w_gm_svalid),
    .slast                        (w_gm_slast),
    .sdata                        (w_gm_sdata),
    .sresp                        (w_gm_sresp),
    .mready                       (w_gm_mready),     //GIF response accept,when manager is not ready to accept response, it drives mready low

    // .awid                         (awid),
    // .awvalid                      (awvalid),
    // .awaddr                       (awaddr),
    // .awlen                        (awlen),
    // .awsize                       (awsize),
    // .awburst                      (awburst),
    // .awlock                       (awlock),
    // .awcache                      (awcache),
    // .awprot                       (awprot),
    // .awready                      (awready),

    // .wvalid                       (wvalid),
    // .wlast                        (wlast),
    // .wdata                        (wdata),
    // .wstrb                        (wstrb),
    // .wready                       (wready),
    
    // .bid                          (bid),
    // .bvalid                       (bvalid),
    // .bresp                        (bresp),
    // .bready                       (bready),

    .awid                         (),
    .awvalid                      (),
    .awaddr                       (),
    .awlen                        (),
    .awsize                       (),
    .awburst                      (),
    .awlock                       (),
    .awcache                      (),
    .awprot                       (),
    .awready                      (1'b0),

    .wvalid                       (),
    .wlast                        (),
    .wdata                        (),
    .wstrb                        (),
    .wready                       (1'b0),
    
    .bid                          ({AXI_ID_WIDTH{1'b0}}),
    .bvalid                       (1'b0),
    .bresp                        (2'b00),
    .bready                       (),

    .arid                         (arid),
    .arvalid                      (arvalid),
    .araddr                       (araddr),
    .arlen                        (arlen),
    .arsize                       (arsize),
    .arburst                      (arburst),
    .arlock                       (arlock),
    .arcache                      (arcache),
    .arprot                       (arprot),
    .arready                      (arready),

    .rid                          (rid),
    .rvalid                       (rvalid),
    .rlast                        (rlast),
    .rdata                        (rdata),
    .rresp                        (rresp),
    .rready                       (rready)
);
endmodule

















