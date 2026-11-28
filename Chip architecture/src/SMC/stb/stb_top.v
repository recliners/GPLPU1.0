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

//=========================================================================
// Revision History:
// v0.1 - 2025-11-6  - Initial version
//
//=========================================================================
`timescale 1ns/1ps
module stb_top #(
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
    input                                     clk,
    input                                     rst_n,
          
    //micro instruction          
    input      [49:0]                         cru_stb_i,
    output     [49:0]                         cru_stb_o,
    input      [101:0]                        cru_stbaxi_i,
    output     [101:0]                        cru_stbaxi_o,
    input      [5:0]                          crd_stb_i,
    output     [5:0]                          crd_stb_o,
    input      [6:0]                          crd_stbaxi_i,
    output     [6:0]                          crd_stbaxi_o,

    output                                    ur_re,
    output [UR_INTERFACE_ADDR_WIDTH-1:0]      ur_addr,
    // output [DATA_WIDTH-1:0]                   ur_data,    //spec have not add
    input  [DATA_WIDTH-1:0]                   ur_rdata,
    input  [4:0]                              smc_id,

    // AXI write request
    output [AXI_ID_WIDTH-1:0]                 awid,
    output                                    awvalid,
    output [ADDR_WIDTH-1:0]                   awaddr,
    output [3:0]                              awlen,
    output [2:0]                              awsize,
    output [1:0]                              awburst,
    output [0:0]                              awlock,
    output [3:0]                              awcache,
    output [2:0]                              awprot,
    input                                     awready,
          
    // AXI write data          
    output                                    wvalid,
    output                                    wlast,
    output [DATA_WIDTH-1:0]                   wdata,
    output [BYTE_STRB-1:0]                    wstrb,
    input                                     wready,
          
    // AXI write response          
    input [AXI_ID_WIDTH-1:0]                  bid,
    input                                     bvalid,
    input [1:0]                               bresp,
    output                                    bready,

    //AXI-Stream Master
    output                                    axism_m_tvalid,
    input                                     axism_m_tready,
    output [DATA_WIDTH-1:0]                   axism_m_tdata,
    output [BYTE_STRB-1:0]                    axism_m_tstrb,
    output [BYTE_STRB-1:0]                    axism_m_tkeep,
    output                                    axism_m_tlast,
    output [1:0]                              axism_m_tid,
    output [3:0]                              axism_m_tdest,
    output [DATA_WIDTH-1:0]                   axism_m_tuser,

    //AXI-Stream Slave
    input                                     axism_s_tvalid,
    output                                    axism_s_tready,
    input [DATA_WIDTH-1:0]                    axism_s_tdata,
    input [BYTE_STRB-1:0]                     axism_s_tstrb,
    input [BYTE_STRB-1:0]                     axism_s_tkeep,
    input                                     axism_s_tlast,
    input [1:0]                               axism_s_tid,
    input [3:0]                               axism_s_tdest,
    input [DATA_WIDTH-1:0]                    axism_s_tuser,

    // 2026-10-31 BAD-A 诊断（v8 探针）：{stbaxi_state[4:0], stb_state[4:0],
    //   gm_mwrite, gm_saccept, gm_svalid, axi_err_sticky}，纯观测无功能影响
    output [13:0]                             dbg_stb_diag

);

wire   [AXI_ID_WIDTH-1:0]       w_gm_mid;
wire   [ADDR_WIDTH-1:0]         w_gm_maddr;
wire                            w_gm_mread;
wire                            w_gm_mwrite;
wire   [3:0]                    w_gm_mlen;
wire   [2:0]                    w_gm_msize;
wire   [1:0]                    w_gm_mburst;
wire   [3:0]                    w_gm_mcache;
wire   [2:0]                    w_gm_mport;
wire   [DATA_WIDTH-1:0]         w_gm_mdata;
wire   [BYTE_STRB-1:0]          w_gm_mwstrb;
wire                            w_gm_saccept;
wire   [2:0]                    w_gm_sresp;
wire                            w_gm_svalid;
wire   [4:0]                    w_dbg_stbaxi_state;
wire   [4:0]                    w_dbg_stb_state;
wire                            w_dbg_axi_err_sticky;

// 2026-10-31 BAD-A 诊断（v8 探针）
assign dbg_stb_diag = {w_dbg_stbaxi_state, w_dbg_stb_state,
                       w_gm_mwrite, w_gm_saccept, w_gm_svalid, w_dbg_axi_err_sticky};

// wire                            w_axi_err;

// assign w_axi_err  = bready & bvalid & bresp[1];

stb_ur_axi_conv #(
    .DATA_WIDTH                    (DATA_WIDTH),
    .ADDR_WIDTH                    (ADDR_WIDTH),
    .UR_ADDR_WIDTH                 (UR_ADDR_WIDTH),
    .UR_INTERFACE_ADDR_WIDTH       (UR_INTERFACE_ADDR_WIDTH),
    .PARAM_UR_BYTE_CNT             (PARAM_UR_BYTE_CNT),
    .PARAM_OUTSTANDING_INST_NUM    (PARAM_OUTSTANDING_INST_NUM),
    .PARAM_AXI_EN                  (PARAM_AXI_EN)
) u_stb_ur_axi_conv(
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
    .o_mport                      (w_gm_mport),
    .o_mdata                      (w_gm_mdata),
    .o_mwstrb                     (w_gm_mwstrb),
    .i_saccept                    (w_gm_saccept),
    .i_sresp                      (w_gm_sresp),
    .i_svalid                     (w_gm_svalid),
    .o_dbg_stbaxi_state           (w_dbg_stbaxi_state),
    .o_dbg_stb_state              (w_dbg_stb_state),
    .o_dbg_axi_err_sticky         (w_dbg_axi_err_sticky),

    .smc_id                       (smc_id),

    .o_ur_re                      (ur_re),
    .o_ur_addr                    (ur_addr),
    // .o_ur_data                    (ur_data),
    .i_ur_rdata                   (ur_rdata),

    .cru_stb_i                    (cru_stb_i),
    .cru_stb_o                    (cru_stb_o),
    .cru_stbaxi_i                 (cru_stbaxi_i),
    .cru_stbaxi_o                 (cru_stbaxi_o),
    .crd_stb_i                    (crd_stb_i),
    .crd_stb_o                    (crd_stb_o),
    .crd_stbaxi_i                 (crd_stbaxi_i),
    .crd_stbaxi_o                 (crd_stbaxi_o),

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
    .axism_s_tuser                (axism_s_tuser)

    // .axi_err                      (w_axi_err)
);

generate
    if(PARAM_AXI_EN) begin
        // reg [7:0] ready_random;
        // always @(posedge clk or negedge rst_n) begin
        //     if(!rst_n)
        //         ready_random     <= 8'd0;
        //     else
        //         ready_random     <= ready_random + 8'd1;
        // end
        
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
            .mprot                        (w_gm_mport),
            .mdata                        (w_gm_mdata),
            .mwstrb                       (w_gm_mwstrb),
            .saccept                      (w_gm_saccept),
        
            .sid                          (),
            .svalid                       (w_gm_svalid),
            .slast                        (),
            .sdata                        (),
            .sresp                        (w_gm_sresp),
            // .mready                       (ready_random[5]),     //GIF response accept,when manager is not ready to accept response, it drives mready low
            .mready                       (1'b1),     //GIF response accept,when manager is not ready to accept response, it drives mready low
        
            .awid                         (awid),
            .awvalid                      (awvalid),
            .awaddr                       (awaddr),
            .awlen                        (awlen),
            .awsize                       (awsize),
            .awburst                      (awburst),
            .awlock                       (awlock),
            .awcache                      (awcache),
            .awprot                       (awprot),
            .awready                      (awready),
        
            .wvalid                       (wvalid),
            .wlast                        (wlast),
            .wdata                        (wdata),
            .wstrb                        (wstrb),
            .wready                       (wready),
            
            .bid                          (bid),
            .bvalid                       (bvalid),
            .bresp                        (bresp),
            .bready                       (bready),
        
            .arid                         (),
            .arvalid                      (),
            .araddr                       (),
            .arlen                        (),
            .arsize                       (),
            .arburst                      (),
            .arlock                       (),
            .arcache                      (),
            .arprot                       (),
            .arready                      (1'b0),
        
            .rid                          ({AXI_ID_WIDTH{1'b0}}),
            .rvalid                       (1'b0),
            .rlast                        (1'b0),
            .rdata                        ({DATA_WIDTH{1'b0}}),
            .rresp                        (2'b00),
            .rready                       ()
        );
    end
endgenerate

endmodule
