/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
** File name:  aiacc_top.v                                                   **
** Designer :  Antigravity AI Agent                                        **
** Description: AIACC NPU Top Level - SMI & SMC Integration                 **
******************************************************************************/

`timescale 1ns/1ps
`include "fp32_defines.vh"
`include "atcbmc300_config.vh"
`include "smi_iq_cru_widths.vh"

module aiacc_top_f #(
    parameter DATA_WIDTH        = 128,
    parameter ADDR_WIDTH        = 40,
    parameter AXI_ID_WIDTH      = 3,
    parameter IEEE_754          = 1,
    parameter NUM_SMC           = 8,
    parameter BMC_US_ID_WIDTH   = 8,
    parameter BMC_DS_ID_WIDTH   = 8,
    parameter BMC_DATA_WIDTH    = DATA_WIDTH,
    parameter BMC_STRB_WIDTH    = DATA_WIDTH/8
) (
    input  wire                         clk,
    input  wire                         rst_n,

    // === Control and Configuration ===

    input  wire [2:0]                   i_rounding_mode,

    // === BMC AXI (atcbmc300 external ports, 40b address) ===
    // === BMC upstream masters (PCIe) ===
    input  wire [ADDR_WIDTH-1:0]          bmc_us0_araddr,
    input  wire [1:0]           bmc_us0_arburst,
    input  wire [3:0]           bmc_us0_arcache,
    input  wire [BMC_US_ID_WIDTH-1:0]          bmc_us0_arid,
    input  wire [7:0]           bmc_us0_arlen,
    input  wire                 bmc_us0_arlock,
    input  wire [2:0]           bmc_us0_arprot,
    output wire                 bmc_us0_arready,
    input  wire [2:0]           bmc_us0_arsize,
    input  wire                 bmc_us0_arvalid,
    input  wire [ADDR_WIDTH-1:0]          bmc_us0_awaddr,
    input  wire [1:0]           bmc_us0_awburst,
    input  wire [3:0]           bmc_us0_awcache,
    input  wire [BMC_US_ID_WIDTH-1:0]          bmc_us0_awid,
    input  wire [7:0]           bmc_us0_awlen,
    input  wire                 bmc_us0_awlock,
    input  wire [2:0]           bmc_us0_awprot,
    output wire                 bmc_us0_awready,
    input  wire [2:0]           bmc_us0_awsize,
    input  wire                 bmc_us0_awvalid,
    output wire [BMC_US_ID_WIDTH-1:0]          bmc_us0_bid,
    input  wire                 bmc_us0_bready,
    output wire [1:0]           bmc_us0_bresp,
    output wire                 bmc_us0_bvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_us0_rdata,
    output wire [BMC_US_ID_WIDTH-1:0]          bmc_us0_rid,
    output wire                 bmc_us0_rlast,
    input  wire                 bmc_us0_rready,
    output wire [1:0]           bmc_us0_rresp,
    output wire                 bmc_us0_rvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_us0_wdata,
    input  wire                 bmc_us0_wlast,
    input  wire [BMC_STRB_WIDTH-1:0]          bmc_us0_wstrb,
    input  wire                 bmc_us0_wvalid,
    output wire                 bmc_us0_wready,
    input  wire [ADDR_WIDTH-1:0]          bmc_us1_araddr,
    input  wire [1:0]           bmc_us1_arburst,
    input  wire [3:0]           bmc_us1_arcache,
    input  wire [BMC_US_ID_WIDTH-1:0]          bmc_us1_arid,
    input  wire [7:0]           bmc_us1_arlen,
    input  wire                 bmc_us1_arlock,
    input  wire [2:0]           bmc_us1_arprot,
    output wire                 bmc_us1_arready,
    input  wire [2:0]           bmc_us1_arsize,
    input  wire                 bmc_us1_arvalid,
    input  wire [ADDR_WIDTH-1:0]          bmc_us1_awaddr,
    input  wire [1:0]           bmc_us1_awburst,
    input  wire [3:0]           bmc_us1_awcache,
    input  wire [BMC_US_ID_WIDTH-1:0]          bmc_us1_awid,
    input  wire [7:0]           bmc_us1_awlen,
    input  wire                 bmc_us1_awlock,
    input  wire [2:0]           bmc_us1_awprot,
    output wire                 bmc_us1_awready,
    input  wire [2:0]           bmc_us1_awsize,
    input  wire                 bmc_us1_awvalid,
    output wire [BMC_US_ID_WIDTH-1:0]          bmc_us1_bid,
    input  wire                 bmc_us1_bready,
    output wire [1:0]           bmc_us1_bresp,
    output wire                 bmc_us1_bvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_us1_rdata,
    output wire [BMC_US_ID_WIDTH-1:0]          bmc_us1_rid,
    output wire                 bmc_us1_rlast,
    input  wire                 bmc_us1_rready,
    output wire [1:0]           bmc_us1_rresp,
    output wire                 bmc_us1_rvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_us1_wdata,
    input  wire                 bmc_us1_wlast,
    input  wire [BMC_STRB_WIDTH-1:0]          bmc_us1_wstrb,
    input  wire                 bmc_us1_wvalid,
    output wire                 bmc_us1_wready,
    // === BMC downstream slaves (HBM ds2-ds9) ===
    output wire [ADDR_WIDTH-1:0]          bmc_ds2_araddr,
    output wire [1:0]           bmc_ds2_arburst,
    output wire [3:0]           bmc_ds2_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds2_arid,
    output wire [7:0]           bmc_ds2_arlen,
    output wire                 bmc_ds2_arlock,
    output wire [2:0]           bmc_ds2_arprot,
    input  wire                 bmc_ds2_arready,
    output wire [2:0]           bmc_ds2_arsize,
    output wire                 bmc_ds2_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds2_awaddr,
    output wire [1:0]           bmc_ds2_awburst,
    output wire [3:0]           bmc_ds2_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds2_awid,
    output wire [7:0]           bmc_ds2_awlen,
    output wire                 bmc_ds2_awlock,
    output wire [2:0]           bmc_ds2_awprot,
    input  wire                 bmc_ds2_awready,
    output wire [2:0]           bmc_ds2_awsize,
    output wire                 bmc_ds2_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds2_bid,
    output wire                 bmc_ds2_bready,
    input  wire [1:0]           bmc_ds2_bresp,
    input  wire                 bmc_ds2_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds2_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds2_rid,
    input  wire                 bmc_ds2_rlast,
    output wire                 bmc_ds2_rready,
    input  wire [1:0]           bmc_ds2_rresp,
    input  wire                 bmc_ds2_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds2_wdata,
    output wire                 bmc_ds2_wlast,
    input  wire                 bmc_ds2_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds2_wstrb,
    output wire                 bmc_ds2_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds3_araddr,
    output wire [1:0]           bmc_ds3_arburst,
    output wire [3:0]           bmc_ds3_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds3_arid,
    output wire [7:0]           bmc_ds3_arlen,
    output wire                 bmc_ds3_arlock,
    output wire [2:0]           bmc_ds3_arprot,
    input  wire                 bmc_ds3_arready,
    output wire [2:0]           bmc_ds3_arsize,
    output wire                 bmc_ds3_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds3_awaddr,
    output wire [1:0]           bmc_ds3_awburst,
    output wire [3:0]           bmc_ds3_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds3_awid,
    output wire [7:0]           bmc_ds3_awlen,
    output wire                 bmc_ds3_awlock,
    output wire [2:0]           bmc_ds3_awprot,
    input  wire                 bmc_ds3_awready,
    output wire [2:0]           bmc_ds3_awsize,
    output wire                 bmc_ds3_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds3_bid,
    output wire                 bmc_ds3_bready,
    input  wire [1:0]           bmc_ds3_bresp,
    input  wire                 bmc_ds3_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds3_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds3_rid,
    input  wire                 bmc_ds3_rlast,
    output wire                 bmc_ds3_rready,
    input  wire [1:0]           bmc_ds3_rresp,
    input  wire                 bmc_ds3_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds3_wdata,
    output wire                 bmc_ds3_wlast,
    input  wire                 bmc_ds3_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds3_wstrb,
    output wire                 bmc_ds3_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds4_araddr,
    output wire [1:0]           bmc_ds4_arburst,
    output wire [3:0]           bmc_ds4_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds4_arid,
    output wire [7:0]           bmc_ds4_arlen,
    output wire                 bmc_ds4_arlock,
    output wire [2:0]           bmc_ds4_arprot,
    input  wire                 bmc_ds4_arready,
    output wire [2:0]           bmc_ds4_arsize,
    output wire                 bmc_ds4_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds4_awaddr,
    output wire [1:0]           bmc_ds4_awburst,
    output wire [3:0]           bmc_ds4_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds4_awid,
    output wire [7:0]           bmc_ds4_awlen,
    output wire                 bmc_ds4_awlock,
    output wire [2:0]           bmc_ds4_awprot,
    input  wire                 bmc_ds4_awready,
    output wire [2:0]           bmc_ds4_awsize,
    output wire                 bmc_ds4_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds4_bid,
    output wire                 bmc_ds4_bready,
    input  wire [1:0]           bmc_ds4_bresp,
    input  wire                 bmc_ds4_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds4_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds4_rid,
    input  wire                 bmc_ds4_rlast,
    output wire                 bmc_ds4_rready,
    input  wire [1:0]           bmc_ds4_rresp,
    input  wire                 bmc_ds4_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds4_wdata,
    output wire                 bmc_ds4_wlast,
    input  wire                 bmc_ds4_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds4_wstrb,
    output wire                 bmc_ds4_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds5_araddr,
    output wire [1:0]           bmc_ds5_arburst,
    output wire [3:0]           bmc_ds5_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds5_arid,
    output wire [7:0]           bmc_ds5_arlen,
    output wire                 bmc_ds5_arlock,
    output wire [2:0]           bmc_ds5_arprot,
    input  wire                 bmc_ds5_arready,
    output wire [2:0]           bmc_ds5_arsize,
    output wire                 bmc_ds5_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds5_awaddr,
    output wire [1:0]           bmc_ds5_awburst,
    output wire [3:0]           bmc_ds5_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds5_awid,
    output wire [7:0]           bmc_ds5_awlen,
    output wire                 bmc_ds5_awlock,
    output wire [2:0]           bmc_ds5_awprot,
    input  wire                 bmc_ds5_awready,
    output wire [2:0]           bmc_ds5_awsize,
    output wire                 bmc_ds5_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds5_bid,
    output wire                 bmc_ds5_bready,
    input  wire [1:0]           bmc_ds5_bresp,
    input  wire                 bmc_ds5_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds5_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds5_rid,
    input  wire                 bmc_ds5_rlast,
    output wire                 bmc_ds5_rready,
    input  wire [1:0]           bmc_ds5_rresp,
    input  wire                 bmc_ds5_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds5_wdata,
    output wire                 bmc_ds5_wlast,
    input  wire                 bmc_ds5_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds5_wstrb,
    output wire                 bmc_ds5_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds6_araddr,
    output wire [1:0]           bmc_ds6_arburst,
    output wire [3:0]           bmc_ds6_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds6_arid,
    output wire [7:0]           bmc_ds6_arlen,
    output wire                 bmc_ds6_arlock,
    output wire [2:0]           bmc_ds6_arprot,
    input  wire                 bmc_ds6_arready,
    output wire [2:0]           bmc_ds6_arsize,
    output wire                 bmc_ds6_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds6_awaddr,
    output wire [1:0]           bmc_ds6_awburst,
    output wire [3:0]           bmc_ds6_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds6_awid,
    output wire [7:0]           bmc_ds6_awlen,
    output wire                 bmc_ds6_awlock,
    output wire [2:0]           bmc_ds6_awprot,
    input  wire                 bmc_ds6_awready,
    output wire [2:0]           bmc_ds6_awsize,
    output wire                 bmc_ds6_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds6_bid,
    output wire                 bmc_ds6_bready,
    input  wire [1:0]           bmc_ds6_bresp,
    input  wire                 bmc_ds6_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds6_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds6_rid,
    input  wire                 bmc_ds6_rlast,
    output wire                 bmc_ds6_rready,
    input  wire [1:0]           bmc_ds6_rresp,
    input  wire                 bmc_ds6_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds6_wdata,
    output wire                 bmc_ds6_wlast,
    input  wire                 bmc_ds6_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds6_wstrb,
    output wire                 bmc_ds6_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds7_araddr,
    output wire [1:0]           bmc_ds7_arburst,
    output wire [3:0]           bmc_ds7_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds7_arid,
    output wire [7:0]           bmc_ds7_arlen,
    output wire                 bmc_ds7_arlock,
    output wire [2:0]           bmc_ds7_arprot,
    input  wire                 bmc_ds7_arready,
    output wire [2:0]           bmc_ds7_arsize,
    output wire                 bmc_ds7_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds7_awaddr,
    output wire [1:0]           bmc_ds7_awburst,
    output wire [3:0]           bmc_ds7_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds7_awid,
    output wire [7:0]           bmc_ds7_awlen,
    output wire                 bmc_ds7_awlock,
    output wire [2:0]           bmc_ds7_awprot,
    input  wire                 bmc_ds7_awready,
    output wire [2:0]           bmc_ds7_awsize,
    output wire                 bmc_ds7_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds7_bid,
    output wire                 bmc_ds7_bready,
    input  wire [1:0]           bmc_ds7_bresp,
    input  wire                 bmc_ds7_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds7_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds7_rid,
    input  wire                 bmc_ds7_rlast,
    output wire                 bmc_ds7_rready,
    input  wire [1:0]           bmc_ds7_rresp,
    input  wire                 bmc_ds7_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds7_wdata,
    output wire                 bmc_ds7_wlast,
    input  wire                 bmc_ds7_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds7_wstrb,
    output wire                 bmc_ds7_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds8_araddr,
    output wire [1:0]           bmc_ds8_arburst,
    output wire [3:0]           bmc_ds8_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds8_arid,
    output wire [7:0]           bmc_ds8_arlen,
    output wire                 bmc_ds8_arlock,
    output wire [2:0]           bmc_ds8_arprot,
    input  wire                 bmc_ds8_arready,
    output wire [2:0]           bmc_ds8_arsize,
    output wire                 bmc_ds8_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds8_awaddr,
    output wire [1:0]           bmc_ds8_awburst,
    output wire [3:0]           bmc_ds8_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds8_awid,
    output wire [7:0]           bmc_ds8_awlen,
    output wire                 bmc_ds8_awlock,
    output wire [2:0]           bmc_ds8_awprot,
    input  wire                 bmc_ds8_awready,
    output wire [2:0]           bmc_ds8_awsize,
    output wire                 bmc_ds8_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds8_bid,
    output wire                 bmc_ds8_bready,
    input  wire [1:0]           bmc_ds8_bresp,
    input  wire                 bmc_ds8_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds8_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds8_rid,
    input  wire                 bmc_ds8_rlast,
    output wire                 bmc_ds8_rready,
    input  wire [1:0]           bmc_ds8_rresp,
    input  wire                 bmc_ds8_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds8_wdata,
    output wire                 bmc_ds8_wlast,
    input  wire                 bmc_ds8_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds8_wstrb,
    output wire                 bmc_ds8_wvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds9_araddr,
    output wire [1:0]           bmc_ds9_arburst,
    output wire [3:0]           bmc_ds9_arcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds9_arid,
    output wire [7:0]           bmc_ds9_arlen,
    output wire                 bmc_ds9_arlock,
    output wire [2:0]           bmc_ds9_arprot,
    input  wire                 bmc_ds9_arready,
    output wire [2:0]           bmc_ds9_arsize,
    output wire                 bmc_ds9_arvalid,
    output wire [ADDR_WIDTH-1:0]          bmc_ds9_awaddr,
    output wire [1:0]           bmc_ds9_awburst,
    output wire [3:0]           bmc_ds9_awcache,
    output wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds9_awid,
    output wire [7:0]           bmc_ds9_awlen,
    output wire                 bmc_ds9_awlock,
    output wire [2:0]           bmc_ds9_awprot,
    input  wire                 bmc_ds9_awready,
    output wire [2:0]           bmc_ds9_awsize,
    output wire                 bmc_ds9_awvalid,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds9_bid,
    output wire                 bmc_ds9_bready,
    input  wire [1:0]           bmc_ds9_bresp,
    input  wire                 bmc_ds9_bvalid,
    input  wire [BMC_DATA_WIDTH-1:0]          bmc_ds9_rdata,
    input  wire [BMC_DS_ID_WIDTH-1:0]          bmc_ds9_rid,
    input  wire                 bmc_ds9_rlast,
    output wire                 bmc_ds9_rready,
    input  wire [1:0]           bmc_ds9_rresp,
    input  wire                 bmc_ds9_rvalid,
    output wire [BMC_DATA_WIDTH-1:0]          bmc_ds9_wdata,
    output wire                 bmc_ds9_wlast,
    input  wire                 bmc_ds9_wready,
    output wire [BMC_STRB_WIDTH-1:0]          bmc_ds9_wstrb,
    output wire                 bmc_ds9_wvalid,

    // === Status Outputs ===
    output wire                         o_intr,
    output wire                         o_cfg_rst,
    output wire [93:0]                  o_debug_iq_vld

    // // === SMC Computation Outputs (External Monitoring) ===
    // output wire [133:0]                 crd_shiftdn_out,
    // output  [9:0]                       cru_fpadd_o,
    // output wire [7:0]                   cru_fpmul_o,
    // output wire [7:0]                   cru_fp16mul_o,
    // output wire [1:0]                   cru_fp16mul_s0123_o,
    // output wire [3:0]                   cru_fp16mul_s4567_o,
    // output wire [5:0]                   cru_fp32addtree5to1_o,
    // output wire [7:0]                   cru_fp32addtree8to1_o,
    // output wire [9:0]                   cru_fptoint_o,
    // output wire [9:0]                   cru_fptofp_o,
    // output wire [6:0]                   cru_int8tofp16_o,
    // output wire [11:0]                  cru_inttoint_o,
    // output wire [10:0]                  cru_inttofp_o,
    // output wire [10:0]                  cru_logic_o,
    // output wire [17:0]                  cru_intadd_o,
    // output wire [134:0]                 cru_shiftup_o,
    // output wire [279:0]                 cru_rtovr_o,
    // output wire [199:0]                 cru_ur_o,
    // output wire [5:0]                   cru_vin0_o,
    // output wire [5:0]                   cru_vin1_o,
    // output wire [5:0]                   cru_vout0_o
    // `ifdef USE_XILINX_UR_BRAM
    //     ,
    //     // === FPGA BRAM Port A (UR 初始化/结果读取) ===
    //     input  wire [14:0]                  BRAM_PORTA_addr,
    //     input  wire [127:0]                 BRAM_PORTA_din,
    //     output wire [127:0]                 BRAM_PORTA_dout,
    //     input  wire                         BRAM_PORTA_en,
    //     input  wire [15:0]                  BRAM_PORTA_we
    // `endif

);

    // ==========================================================================
    // Internal CRU Interface (SMI to SMC)
    // ==========================================================================
    wire `W_RANGE(`CRU_INTADD_W)        cru_intadd;
    wire `W_RANGE(`CRU_FP16MUL_W)       cru_fp16mul;
    wire `W_RANGE(`CRU_FP16MUL_S0123_W) cru_fp16mul_s0123;
    wire `W_RANGE(`CRU_FP16MUL_S4567_W) cru_fp16mul_s4567;
    wire `W_RANGE(`CRU_FP32ADDTREE5TO1_W) cru_fp32addtree5to1;
    wire `W_RANGE(`CRU_FP32ADDTREE8TO1_W) cru_fp32addtree8to1;
    wire `W_RANGE(`CRU_FPADD_W)         cru_fpadd;
    wire `W_RANGE(`CRU_FPMUL_W)         cru_fpmul;
    wire `W_RANGE(`CRU_FPTOINT_W)       cru_fptoint;
    wire `W_RANGE(`CRU_FPTOFP_W)        cru_fptofp;
    wire `W_RANGE(`CRU_INTTOINT_W)      cru_inttoint;
    wire `W_RANGE(`CRU_INTTOFP_W)       cru_inttofp;
    wire `W_RANGE(`CRU_LOGIC_W)         cru_logic;
    wire `W_RANGE(`CRU_INT8TOFP16_W)    cru_int8tofp16;
    wire `W_RANGE(`CRU_SHIFTUP_IQ_W)    cru_shiftup;
    wire `W_RANGE(`CRU_RTOVR_W)         cru_rtovr;
    wire `W_RANGE(`CRU_UR_W)            cru_ur;
    wire `W_RANGE(`CRU_URRD_W)          cru_urrd0, cru_urrd1, cru_urrd2, cru_urrd3;
    wire `W_RANGE(`CRU_URWR_W)          cru_urwr0, cru_urwr1, cru_urwr2, cru_urwr3;
    wire `W_RANGE(`CRU_VIN_W)           cru_vin0;
    wire `W_RANGE(`CRU_VIN_W)           cru_vin1;
    wire `W_RANGE(`CRU_VOUT_W)          cru_vout0;
    wire `W_RANGE(`CRU_SHIFTDN_CTRL_W)  cru_shiftdn;
    // smi_top 其余 CRU 输出（当前顶层未使用，先显式例化保留）
    wire `W_RANGE(`CRU_STB_W)           cru_stb;
    wire `W_RANGE(`CRU_STB_AXI_W)       cru_stb_axi;
    wire `W_RANGE(`CRU_LDB_W)           cru_ldb;
    wire `W_RANGE(`CRU_LDB_AXI_W)       cru_ldb_axi;
    wire `W_RANGE(`CRU_DS_W)            cru_ds;

    // ARTH shiftdn path is 129-bit ([128:0]); SMI also consumes bits [128:0].
    wire [128:0]              crd_shiftdn_chain [0:NUM_SMC];
    assign crd_shiftdn_chain[NUM_SMC] = 129'd0;

    // Cross-SMC CRD chains (same as crd_shiftdn_chain): each SMC *_crd_*_o -> chain[b], *_crd_*_i <- chain[b+1]; chain[NUM_SMC]=0.
    wire [5:0]                crd_ds_chain              [0:NUM_SMC];
    wire [5:0]                crd_ldb_chain             [0:NUM_SMC];
    wire [6:0]                crd_ldbaxi_chain          [0:NUM_SMC];
    wire [5:0]                crd_stb_chain             [0:NUM_SMC];
    wire [6:0]                crd_stbaxi_chain          [0:NUM_SMC];
    assign crd_ds_chain[NUM_SMC]      = 6'd0;
    assign crd_ldb_chain[NUM_SMC]     = 6'd0;
    assign crd_ldbaxi_chain[NUM_SMC]   = 7'd0;
    assign crd_stb_chain[NUM_SMC]      = 6'd0;
    assign crd_stbaxi_chain[NUM_SMC]  = 7'd0;

    // ==== v9 (2026-11-02): 信用合并链全程可视（§27 R1 定位：点亮 SMC1-7 盲区）====
    // 拍平 {chain[NUM_SMC],...,chain[0]}；chain[k] 无脉冲而 chain[k+1] 有 -> 断在 SMCk 合并站。
    (* mark_debug = "true", keep = "true" *) wire [(NUM_SMC+1)*6-1:0] dbg_crd_ldb_chain;
    (* mark_debug = "true", keep = "true" *) wire [(NUM_SMC+1)*7-1:0] dbg_crd_ldbaxi_chain;
    // ==== v11 (2026-11-02): §31 复盘 —— prefill 挂组（STB 24/25 + DS 92）链从未被观测，
    // 同构拍平补齐三条链；纯观测镜像，零功能变更。判读同 v9：chain[k] 无脉冲而
    // chain[k+1] 有 → 断在 SMCk 合并站。
    (* mark_debug = "true", keep = "true" *) wire [(NUM_SMC+1)*6-1:0] dbg_crd_stb_chain;
    (* mark_debug = "true", keep = "true" *) wire [(NUM_SMC+1)*7-1:0] dbg_crd_stbaxi_chain;
    (* mark_debug = "true", keep = "true" *) wire [(NUM_SMC+1)*6-1:0] dbg_crd_ds_chain;
    genvar gi_dbg_crd;
    generate
        for (gi_dbg_crd = 0; gi_dbg_crd <= NUM_SMC; gi_dbg_crd = gi_dbg_crd + 1) begin : gen_dbg_crd_chain
            assign dbg_crd_ldb_chain[gi_dbg_crd*6 +: 6]    = crd_ldb_chain[gi_dbg_crd];
            assign dbg_crd_ldbaxi_chain[gi_dbg_crd*7 +: 7] = crd_ldbaxi_chain[gi_dbg_crd];
            assign dbg_crd_stb_chain[gi_dbg_crd*6 +: 6]    = crd_stb_chain[gi_dbg_crd];
            assign dbg_crd_stbaxi_chain[gi_dbg_crd*7 +: 7] = crd_stbaxi_chain[gi_dbg_crd];
            assign dbg_crd_ds_chain[gi_dbg_crd*6 +: 6]     = crd_ds_chain[gi_dbg_crd];
        end
    endgenerate

    wire [38:0]               de_ds_cru_ds_o_bank       [0:NUM_SMC-1];
    wire [55:0]               de_ldb_cru_ldb_o_bank     [0:NUM_SMC-1];
    wire [103:0]              de_ldb_cru_ldbaxi_o_bank  [0:NUM_SMC-1];
    wire [49:0]               de_stb_cru_stb_o_bank     [0:NUM_SMC-1];
    wire [101:0]              de_stb_cru_stbaxi_o_bank  [0:NUM_SMC-1];

    // CRU observation outputs per SMC bank. Some new SMC ARTH ports are wider than
    // legacy aiacc_top_f monitor ports; final top outputs keep legacy low bits.
    wire [9:0]                cru_fpadd_o_bank      [0:NUM_SMC-1];
    wire [7:0]                cru_fpmul_o_bank      [0:NUM_SMC-1];
    wire [7:0]                cru_fp16mul_o_bank    [0:NUM_SMC-1];
    wire [6:0]                cru_fp16mul_s0123_o_bank [0:NUM_SMC-1];
    wire [8:0]                cru_fp16mul_s4567_o_bank [0:NUM_SMC-1];
    wire [6:0]                cru_fp32addtree5to1_o_bank [0:NUM_SMC-1];
    wire [7:0]                cru_fp32addtree8to1_o_bank [0:NUM_SMC-1];
    wire [9:0]                cru_fptoint_o_bank    [0:NUM_SMC-1];
    wire [9:0]                cru_fptofp_o_bank     [0:NUM_SMC-1];
    wire [6:0]                cru_int8tofp16_o_bank [0:NUM_SMC-1];
    wire [11:0]               cru_inttoint_o_bank   [0:NUM_SMC-1];
    wire [10:0]               cru_inttofp_o_bank    [0:NUM_SMC-1];
    wire [10:0]               cru_logic_o_bank      [0:NUM_SMC-1];
    wire [17:0]               cru_intadd_o_bank     [0:NUM_SMC-1];
    wire [6:0]                cru_shiftdn_o_bank    [0:NUM_SMC-1];
    wire [134:0]              cru_shiftup_o_bank    [0:NUM_SMC-1];
    wire [279:0]              cru_rtovr_o_bank      [0:NUM_SMC-1];
    wire [199:0]              cru_ur_o_bank         [0:NUM_SMC-1];
    wire [5:0]                cru_vin0_o_bank       [0:NUM_SMC-1];
    wire [5:0]                cru_vin1_o_bank       [0:NUM_SMC-1];
    wire [5:0]                cru_vout0_o_bank      [0:NUM_SMC-1];

    // ==========================================================================
    // BMC (atcbmc300) + internal AXI
    // ==========================================================================
    // Internal SMI AXI (ds1 path, 34b addr for SLV1@0x2_0000_0000)
    wire [11:0]                  s_axi_awid;
    wire [33:0]                  s_axi_awaddr;
    wire [3:0]                   s_axi_awlen;
    wire [2:0]                   s_axi_awsize;
    wire [1:0]                   s_axi_awburst;
    wire                         s_axi_awvalid;
    wire                         s_axi_awready;
    wire [DATA_WIDTH-1:0]        s_axi_wdata;
    wire [(DATA_WIDTH/8)-1:0]    s_axi_wstrb;
    wire                         s_axi_wlast;
    wire                         s_axi_wvalid;
    wire                         s_axi_wready;
    wire [11:0]                  s_axi_bid;
    wire [1:0]                   s_axi_bresp;
    wire                         s_axi_bvalid;
    wire                         s_axi_bready;
    wire [11:0]                  s_axi_arid;
    wire [33:0]                  s_axi_araddr;
    wire [3:0]                   s_axi_arlen;
    wire [2:0]                   s_axi_arsize;
    wire [1:0]                   s_axi_arburst;
    wire                         s_axi_arvalid;
    wire                         s_axi_arready;
    wire [11:0]                  s_axi_rid;
    wire [DATA_WIDTH-1:0]        s_axi_rdata;
    wire [1:0]                   s_axi_rresp;
    wire                         s_axi_rlast;
    wire                         s_axi_rvalid;
    wire                         s_axi_rready;

    // Internal DE LDB/STB.  The BMC has eight fixed upstream slots; keeping
    // these buses at that fixed width lets NUM_SMC=1 serve as a valid
    // resource-preflight configuration while NUM_SMC=8 remains the product
    // configuration.  Unused request slots are tied off below.
    localparam integer BMC_SMC_PORTS = 8;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_arready;
    wire [BMC_SMC_PORTS*DATA_WIDTH-1:0]         de_ldb_rdata;
    wire [BMC_SMC_PORTS*AXI_ID_WIDTH-1:0]       de_ldb_rid;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_rlast;
    wire [BMC_SMC_PORTS*2-1:0]                  de_ldb_rresp;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_rvalid;
    wire [BMC_SMC_PORTS*ADDR_WIDTH-1:0]         de_ldb_araddr;
    wire [BMC_SMC_PORTS*2-1:0]                  de_ldb_arburst;
    wire [BMC_SMC_PORTS*4-1:0]                  de_ldb_arcache;
    wire [BMC_SMC_PORTS*AXI_ID_WIDTH-1:0]       de_ldb_arid;
    wire [BMC_SMC_PORTS*4-1:0]                  de_ldb_arlen;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_arlock;
    wire [BMC_SMC_PORTS*3-1:0]                  de_ldb_arprot;
    wire [BMC_SMC_PORTS*3-1:0]                  de_ldb_arsize;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_arvalid;
    wire [BMC_SMC_PORTS-1:0]                    de_ldb_rready;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_awready;
    wire [BMC_SMC_PORTS*AXI_ID_WIDTH-1:0]       de_stb_bid;
    wire [BMC_SMC_PORTS*2-1:0]                  de_stb_bresp;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_bvalid;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_wready;
    wire [BMC_SMC_PORTS*ADDR_WIDTH-1:0]         de_stb_awaddr;
    wire [BMC_SMC_PORTS*2-1:0]                  de_stb_awburst;
    wire [BMC_SMC_PORTS*4-1:0]                  de_stb_awcache;
    wire [BMC_SMC_PORTS*AXI_ID_WIDTH-1:0]       de_stb_awid;
    wire [BMC_SMC_PORTS*4-1:0]                  de_stb_awlen;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_awlock;
    wire [BMC_SMC_PORTS*3-1:0]                  de_stb_awprot;
    wire [BMC_SMC_PORTS*3-1:0]                  de_stb_awsize;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_awvalid;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_bready;
    wire [BMC_SMC_PORTS*DATA_WIDTH-1:0]         de_stb_wdata;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_wlast;
    wire [BMC_SMC_PORTS*(DATA_WIDTH/8)-1:0]     de_stb_wstrb;
    wire [BMC_SMC_PORTS-1:0]                    de_stb_wvalid;

    // ds1 / us3-us10 internal AXI wires (atcbmc300, 40b addr)
    wire [ADDR_WIDTH-1:0]   ds1_araddr, ds1_awaddr;
    wire [1:0]              ds1_arburst, ds1_awburst;
    wire [3:0]              ds1_arcache, ds1_awcache;
    wire [BMC_DS_ID_WIDTH-1:0] ds1_arid, ds1_awid, ds1_bid, ds1_rid;
    wire [7:0]              ds1_arlen, ds1_awlen;
    wire                    ds1_arlock, ds1_awlock;
    wire [2:0]              ds1_arprot, ds1_awprot;
    wire                    ds1_arready, ds1_awready;
    wire [2:0]              ds1_arsize, ds1_awsize;
    wire                    ds1_arvalid, ds1_awvalid;
    wire                    ds1_bready, ds1_bvalid;
    wire [1:0]              ds1_bresp;
    wire [BMC_DATA_WIDTH-1:0] ds1_rdata, ds1_wdata;
    wire                    ds1_rlast, ds1_rready, ds1_rvalid;
    wire [1:0]              ds1_rresp;
    wire                    ds1_wlast, ds1_wready, ds1_wvalid;
    wire [BMC_STRB_WIDTH-1:0] ds1_wstrb;

    wire [ADDR_WIDTH-1:0]   us2_araddr, us2_awaddr;
    wire [1:0]              us2_arburst, us2_awburst;
    wire [3:0]              us2_arcache, us2_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us2_arid, us2_awid, us2_bid, us2_rid;
    wire [7:0]              us2_arlen, us2_awlen;
    wire                    us2_arlock, us2_awlock;
    wire [2:0]              us2_arprot, us2_awprot;
    wire                    us2_arready, us2_awready;
    wire [2:0]              us2_arsize, us2_awsize;
    wire                    us2_arvalid, us2_awvalid;
    wire                    us2_bready, us2_bvalid;
    wire [1:0]              us2_bresp;
    wire [BMC_DATA_WIDTH-1:0] us2_rdata, us2_wdata;
    wire                    us2_rlast, us2_rready, us2_rvalid;
    wire [1:0]              us2_rresp;
    wire                    us2_wlast, us2_wready, us2_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us2_wstrb;

    wire [ADDR_WIDTH-1:0]   us3_araddr, us3_awaddr;
    wire [1:0]              us3_arburst, us3_awburst;
    wire [3:0]              us3_arcache, us3_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us3_arid, us3_awid, us3_bid, us3_rid;
    wire [7:0]              us3_arlen, us3_awlen;
    wire                    us3_arlock, us3_awlock;
    wire [2:0]              us3_arprot, us3_awprot;
    wire                    us3_arready, us3_awready;
    wire [2:0]              us3_arsize, us3_awsize;
    wire                    us3_arvalid, us3_awvalid;
    wire                    us3_bready, us3_bvalid;
    wire [1:0]              us3_bresp;
    wire [BMC_DATA_WIDTH-1:0] us3_rdata, us3_wdata;
    wire                    us3_rlast, us3_rready, us3_rvalid;
    wire [1:0]              us3_rresp;
    wire                    us3_wlast, us3_wready, us3_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us3_wstrb;
    wire [ADDR_WIDTH-1:0]   us4_araddr, us4_awaddr;
    wire [1:0]              us4_arburst, us4_awburst;
    wire [3:0]              us4_arcache, us4_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us4_arid, us4_awid, us4_bid, us4_rid;
    wire [7:0]              us4_arlen, us4_awlen;
    wire                    us4_arlock, us4_awlock;
    wire [2:0]              us4_arprot, us4_awprot;
    wire                    us4_arready, us4_awready;
    wire [2:0]              us4_arsize, us4_awsize;
    wire                    us4_arvalid, us4_awvalid;
    wire                    us4_bready, us4_bvalid;
    wire [1:0]              us4_bresp;
    wire [BMC_DATA_WIDTH-1:0] us4_rdata, us4_wdata;
    wire                    us4_rlast, us4_rready, us4_rvalid;
    wire [1:0]              us4_rresp;
    wire                    us4_wlast, us4_wready, us4_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us4_wstrb;
    wire [ADDR_WIDTH-1:0]   us5_araddr, us5_awaddr;
    wire [1:0]              us5_arburst, us5_awburst;
    wire [3:0]              us5_arcache, us5_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us5_arid, us5_awid, us5_bid, us5_rid;
    wire [7:0]              us5_arlen, us5_awlen;
    wire                    us5_arlock, us5_awlock;
    wire [2:0]              us5_arprot, us5_awprot;
    wire                    us5_arready, us5_awready;
    wire [2:0]              us5_arsize, us5_awsize;
    wire                    us5_arvalid, us5_awvalid;
    wire                    us5_bready, us5_bvalid;
    wire [1:0]              us5_bresp;
    wire [BMC_DATA_WIDTH-1:0] us5_rdata, us5_wdata;
    wire                    us5_rlast, us5_rready, us5_rvalid;
    wire [1:0]              us5_rresp;
    wire                    us5_wlast, us5_wready, us5_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us5_wstrb;
    wire [ADDR_WIDTH-1:0]   us6_araddr, us6_awaddr;
    wire [1:0]              us6_arburst, us6_awburst;
    wire [3:0]              us6_arcache, us6_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us6_arid, us6_awid, us6_bid, us6_rid;
    wire [7:0]              us6_arlen, us6_awlen;
    wire                    us6_arlock, us6_awlock;
    wire [2:0]              us6_arprot, us6_awprot;
    wire                    us6_arready, us6_awready;
    wire [2:0]              us6_arsize, us6_awsize;
    wire                    us6_arvalid, us6_awvalid;
    wire                    us6_bready, us6_bvalid;
    wire [1:0]              us6_bresp;
    wire [BMC_DATA_WIDTH-1:0] us6_rdata, us6_wdata;
    wire                    us6_rlast, us6_rready, us6_rvalid;
    wire [1:0]              us6_rresp;
    wire                    us6_wlast, us6_wready, us6_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us6_wstrb;
    wire [ADDR_WIDTH-1:0]   us7_araddr, us7_awaddr;
    wire [1:0]              us7_arburst, us7_awburst;
    wire [3:0]              us7_arcache, us7_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us7_arid, us7_awid, us7_bid, us7_rid;
    wire [7:0]              us7_arlen, us7_awlen;
    wire                    us7_arlock, us7_awlock;
    wire [2:0]              us7_arprot, us7_awprot;
    wire                    us7_arready, us7_awready;
    wire [2:0]              us7_arsize, us7_awsize;
    wire                    us7_arvalid, us7_awvalid;
    wire                    us7_bready, us7_bvalid;
    wire [1:0]              us7_bresp;
    wire [BMC_DATA_WIDTH-1:0] us7_rdata, us7_wdata;
    wire                    us7_rlast, us7_rready, us7_rvalid;
    wire [1:0]              us7_rresp;
    wire                    us7_wlast, us7_wready, us7_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us7_wstrb;
    wire [ADDR_WIDTH-1:0]   us8_araddr, us8_awaddr;
    wire [1:0]              us8_arburst, us8_awburst;
    wire [3:0]              us8_arcache, us8_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us8_arid, us8_awid, us8_bid, us8_rid;
    wire [7:0]              us8_arlen, us8_awlen;
    wire                    us8_arlock, us8_awlock;
    wire [2:0]              us8_arprot, us8_awprot;
    wire                    us8_arready, us8_awready;
    wire [2:0]              us8_arsize, us8_awsize;
    wire                    us8_arvalid, us8_awvalid;
    wire                    us8_bready, us8_bvalid;
    wire [1:0]              us8_bresp;
    wire [BMC_DATA_WIDTH-1:0] us8_rdata, us8_wdata;
    wire                    us8_rlast, us8_rready, us8_rvalid;
    wire [1:0]              us8_rresp;
    wire                    us8_wlast, us8_wready, us8_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us8_wstrb;
    wire [ADDR_WIDTH-1:0]   us9_araddr, us9_awaddr;
    wire [1:0]              us9_arburst, us9_awburst;
    wire [3:0]              us9_arcache, us9_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us9_arid, us9_awid, us9_bid, us9_rid;
    wire [7:0]              us9_arlen, us9_awlen;
    wire                    us9_arlock, us9_awlock;
    wire [2:0]              us9_arprot, us9_awprot;
    wire                    us9_arready, us9_awready;
    wire [2:0]              us9_arsize, us9_awsize;
    wire                    us9_arvalid, us9_awvalid;
    wire                    us9_bready, us9_bvalid;
    wire [1:0]              us9_bresp;
    wire [BMC_DATA_WIDTH-1:0] us9_rdata, us9_wdata;
    wire                    us9_rlast, us9_rready, us9_rvalid;
    wire [1:0]              us9_rresp;
    wire                    us9_wlast, us9_wready, us9_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us9_wstrb;
    wire [ADDR_WIDTH-1:0]   us10_araddr, us10_awaddr;
    wire [1:0]              us10_arburst, us10_awburst;
    wire [3:0]              us10_arcache, us10_awcache;
    wire [BMC_US_ID_WIDTH-1:0] us10_arid, us10_awid, us10_bid, us10_rid;
    wire [7:0]              us10_arlen, us10_awlen;
    wire                    us10_arlock, us10_awlock;
    wire [2:0]              us10_arprot, us10_awprot;
    wire                    us10_arready, us10_awready;
    wire [2:0]              us10_arsize, us10_awsize;
    wire                    us10_arvalid, us10_awvalid;
    wire                    us10_bready, us10_bvalid;
    wire [1:0]              us10_bresp;
    wire [BMC_DATA_WIDTH-1:0] us10_rdata, us10_wdata;
    wire                    us10_rlast, us10_rready, us10_rvalid;
    wire [1:0]              us10_rresp;
    wire                    us10_wlast, us10_wready, us10_wvalid;
    wire [BMC_STRB_WIDTH-1:0] us10_wstrb;
    // ds1 (BMC SLV1) <-> smi s_axi (32b addr / 12b id)
    // B/R：smi_top 为 AXI slave，bid/rid/bvalid/rvalid 由 smi 驱动 → 接 BMC ds1 输入
    assign ds1_bid      = s_axi_bid[BMC_DS_ID_WIDTH-1:0];
    assign ds1_rid      = s_axi_rid[BMC_DS_ID_WIDTH-1:0];
    assign s_axi_awid   = {4'b0, ds1_awid};
    assign s_axi_awaddr = ds1_awaddr[33:0];
    assign s_axi_awlen  = ds1_awlen[3:0];
    assign s_axi_awsize = ds1_awsize;
    assign s_axi_awburst= ds1_awburst;
    assign s_axi_awvalid= ds1_awvalid;
    assign ds1_awready  = s_axi_awready;
    assign s_axi_wdata  = ds1_wdata;
    assign s_axi_wstrb  = ds1_wstrb;
    assign s_axi_wlast  = ds1_wlast;
    assign s_axi_wvalid = ds1_wvalid;
    assign ds1_wready   = s_axi_wready;
    assign ds1_bresp    = s_axi_bresp;
    assign ds1_bvalid   = s_axi_bvalid;
    assign s_axi_bready = ds1_bready;
    assign s_axi_arid   = {4'b0, ds1_arid};
    assign s_axi_araddr = ds1_araddr[33:0];
    assign s_axi_arlen  = ds1_arlen[3:0];
    assign s_axi_arsize = ds1_arsize;
    assign s_axi_arburst= ds1_arburst;
    assign s_axi_arvalid= ds1_arvalid;
    assign ds1_arready  = s_axi_arready;
    assign ds1_rdata    = s_axi_rdata;
    assign ds1_rresp    = s_axi_rresp;
    assign ds1_rlast    = s_axi_rlast;
    assign ds1_rvalid   = s_axi_rvalid;
    assign s_axi_rready = ds1_rready;

    // SMC <-> BMC us3-us10

    assign de_ldb_rdata   = { us10_rdata, us9_rdata, us8_rdata, us7_rdata, us6_rdata, us5_rdata, us4_rdata, us3_rdata };
    assign de_ldb_rid     = { us10_rid[AXI_ID_WIDTH-1:0], us9_rid[AXI_ID_WIDTH-1:0], us8_rid[AXI_ID_WIDTH-1:0], us7_rid[AXI_ID_WIDTH-1:0],
                              us6_rid[AXI_ID_WIDTH-1:0], us5_rid[AXI_ID_WIDTH-1:0], us4_rid[AXI_ID_WIDTH-1:0], us3_rid[AXI_ID_WIDTH-1:0] };
    assign de_ldb_rlast   = { us10_rlast, us9_rlast, us8_rlast, us7_rlast, us6_rlast, us5_rlast, us4_rlast, us3_rlast };
    assign de_ldb_rresp   = { us10_rresp, us9_rresp, us8_rresp, us7_rresp, us6_rresp, us5_rresp, us4_rresp, us3_rresp };
    assign de_ldb_rvalid  = { us10_rvalid, us9_rvalid, us8_rvalid, us7_rvalid, us6_rvalid, us5_rvalid, us4_rvalid, us3_rvalid };
    assign de_ldb_arready  = { us10_arready, us9_arready, us8_arready, us7_arready, us6_arready, us5_arready, us4_arready, us3_arready };
    assign de_stb_awready   = { us10_awready, us9_awready, us8_awready, us7_awready, us6_awready, us5_awready, us4_awready, us3_awready };
    assign de_stb_wready    = { us10_wready, us9_wready, us8_wready, us7_wready, us6_wready, us5_wready, us4_wready, us3_wready };
    assign de_stb_bid      = { us10_bid[AXI_ID_WIDTH-1:0], us9_bid[AXI_ID_WIDTH-1:0], us8_bid[AXI_ID_WIDTH-1:0], us7_bid[AXI_ID_WIDTH-1:0],
                               us6_bid[AXI_ID_WIDTH-1:0], us5_bid[AXI_ID_WIDTH-1:0], us4_bid[AXI_ID_WIDTH-1:0], us3_bid[AXI_ID_WIDTH-1:0] };
    assign de_stb_bresp    = { us10_bresp, us9_bresp, us8_bresp, us7_bresp, us6_bresp, us5_bresp, us4_bresp, us3_bresp };
    assign de_stb_bvalid   = { us10_bvalid, us9_bvalid, us8_bvalid, us7_bvalid, us6_bvalid, us5_bvalid, us4_bvalid, us3_bvalid };

    generate
        if (NUM_SMC < BMC_SMC_PORTS) begin : gen_unused_smc_bmc_tieoff
            localparam integer UNUSED_SMC_PORTS = BMC_SMC_PORTS - NUM_SMC;
            assign de_ldb_araddr [NUM_SMC*ADDR_WIDTH       +: UNUSED_SMC_PORTS*ADDR_WIDTH]       = '0;
            assign de_ldb_arburst[NUM_SMC*2                +: UNUSED_SMC_PORTS*2]                = '0;
            assign de_ldb_arcache[NUM_SMC*4                +: UNUSED_SMC_PORTS*4]                = '0;
            assign de_ldb_arid   [NUM_SMC*AXI_ID_WIDTH     +: UNUSED_SMC_PORTS*AXI_ID_WIDTH]     = '0;
            assign de_ldb_arlen  [NUM_SMC*4                +: UNUSED_SMC_PORTS*4]                = '0;
            assign de_ldb_arlock [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_ldb_arprot [NUM_SMC*3                +: UNUSED_SMC_PORTS*3]                = '0;
            assign de_ldb_arsize [NUM_SMC*3                +: UNUSED_SMC_PORTS*3]                = '0;
            assign de_ldb_arvalid[NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_ldb_rready [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;

            assign de_stb_awaddr [NUM_SMC*ADDR_WIDTH       +: UNUSED_SMC_PORTS*ADDR_WIDTH]       = '0;
            assign de_stb_awburst[NUM_SMC*2                +: UNUSED_SMC_PORTS*2]                = '0;
            assign de_stb_awcache[NUM_SMC*4                +: UNUSED_SMC_PORTS*4]                = '0;
            assign de_stb_awid   [NUM_SMC*AXI_ID_WIDTH     +: UNUSED_SMC_PORTS*AXI_ID_WIDTH]     = '0;
            assign de_stb_awlen  [NUM_SMC*4                +: UNUSED_SMC_PORTS*4]                = '0;
            assign de_stb_awlock [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_stb_awprot [NUM_SMC*3                +: UNUSED_SMC_PORTS*3]                = '0;
            assign de_stb_awsize [NUM_SMC*3                +: UNUSED_SMC_PORTS*3]                = '0;
            assign de_stb_awvalid[NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_stb_bready [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_stb_wdata  [NUM_SMC*DATA_WIDTH       +: UNUSED_SMC_PORTS*DATA_WIDTH]       = '0;
            assign de_stb_wlast  [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
            assign de_stb_wstrb  [NUM_SMC*(DATA_WIDTH/8)   +: UNUSED_SMC_PORTS*(DATA_WIDTH/8)]   = '0;
            assign de_stb_wvalid [NUM_SMC                  +: UNUSED_SMC_PORTS]                  = '0;
        end
    endgenerate

    // ---- MST2 = UART_m锛氱┖闂蹭富鏈?----
    assign us2_araddr   = {ADDR_WIDTH{1'b0}};
    assign us2_arburst  = 2'b01;
    assign us2_arcache  = 4'd0;
    assign us2_arid     = {BMC_US_ID_WIDTH{1'b0}};
    assign us2_arlen    = 8'd0;
    assign us2_arlock   = 1'b0;
    assign us2_arprot   = 3'd0;
    assign us2_arsize   = 3'd4; // 128-bit
    assign us2_arvalid  = 1'b0;
    assign us2_awaddr   = {ADDR_WIDTH{1'b0}};
    assign us2_awburst  = 2'b01;
    assign us2_awcache  = 4'd0;
    assign us2_awid     = {BMC_US_ID_WIDTH{1'b0}};
    assign us2_awlen    = 8'd0;
    assign us2_awlock   = 1'b0;
    assign us2_awprot   = 3'd0;
    assign us2_awsize   = 3'd4;
    assign us2_awvalid  = 1'b0;
    assign us2_bready   = 1'b1;
    assign us2_rready   = 1'b1;
    assign us2_wdata    = {BMC_DATA_WIDTH{1'b0}};
    assign us2_wlast    = 1'b0;
    assign us2_wstrb    = {BMC_STRB_WIDTH{1'b0}};
    assign us2_wvalid   = 1'b0;

    // ---- SMC0 -> us3 ----
    assign us3_araddr   = de_ldb_araddr[0*ADDR_WIDTH +: ADDR_WIDTH];
    assign us3_arburst  = de_ldb_arburst[0*2 +: 2];
    assign us3_arcache  = de_ldb_arcache[0*4 +: 4];
    assign us3_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us3_arlen    = {4'b0, de_ldb_arlen[0*4 +: 4]};
    assign us3_arlock   = de_ldb_arlock[0];
    assign us3_arprot   = de_ldb_arprot[0*3 +: 3];
    assign us3_arsize   = de_ldb_arsize[0*3 +: 3];
    assign us3_arvalid  = de_ldb_arvalid[0];
    assign us3_rready   = de_ldb_rready[0];
    assign us3_awaddr   = de_stb_awaddr[0*ADDR_WIDTH +: ADDR_WIDTH];
    assign us3_awburst  = de_stb_awburst[0*2 +: 2];
    assign us3_awcache  = de_stb_awcache[0*4 +: 4];
    assign us3_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us3_awlen    = {4'b0, de_stb_awlen[0*4 +: 4]};
    assign us3_awlock   = de_stb_awlock[0];
    assign us3_awprot   = de_stb_awprot[0*3 +: 3];
    assign us3_awsize   = de_stb_awsize[0*3 +: 3];
    assign us3_awvalid  = de_stb_awvalid[0];
    assign us3_bready   = de_stb_bready[0];
    assign us3_wdata    = de_stb_wdata[0*DATA_WIDTH +: DATA_WIDTH];
    assign us3_wlast    = de_stb_wlast[0];
    assign us3_wstrb    = de_stb_wstrb[0*16 +: 16];
    assign us3_wvalid   = de_stb_wvalid[0];

    // ---- SMC1 -> us4 ----
    assign us4_araddr   = de_ldb_araddr[1*ADDR_WIDTH +: ADDR_WIDTH];
    assign us4_arburst  = de_ldb_arburst[1*2 +: 2];
    assign us4_arcache  = de_ldb_arcache[1*4 +: 4];
    assign us4_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[1*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us4_arlen    = {4'b0, de_ldb_arlen[1*4 +: 4]};
    assign us4_arlock   = de_ldb_arlock[1];
    assign us4_arprot   = de_ldb_arprot[1*3 +: 3];
    assign us4_arsize   = de_ldb_arsize[1*3 +: 3];
    assign us4_arvalid  = de_ldb_arvalid[1];
    assign us4_rready   = de_ldb_rready[1];
    assign us4_awaddr   = de_stb_awaddr[1*ADDR_WIDTH +: ADDR_WIDTH];
    assign us4_awburst  = de_stb_awburst[1*2 +: 2];
    assign us4_awcache  = de_stb_awcache[1*4 +: 4];
    assign us4_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[1*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us4_awlen    = {4'b0, de_stb_awlen[1*4 +: 4]};
    assign us4_awlock   = de_stb_awlock[1];
    assign us4_awprot   = de_stb_awprot[1*3 +: 3];
    assign us4_awsize   = de_stb_awsize[1*3 +: 3];
    assign us4_awvalid  = de_stb_awvalid[1];
    assign us4_bready   = de_stb_bready[1];
    assign us4_wdata    = de_stb_wdata[1*DATA_WIDTH +: DATA_WIDTH];
    assign us4_wlast    = de_stb_wlast[1];
    assign us4_wstrb    = de_stb_wstrb[1*16 +: 16];
    assign us4_wvalid   = de_stb_wvalid[1];

    // ---- SMC2 -> us5 ----
    assign us5_araddr   = de_ldb_araddr[2*ADDR_WIDTH +: ADDR_WIDTH];
    assign us5_arburst  = de_ldb_arburst[2*2 +: 2];
    assign us5_arcache  = de_ldb_arcache[2*4 +: 4];
    assign us5_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[2*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us5_arlen    = {4'b0, de_ldb_arlen[2*4 +: 4]};
    assign us5_arlock   = de_ldb_arlock[2];
    assign us5_arprot   = de_ldb_arprot[2*3 +: 3];
    assign us5_arsize   = de_ldb_arsize[2*3 +: 3];
    assign us5_arvalid  = de_ldb_arvalid[2];
    assign us5_rready   = de_ldb_rready[2];
    assign us5_awaddr   = de_stb_awaddr[2*ADDR_WIDTH +: ADDR_WIDTH];
    assign us5_awburst  = de_stb_awburst[2*2 +: 2];
    assign us5_awcache  = de_stb_awcache[2*4 +: 4];
    assign us5_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[2*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us5_awlen    = {4'b0, de_stb_awlen[2*4 +: 4]};
    assign us5_awlock   = de_stb_awlock[2];
    assign us5_awprot   = de_stb_awprot[2*3 +: 3];
    assign us5_awsize   = de_stb_awsize[2*3 +: 3];
    assign us5_awvalid  = de_stb_awvalid[2];
    assign us5_bready   = de_stb_bready[2];
    assign us5_wdata    = de_stb_wdata[2*DATA_WIDTH +: DATA_WIDTH];
    assign us5_wlast    = de_stb_wlast[2];
    assign us5_wstrb    = de_stb_wstrb[2*16 +: 16];
    assign us5_wvalid   = de_stb_wvalid[2];

    // ---- SMC3 -> us6 ----
    assign us6_araddr   = de_ldb_araddr[3*ADDR_WIDTH +: ADDR_WIDTH];
    assign us6_arburst  = de_ldb_arburst[3*2 +: 2];
    assign us6_arcache  = de_ldb_arcache[3*4 +: 4];
    assign us6_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[3*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us6_arlen    = {4'b0, de_ldb_arlen[3*4 +: 4]};
    assign us6_arlock   = de_ldb_arlock[3];
    assign us6_arprot   = de_ldb_arprot[3*3 +: 3];
    assign us6_arsize   = de_ldb_arsize[3*3 +: 3];
    assign us6_arvalid  = de_ldb_arvalid[3];
    assign us6_rready   = de_ldb_rready[3];
    assign us6_awaddr   = de_stb_awaddr[3*ADDR_WIDTH +: ADDR_WIDTH];
    assign us6_awburst  = de_stb_awburst[3*2 +: 2];
    assign us6_awcache  = de_stb_awcache[3*4 +: 4];
    assign us6_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[3*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us6_awlen    = {4'b0, de_stb_awlen[3*4 +: 4]};
    assign us6_awlock   = de_stb_awlock[3];
    assign us6_awprot   = de_stb_awprot[3*3 +: 3];
    assign us6_awsize   = de_stb_awsize[3*3 +: 3];
    assign us6_awvalid  = de_stb_awvalid[3];
    assign us6_bready   = de_stb_bready[3];
    assign us6_wdata    = de_stb_wdata[3*DATA_WIDTH +: DATA_WIDTH];
    assign us6_wlast    = de_stb_wlast[3];
    assign us6_wstrb    = de_stb_wstrb[3*16 +: 16];
    assign us6_wvalid   = de_stb_wvalid[3];

    // ---- SMC4 -> us7 ----
    assign us7_araddr   = de_ldb_araddr[4*ADDR_WIDTH +: ADDR_WIDTH];
    assign us7_arburst  = de_ldb_arburst[4*2 +: 2];
    assign us7_arcache  = de_ldb_arcache[4*4 +: 4];
    assign us7_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[4*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us7_arlen    = {4'b0, de_ldb_arlen[4*4 +: 4]};
    assign us7_arlock   = de_ldb_arlock[4];
    assign us7_arprot   = de_ldb_arprot[4*3 +: 3];
    assign us7_arsize   = de_ldb_arsize[4*3 +: 3];
    assign us7_arvalid  = de_ldb_arvalid[4];
    assign us7_rready   = de_ldb_rready[4];
    assign us7_awaddr   = de_stb_awaddr[4*ADDR_WIDTH +: ADDR_WIDTH];
    assign us7_awburst  = de_stb_awburst[4*2 +: 2];
    assign us7_awcache  = de_stb_awcache[4*4 +: 4];
    assign us7_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[4*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us7_awlen    = {4'b0, de_stb_awlen[4*4 +: 4]};
    assign us7_awlock   = de_stb_awlock[4];
    assign us7_awprot   = de_stb_awprot[4*3 +: 3];
    assign us7_awsize   = de_stb_awsize[4*3 +: 3];
    assign us7_awvalid  = de_stb_awvalid[4];
    assign us7_bready   = de_stb_bready[4];
    assign us7_wdata    = de_stb_wdata[4*DATA_WIDTH +: DATA_WIDTH];
    assign us7_wlast    = de_stb_wlast[4];
    assign us7_wstrb    = de_stb_wstrb[4*16 +: 16];
    assign us7_wvalid   = de_stb_wvalid[4];

    // ---- SMC5 -> us8 ----
    assign us8_araddr   = de_ldb_araddr[5*ADDR_WIDTH +: ADDR_WIDTH];
    assign us8_arburst  = de_ldb_arburst[5*2 +: 2];
    assign us8_arcache  = de_ldb_arcache[5*4 +: 4];
    assign us8_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[5*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us8_arlen    = {4'b0, de_ldb_arlen[5*4 +: 4]};
    assign us8_arlock   = de_ldb_arlock[5];
    assign us8_arprot   = de_ldb_arprot[5*3 +: 3];
    assign us8_arsize   = de_ldb_arsize[5*3 +: 3];
    assign us8_arvalid  = de_ldb_arvalid[5];
    assign us8_rready   = de_ldb_rready[5];
    assign us8_awaddr   = de_stb_awaddr[5*ADDR_WIDTH +: ADDR_WIDTH];
    assign us8_awburst  = de_stb_awburst[5*2 +: 2];
    assign us8_awcache  = de_stb_awcache[5*4 +: 4];
    assign us8_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[5*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us8_awlen    = {4'b0, de_stb_awlen[5*4 +: 4]};
    assign us8_awlock   = de_stb_awlock[5];
    assign us8_awprot   = de_stb_awprot[5*3 +: 3];
    assign us8_awsize   = de_stb_awsize[5*3 +: 3];
    assign us8_awvalid  = de_stb_awvalid[5];
    assign us8_bready   = de_stb_bready[5];
    assign us8_wdata    = de_stb_wdata[5*DATA_WIDTH +: DATA_WIDTH];
    assign us8_wlast    = de_stb_wlast[5];
    assign us8_wstrb    = de_stb_wstrb[5*16 +: 16];
    assign us8_wvalid   = de_stb_wvalid[5];

    // ---- SMC6 -> us9 ----
    assign us9_araddr   = de_ldb_araddr[6*ADDR_WIDTH +: ADDR_WIDTH];
    assign us9_arburst  = de_ldb_arburst[6*2 +: 2];
    assign us9_arcache  = de_ldb_arcache[6*4 +: 4];
    assign us9_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[6*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us9_arlen    = {4'b0, de_ldb_arlen[6*4 +: 4]};
    assign us9_arlock   = de_ldb_arlock[6];
    assign us9_arprot   = de_ldb_arprot[6*3 +: 3];
    assign us9_arsize   = de_ldb_arsize[6*3 +: 3];
    assign us9_arvalid  = de_ldb_arvalid[6];
    assign us9_rready   = de_ldb_rready[6];
    assign us9_awaddr   = de_stb_awaddr[6*ADDR_WIDTH +: ADDR_WIDTH];
    assign us9_awburst  = de_stb_awburst[6*2 +: 2];
    assign us9_awcache  = de_stb_awcache[6*4 +: 4];
    assign us9_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[6*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us9_awlen    = {4'b0, de_stb_awlen[6*4 +: 4]};
    assign us9_awlock   = de_stb_awlock[6];
    assign us9_awprot   = de_stb_awprot[6*3 +: 3];
    assign us9_awsize   = de_stb_awsize[6*3 +: 3];
    assign us9_awvalid  = de_stb_awvalid[6];
    assign us9_bready   = de_stb_bready[6];
    assign us9_wdata    = de_stb_wdata[6*DATA_WIDTH +: DATA_WIDTH];
    assign us9_wlast    = de_stb_wlast[6];
    assign us9_wstrb    = de_stb_wstrb[6*16 +: 16];
    assign us9_wvalid   = de_stb_wvalid[6];

    // ---- SMC7 -> us10 ----
    assign us10_araddr   = de_ldb_araddr[7*ADDR_WIDTH +: ADDR_WIDTH];
    assign us10_arburst  = de_ldb_arburst[7*2 +: 2];
    assign us10_arcache  = de_ldb_arcache[7*4 +: 4];
    assign us10_arid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_ldb_arid[7*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us10_arlen    = {4'b0, de_ldb_arlen[7*4 +: 4]};
    assign us10_arlock   = de_ldb_arlock[7];
    assign us10_arprot   = de_ldb_arprot[7*3 +: 3];
    assign us10_arsize   = de_ldb_arsize[7*3 +: 3];
    assign us10_arvalid  = de_ldb_arvalid[7];
    assign us10_rready   = de_ldb_rready[7];
    assign us10_awaddr   = de_stb_awaddr[7*ADDR_WIDTH +: ADDR_WIDTH];
    assign us10_awburst  = de_stb_awburst[7*2 +: 2];
    assign us10_awcache  = de_stb_awcache[7*4 +: 4];
    assign us10_awid     = {{(BMC_US_ID_WIDTH-AXI_ID_WIDTH){1'b0}}, de_stb_awid[7*AXI_ID_WIDTH +: AXI_ID_WIDTH]};
    assign us10_awlen    = {4'b0, de_stb_awlen[7*4 +: 4]};
    assign us10_awlock   = de_stb_awlock[7];
    assign us10_awprot   = de_stb_awprot[7*3 +: 3];
    assign us10_awsize   = de_stb_awsize[7*3 +: 3];
    assign us10_awvalid  = de_stb_awvalid[7];
    assign us10_bready   = de_stb_bready[7];
    assign us10_wdata    = de_stb_wdata[7*DATA_WIDTH +: DATA_WIDTH];
    assign us10_wlast    = de_stb_wlast[7];
    assign us10_wstrb    = de_stb_wstrb[7*16 +: 16];
    assign us10_wvalid   = de_stb_wvalid[7];

    // ds2..ds9 BID/RID：BMC 为 8b ID，外部 slave 常为 3b；高位须在 TB/FPGA top 补 0
    // （bmc_ds* bid/rid 为本模块 input，此处不可驱动）

    atcbmc300 u_atcbmc300 (
    // ---- MST0 = PCIe_m ----
    .us0_araddr   (bmc_us0_araddr  ),
    .us0_arburst  (bmc_us0_arburst ),
    .us0_arcache  (bmc_us0_arcache ),
    .us0_arid     (bmc_us0_arid    ),
    .us0_arlen    (bmc_us0_arlen   ),
    .us0_arlock   (bmc_us0_arlock  ),
    .us0_arprot   (bmc_us0_arprot  ),
    .us0_arready  (bmc_us0_arready ),
    .us0_arsize   (bmc_us0_arsize  ),
    .us0_arvalid  (bmc_us0_arvalid ),
    .us0_awaddr   (bmc_us0_awaddr  ),
    .us0_awburst  (bmc_us0_awburst ),
    .us0_awcache  (bmc_us0_awcache ),
    .us0_awid     (bmc_us0_awid    ),
    .us0_awlen    (bmc_us0_awlen   ),
    .us0_awlock   (bmc_us0_awlock  ),
    .us0_awprot   (bmc_us0_awprot  ),
    .us0_awready  (bmc_us0_awready ),
    .us0_awsize   (bmc_us0_awsize  ),
    .us0_awvalid  (bmc_us0_awvalid ),
    .us0_bid      (bmc_us0_bid     ),
    .us0_bready   (bmc_us0_bready  ),
    .us0_bresp    (bmc_us0_bresp   ),
    .us0_bvalid   (bmc_us0_bvalid  ),
    .us0_rdata    (bmc_us0_rdata   ),
    .us0_rid      (bmc_us0_rid     ),
    .us0_rlast    (bmc_us0_rlast   ),
    .us0_rready   (bmc_us0_rready  ),
    .us0_rresp    (bmc_us0_rresp   ),
    .us0_rvalid   (bmc_us0_rvalid  ),
    .us0_wdata    (bmc_us0_wdata   ),
    .us0_wlast    (bmc_us0_wlast   ),
    .us0_wready   (bmc_us0_wready  ),
    .us0_wstrb    (bmc_us0_wstrb   ),
    .us0_wvalid   (bmc_us0_wvalid  ),

    // ---- MST1 = PCIe_smi ----
    .us1_araddr   (bmc_us1_araddr  ),
    .us1_arburst  (bmc_us1_arburst ),
    .us1_arcache  (bmc_us1_arcache ),
    .us1_arid     (bmc_us1_arid    ),
    .us1_arlen    (bmc_us1_arlen   ),
    .us1_arlock   (bmc_us1_arlock  ),
    .us1_arprot   (bmc_us1_arprot  ),
    .us1_arready  (bmc_us1_arready ),
    .us1_arsize   (bmc_us1_arsize  ),
    .us1_arvalid  (bmc_us1_arvalid ),
    .us1_awaddr   (bmc_us1_awaddr  ),
    .us1_awburst  (bmc_us1_awburst ),
    .us1_awcache  (bmc_us1_awcache ),
    .us1_awid     (bmc_us1_awid    ),
    .us1_awlen    (bmc_us1_awlen   ),
    .us1_awlock   (bmc_us1_awlock  ),
    .us1_awprot   (bmc_us1_awprot  ),
    .us1_awready  (bmc_us1_awready ),
    .us1_awsize   (bmc_us1_awsize  ),
    .us1_awvalid  (bmc_us1_awvalid ),
    .us1_bid      (bmc_us1_bid     ),
    .us1_bready   (bmc_us1_bready  ),
    .us1_bresp    (bmc_us1_bresp   ),
    .us1_bvalid   (bmc_us1_bvalid  ),
    .us1_rdata    (bmc_us1_rdata   ),
    .us1_rid      (bmc_us1_rid     ),
    .us1_rlast    (bmc_us1_rlast   ),
    .us1_rready   (bmc_us1_rready  ),
    .us1_rresp    (bmc_us1_rresp   ),
    .us1_rvalid   (bmc_us1_rvalid  ),
    .us1_wdata    (bmc_us1_wdata   ),
    .us1_wlast    (bmc_us1_wlast   ),
    .us1_wready   (bmc_us1_wready  ),
    .us1_wstrb    (bmc_us1_wstrb   ),
    .us1_wvalid   (bmc_us1_wvalid  ),

    // ---- MST2 = UART_m ----
    .us2_araddr   (us2_araddr  ),
    .us2_arburst  (us2_arburst ),
    .us2_arcache  (us2_arcache ),
    .us2_arid     (us2_arid    ),
    .us2_arlen    (us2_arlen   ),
    .us2_arlock   (us2_arlock  ),
    .us2_arprot   (us2_arprot  ),
    .us2_arready  (us2_arready ),
    .us2_arsize   (us2_arsize  ),
    .us2_arvalid  (us2_arvalid ),
    .us2_awaddr   (us2_awaddr  ),
    .us2_awburst  (us2_awburst ),
    .us2_awcache  (us2_awcache ),
    .us2_awid     (us2_awid    ),
    .us2_awlen    (us2_awlen   ),
    .us2_awlock   (us2_awlock  ),
    .us2_awprot   (us2_awprot  ),
    .us2_awready  (us2_awready ),
    .us2_awsize   (us2_awsize  ),
    .us2_awvalid  (us2_awvalid ),
    .us2_bid      (us2_bid     ),
    .us2_bready   (us2_bready  ),
    .us2_bresp    (us2_bresp   ),
    .us2_bvalid   (us2_bvalid  ),
    .us2_rdata    (us2_rdata   ),
    .us2_rid      (us2_rid     ),
    .us2_rlast    (us2_rlast   ),
    .us2_rready   (us2_rready  ),
    .us2_rresp    (us2_rresp   ),
    .us2_rvalid   (us2_rvalid  ),
    .us2_wdata    (us2_wdata   ),
    .us2_wlast    (us2_wlast   ),
    .us2_wready   (us2_wready  ),
    .us2_wstrb    (us2_wstrb   ),
    .us2_wvalid   (us2_wvalid  ),

    // ---- MST3 = AIACC_m0 ----
    .us3_araddr   (us3_araddr  ),
    .us3_arburst  (us3_arburst ),
    .us3_arcache  (us3_arcache ),
    .us3_arid     (us3_arid    ),
    .us3_arlen    (us3_arlen   ),
    .us3_arlock   (us3_arlock  ),
    .us3_arprot   (us3_arprot  ),
    .us3_arready  (us3_arready ),
    .us3_arsize   (us3_arsize  ),
    .us3_arvalid  (us3_arvalid ),
    .us3_awaddr   (us3_awaddr  ),
    .us3_awburst  (us3_awburst ),
    .us3_awcache  (us3_awcache ),
    .us3_awid     (us3_awid    ),
    .us3_awlen    (us3_awlen   ),
    .us3_awlock   (us3_awlock  ),
    .us3_awprot   (us3_awprot  ),
    .us3_awready  (us3_awready ),
    .us3_awsize   (us3_awsize  ),
    .us3_awvalid  (us3_awvalid ),
    .us3_bid      (us3_bid     ),
    .us3_bready   (us3_bready  ),
    .us3_bresp    (us3_bresp   ),
    .us3_bvalid   (us3_bvalid  ),
    .us3_rdata    (us3_rdata   ),
    .us3_rid      (us3_rid     ),
    .us3_rlast    (us3_rlast   ),
    .us3_rready   (us3_rready  ),
    .us3_rresp    (us3_rresp   ),
    .us3_rvalid   (us3_rvalid  ),
    .us3_wdata    (us3_wdata   ),
    .us3_wlast    (us3_wlast   ),
    .us3_wready   (us3_wready  ),
    .us3_wstrb    (us3_wstrb   ),
    .us3_wvalid   (us3_wvalid  ),

    // ---- MST4 = AIACC_m1 ----
    .us4_araddr   (us4_araddr  ),
    .us4_arburst  (us4_arburst ),
    .us4_arcache  (us4_arcache ),
    .us4_arid     (us4_arid    ),
    .us4_arlen    (us4_arlen   ),
    .us4_arlock   (us4_arlock  ),
    .us4_arprot   (us4_arprot  ),
    .us4_arready  (us4_arready ),
    .us4_arsize   (us4_arsize  ),
    .us4_arvalid  (us4_arvalid ),
    .us4_awaddr   (us4_awaddr  ),
    .us4_awburst  (us4_awburst ),
    .us4_awcache  (us4_awcache ),
    .us4_awid     (us4_awid    ),
    .us4_awlen    (us4_awlen   ),
    .us4_awlock   (us4_awlock  ),
    .us4_awprot   (us4_awprot  ),
    .us4_awready  (us4_awready ),
    .us4_awsize   (us4_awsize  ),
    .us4_awvalid  (us4_awvalid ),
    .us4_bid      (us4_bid     ),
    .us4_bready   (us4_bready  ),
    .us4_bresp    (us4_bresp   ),
    .us4_bvalid   (us4_bvalid  ),
    .us4_rdata    (us4_rdata   ),
    .us4_rid      (us4_rid     ),
    .us4_rlast    (us4_rlast   ),
    .us4_rready   (us4_rready  ),
    .us4_rresp    (us4_rresp   ),
    .us4_rvalid   (us4_rvalid  ),
    .us4_wdata    (us4_wdata   ),
    .us4_wlast    (us4_wlast   ),
    .us4_wready   (us4_wready  ),
    .us4_wstrb    (us4_wstrb   ),
    .us4_wvalid   (us4_wvalid  ),

    // ---- MST5 = AIACC_m2 ----
    .us5_araddr   (us5_araddr  ),
    .us5_arburst  (us5_arburst ),
    .us5_arcache  (us5_arcache ),
    .us5_arid     (us5_arid    ),
    .us5_arlen    (us5_arlen   ),
    .us5_arlock   (us5_arlock  ),
    .us5_arprot   (us5_arprot  ),
    .us5_arready  (us5_arready ),
    .us5_arsize   (us5_arsize  ),
    .us5_arvalid  (us5_arvalid ),
    .us5_awaddr   (us5_awaddr  ),
    .us5_awburst  (us5_awburst ),
    .us5_awcache  (us5_awcache ),
    .us5_awid     (us5_awid    ),
    .us5_awlen    (us5_awlen   ),
    .us5_awlock   (us5_awlock  ),
    .us5_awprot   (us5_awprot  ),
    .us5_awready  (us5_awready ),
    .us5_awsize   (us5_awsize  ),
    .us5_awvalid  (us5_awvalid ),
    .us5_bid      (us5_bid     ),
    .us5_bready   (us5_bready  ),
    .us5_bresp    (us5_bresp   ),
    .us5_bvalid   (us5_bvalid  ),
    .us5_rdata    (us5_rdata   ),
    .us5_rid      (us5_rid     ),
    .us5_rlast    (us5_rlast   ),
    .us5_rready   (us5_rready  ),
    .us5_rresp    (us5_rresp   ),
    .us5_rvalid   (us5_rvalid  ),
    .us5_wdata    (us5_wdata   ),
    .us5_wlast    (us5_wlast   ),
    .us5_wready   (us5_wready  ),
    .us5_wstrb    (us5_wstrb   ),
    .us5_wvalid   (us5_wvalid  ),

    // ---- MST6 = AIACC_m3 ----
    .us6_araddr   (us6_araddr  ),
    .us6_arburst  (us6_arburst ),
    .us6_arcache  (us6_arcache ),
    .us6_arid     (us6_arid    ),
    .us6_arlen    (us6_arlen   ),
    .us6_arlock   (us6_arlock  ),
    .us6_arprot   (us6_arprot  ),
    .us6_arready  (us6_arready ),
    .us6_arsize   (us6_arsize  ),
    .us6_arvalid  (us6_arvalid ),
    .us6_awaddr   (us6_awaddr  ),
    .us6_awburst  (us6_awburst ),
    .us6_awcache  (us6_awcache ),
    .us6_awid     (us6_awid    ),
    .us6_awlen    (us6_awlen   ),
    .us6_awlock   (us6_awlock  ),
    .us6_awprot   (us6_awprot  ),
    .us6_awready  (us6_awready ),
    .us6_awsize   (us6_awsize  ),
    .us6_awvalid  (us6_awvalid ),
    .us6_bid      (us6_bid     ),
    .us6_bready   (us6_bready  ),
    .us6_bresp    (us6_bresp   ),
    .us6_bvalid   (us6_bvalid  ),
    .us6_rdata    (us6_rdata   ),
    .us6_rid      (us6_rid     ),
    .us6_rlast    (us6_rlast   ),
    .us6_rready   (us6_rready  ),
    .us6_rresp    (us6_rresp   ),
    .us6_rvalid   (us6_rvalid  ),
    .us6_wdata    (us6_wdata   ),
    .us6_wlast    (us6_wlast   ),
    .us6_wready   (us6_wready  ),
    .us6_wstrb    (us6_wstrb   ),
    .us6_wvalid   (us6_wvalid  ),

    // ---- MST7 = AIACC_m4 ----
    .us7_araddr   (us7_araddr  ),
    .us7_arburst  (us7_arburst ),
    .us7_arcache  (us7_arcache ),
    .us7_arid     (us7_arid    ),
    .us7_arlen    (us7_arlen   ),
    .us7_arlock   (us7_arlock  ),
    .us7_arprot   (us7_arprot  ),
    .us7_arready  (us7_arready ),
    .us7_arsize   (us7_arsize  ),
    .us7_arvalid  (us7_arvalid ),
    .us7_awaddr   (us7_awaddr  ),
    .us7_awburst  (us7_awburst ),
    .us7_awcache  (us7_awcache ),
    .us7_awid     (us7_awid    ),
    .us7_awlen    (us7_awlen   ),
    .us7_awlock   (us7_awlock  ),
    .us7_awprot   (us7_awprot  ),
    .us7_awready  (us7_awready ),
    .us7_awsize   (us7_awsize  ),
    .us7_awvalid  (us7_awvalid ),
    .us7_bid      (us7_bid     ),
    .us7_bready   (us7_bready  ),
    .us7_bresp    (us7_bresp   ),
    .us7_bvalid   (us7_bvalid  ),
    .us7_rdata    (us7_rdata   ),
    .us7_rid      (us7_rid     ),
    .us7_rlast    (us7_rlast   ),
    .us7_rready   (us7_rready  ),
    .us7_rresp    (us7_rresp   ),
    .us7_rvalid   (us7_rvalid  ),
    .us7_wdata    (us7_wdata   ),
    .us7_wlast    (us7_wlast   ),
    .us7_wready   (us7_wready  ),
    .us7_wstrb    (us7_wstrb   ),
    .us7_wvalid   (us7_wvalid  ),

    // ---- MST8 = AIACC_m5 ----
    .us8_araddr   (us8_araddr  ),
    .us8_arburst  (us8_arburst ),
    .us8_arcache  (us8_arcache ),
    .us8_arid     (us8_arid    ),
    .us8_arlen    (us8_arlen   ),
    .us8_arlock   (us8_arlock  ),
    .us8_arprot   (us8_arprot  ),
    .us8_arready  (us8_arready ),
    .us8_arsize   (us8_arsize  ),
    .us8_arvalid  (us8_arvalid ),
    .us8_awaddr   (us8_awaddr  ),
    .us8_awburst  (us8_awburst ),
    .us8_awcache  (us8_awcache ),
    .us8_awid     (us8_awid    ),
    .us8_awlen    (us8_awlen   ),
    .us8_awlock   (us8_awlock  ),
    .us8_awprot   (us8_awprot  ),
    .us8_awready  (us8_awready ),
    .us8_awsize   (us8_awsize  ),
    .us8_awvalid  (us8_awvalid ),
    .us8_bid      (us8_bid     ),
    .us8_bready   (us8_bready  ),
    .us8_bresp    (us8_bresp   ),
    .us8_bvalid   (us8_bvalid  ),
    .us8_rdata    (us8_rdata   ),
    .us8_rid      (us8_rid     ),
    .us8_rlast    (us8_rlast   ),
    .us8_rready   (us8_rready  ),
    .us8_rresp    (us8_rresp   ),
    .us8_rvalid   (us8_rvalid  ),
    .us8_wdata    (us8_wdata   ),
    .us8_wlast    (us8_wlast   ),
    .us8_wready   (us8_wready  ),
    .us8_wstrb    (us8_wstrb   ),
    .us8_wvalid   (us8_wvalid  ),

    // ---- MST9 = AIACC_m6 ----
    .us9_araddr   (us9_araddr  ),
    .us9_arburst  (us9_arburst ),
    .us9_arcache  (us9_arcache ),
    .us9_arid     (us9_arid    ),
    .us9_arlen    (us9_arlen   ),
    .us9_arlock   (us9_arlock  ),
    .us9_arprot   (us9_arprot  ),
    .us9_arready  (us9_arready ),
    .us9_arsize   (us9_arsize  ),
    .us9_arvalid  (us9_arvalid ),
    .us9_awaddr   (us9_awaddr  ),
    .us9_awburst  (us9_awburst ),
    .us9_awcache  (us9_awcache ),
    .us9_awid     (us9_awid    ),
    .us9_awlen    (us9_awlen   ),
    .us9_awlock   (us9_awlock  ),
    .us9_awprot   (us9_awprot  ),
    .us9_awready  (us9_awready ),
    .us9_awsize   (us9_awsize  ),
    .us9_awvalid  (us9_awvalid ),
    .us9_bid      (us9_bid     ),
    .us9_bready   (us9_bready  ),
    .us9_bresp    (us9_bresp   ),
    .us9_bvalid   (us9_bvalid  ),
    .us9_rdata    (us9_rdata   ),
    .us9_rid      (us9_rid     ),
    .us9_rlast    (us9_rlast   ),
    .us9_rready   (us9_rready  ),
    .us9_rresp    (us9_rresp   ),
    .us9_rvalid   (us9_rvalid  ),
    .us9_wdata    (us9_wdata   ),
    .us9_wlast    (us9_wlast   ),
    .us9_wready   (us9_wready  ),
    .us9_wstrb    (us9_wstrb   ),
    .us9_wvalid   (us9_wvalid  ),

    // ---- MST10 = AIACC_m7 ----
    .us10_araddr  (us10_araddr ),
    .us10_arburst (us10_arburst),
    .us10_arcache (us10_arcache),
    .us10_arid    (us10_arid   ),
    .us10_arlen   (us10_arlen  ),
    .us10_arlock  (us10_arlock ),
    .us10_arprot  (us10_arprot ),
    .us10_arready (us10_arready),
    .us10_arsize  (us10_arsize ),
    .us10_arvalid (us10_arvalid),
    .us10_awaddr  (us10_awaddr ),
    .us10_awburst (us10_awburst),
    .us10_awcache (us10_awcache),
    .us10_awid    (us10_awid   ),
    .us10_awlen   (us10_awlen  ),
    .us10_awlock  (us10_awlock ),
    .us10_awprot  (us10_awprot ),
    .us10_awready (us10_awready),
    .us10_awsize  (us10_awsize ),
    .us10_awvalid (us10_awvalid),
    .us10_bid     (us10_bid    ),
    .us10_bready  (us10_bready ),
    .us10_bresp   (us10_bresp  ),
    .us10_bvalid  (us10_bvalid ),
    .us10_rdata   (us10_rdata  ),
    .us10_rid     (us10_rid    ),
    .us10_rlast   (us10_rlast  ),
    .us10_rready  (us10_rready ),
    .us10_rresp   (us10_rresp  ),
    .us10_rvalid  (us10_rvalid ),
    .us10_wdata   (us10_wdata  ),
    .us10_wlast   (us10_wlast  ),
    .us10_wready  (us10_wready ),
    .us10_wstrb   (us10_wstrb  ),
    .us10_wvalid  (us10_wvalid ),

    // ---- SLV1 = AIACC_AXIS（内部 ds1，不经 bmc_ds1 引出）----
    .ds1_araddr   (ds1_araddr  ),
    .ds1_arburst  (ds1_arburst ),
    .ds1_arcache  (ds1_arcache ),
    .ds1_arid     (ds1_arid    ),
    .ds1_arlen    (ds1_arlen   ),
    .ds1_arlock   (ds1_arlock  ),
    .ds1_arprot   (ds1_arprot  ),
    .ds1_arready  (ds1_arready ),
    .ds1_arsize   (ds1_arsize  ),
    .ds1_arvalid  (ds1_arvalid ),
    .ds1_awaddr   (ds1_awaddr  ),
    .ds1_awburst  (ds1_awburst ),
    .ds1_awcache  (ds1_awcache ),
    .ds1_awid     (ds1_awid    ),
    .ds1_awlen    (ds1_awlen   ),
    .ds1_awlock   (ds1_awlock  ),
    .ds1_awprot   (ds1_awprot  ),
    .ds1_awready  (ds1_awready ),
    .ds1_awsize   (ds1_awsize  ),
    .ds1_awvalid  (ds1_awvalid ),
    .ds1_bid      (ds1_bid     ),
    .ds1_bready   (ds1_bready  ),
    .ds1_bresp    (ds1_bresp   ),
    .ds1_bvalid   (ds1_bvalid  ),
    .ds1_rdata    (ds1_rdata   ),
    .ds1_rid      (ds1_rid     ),
    .ds1_rlast    (ds1_rlast   ),
    .ds1_rready   (ds1_rready  ),
    .ds1_rresp    (ds1_rresp   ),
    .ds1_rvalid   (ds1_rvalid  ),
    .ds1_wdata    (ds1_wdata   ),
    .ds1_wlast    (ds1_wlast   ),
    .ds1_wready   (ds1_wready  ),
    .ds1_wstrb    (ds1_wstrb   ),
    .ds1_wvalid   (ds1_wvalid  ),

    // ---- SLV2 = HBM_AXI4_0 ----
    .ds2_araddr   (bmc_ds2_araddr  ),
    .ds2_arburst  (bmc_ds2_arburst ),
    .ds2_arcache  (bmc_ds2_arcache ),
    .ds2_arid     (bmc_ds2_arid    ),
    .ds2_arlen    (bmc_ds2_arlen   ),
    .ds2_arlock   (bmc_ds2_arlock  ),
    .ds2_arprot   (bmc_ds2_arprot  ),
    .ds2_arready  (bmc_ds2_arready ),
    .ds2_arsize   (bmc_ds2_arsize  ),
    .ds2_arvalid  (bmc_ds2_arvalid ),
    .ds2_awaddr   (bmc_ds2_awaddr  ),
    .ds2_awburst  (bmc_ds2_awburst ),
    .ds2_awcache  (bmc_ds2_awcache ),
    .ds2_awid     (bmc_ds2_awid    ),
    .ds2_awlen    (bmc_ds2_awlen   ),
    .ds2_awlock   (bmc_ds2_awlock  ),
    .ds2_awprot   (bmc_ds2_awprot  ),
    .ds2_awready  (bmc_ds2_awready ),
    .ds2_awsize   (bmc_ds2_awsize  ),
    .ds2_awvalid  (bmc_ds2_awvalid ),
    .ds2_bid      (bmc_ds2_bid     ),
    .ds2_bready   (bmc_ds2_bready  ),
    .ds2_bresp    (bmc_ds2_bresp   ),
    .ds2_bvalid   (bmc_ds2_bvalid  ),
    .ds2_rdata    (bmc_ds2_rdata   ),
    .ds2_rid      (bmc_ds2_rid     ),
    .ds2_rlast    (bmc_ds2_rlast   ),
    .ds2_rready   (bmc_ds2_rready  ),
    .ds2_rresp    (bmc_ds2_rresp   ),
    .ds2_rvalid   (bmc_ds2_rvalid  ),
    .ds2_wdata    (bmc_ds2_wdata   ),
    .ds2_wlast    (bmc_ds2_wlast   ),
    .ds2_wready   (bmc_ds2_wready  ),
    .ds2_wstrb    (bmc_ds2_wstrb   ),
    .ds2_wvalid   (bmc_ds2_wvalid  ),

    // ---- SLV3 = HBM_AXI4_1 ----
    .ds3_araddr   (bmc_ds3_araddr  ),
    .ds3_arburst  (bmc_ds3_arburst ),
    .ds3_arcache  (bmc_ds3_arcache ),
    .ds3_arid     (bmc_ds3_arid    ),
    .ds3_arlen    (bmc_ds3_arlen   ),
    .ds3_arlock   (bmc_ds3_arlock  ),
    .ds3_arprot   (bmc_ds3_arprot  ),
    .ds3_arready  (bmc_ds3_arready ),
    .ds3_arsize   (bmc_ds3_arsize  ),
    .ds3_arvalid  (bmc_ds3_arvalid ),
    .ds3_awaddr   (bmc_ds3_awaddr  ),
    .ds3_awburst  (bmc_ds3_awburst ),
    .ds3_awcache  (bmc_ds3_awcache ),
    .ds3_awid     (bmc_ds3_awid    ),
    .ds3_awlen    (bmc_ds3_awlen   ),
    .ds3_awlock   (bmc_ds3_awlock  ),
    .ds3_awprot   (bmc_ds3_awprot  ),
    .ds3_awready  (bmc_ds3_awready ),
    .ds3_awsize   (bmc_ds3_awsize  ),
    .ds3_awvalid  (bmc_ds3_awvalid ),
    .ds3_bid      (bmc_ds3_bid     ),
    .ds3_bready   (bmc_ds3_bready  ),
    .ds3_bresp    (bmc_ds3_bresp   ),
    .ds3_bvalid   (bmc_ds3_bvalid  ),
    .ds3_rdata    (bmc_ds3_rdata   ),
    .ds3_rid      (bmc_ds3_rid     ),
    .ds3_rlast    (bmc_ds3_rlast   ),
    .ds3_rready   (bmc_ds3_rready  ),
    .ds3_rresp    (bmc_ds3_rresp   ),
    .ds3_rvalid   (bmc_ds3_rvalid  ),
    .ds3_wdata    (bmc_ds3_wdata   ),
    .ds3_wlast    (bmc_ds3_wlast   ),
    .ds3_wready   (bmc_ds3_wready  ),
    .ds3_wstrb    (bmc_ds3_wstrb   ),
    .ds3_wvalid   (bmc_ds3_wvalid  ),

    // ---- SLV4 = HBM_AXI4_2 ----
    .ds4_araddr   (bmc_ds4_araddr  ),
    .ds4_arburst  (bmc_ds4_arburst ),
    .ds4_arcache  (bmc_ds4_arcache ),
    .ds4_arid     (bmc_ds4_arid    ),
    .ds4_arlen    (bmc_ds4_arlen   ),
    .ds4_arlock   (bmc_ds4_arlock  ),
    .ds4_arprot   (bmc_ds4_arprot  ),
    .ds4_arready  (bmc_ds4_arready ),
    .ds4_arsize   (bmc_ds4_arsize  ),
    .ds4_arvalid  (bmc_ds4_arvalid ),
    .ds4_awaddr   (bmc_ds4_awaddr  ),
    .ds4_awburst  (bmc_ds4_awburst ),
    .ds4_awcache  (bmc_ds4_awcache ),
    .ds4_awid     (bmc_ds4_awid    ),
    .ds4_awlen    (bmc_ds4_awlen   ),
    .ds4_awlock   (bmc_ds4_awlock  ),
    .ds4_awprot   (bmc_ds4_awprot  ),
    .ds4_awready  (bmc_ds4_awready ),
    .ds4_awsize   (bmc_ds4_awsize  ),
    .ds4_awvalid  (bmc_ds4_awvalid ),
    .ds4_bid      (bmc_ds4_bid     ),
    .ds4_bready   (bmc_ds4_bready  ),
    .ds4_bresp    (bmc_ds4_bresp   ),
    .ds4_bvalid   (bmc_ds4_bvalid  ),
    .ds4_rdata    (bmc_ds4_rdata   ),
    .ds4_rid      (bmc_ds4_rid     ),
    .ds4_rlast    (bmc_ds4_rlast   ),
    .ds4_rready   (bmc_ds4_rready  ),
    .ds4_rresp    (bmc_ds4_rresp   ),
    .ds4_rvalid   (bmc_ds4_rvalid  ),
    .ds4_wdata    (bmc_ds4_wdata   ),
    .ds4_wlast    (bmc_ds4_wlast   ),
    .ds4_wready   (bmc_ds4_wready  ),
    .ds4_wstrb    (bmc_ds4_wstrb   ),
    .ds4_wvalid   (bmc_ds4_wvalid  ),

    // ---- SLV5 = HBM_AXI4_3 ----
    .ds5_araddr   (bmc_ds5_araddr  ),
    .ds5_arburst  (bmc_ds5_arburst ),
    .ds5_arcache  (bmc_ds5_arcache ),
    .ds5_arid     (bmc_ds5_arid    ),
    .ds5_arlen    (bmc_ds5_arlen   ),
    .ds5_arlock   (bmc_ds5_arlock  ),
    .ds5_arprot   (bmc_ds5_arprot  ),
    .ds5_arready  (bmc_ds5_arready ),
    .ds5_arsize   (bmc_ds5_arsize  ),
    .ds5_arvalid  (bmc_ds5_arvalid ),
    .ds5_awaddr   (bmc_ds5_awaddr  ),
    .ds5_awburst  (bmc_ds5_awburst ),
    .ds5_awcache  (bmc_ds5_awcache ),
    .ds5_awid     (bmc_ds5_awid    ),
    .ds5_awlen    (bmc_ds5_awlen   ),
    .ds5_awlock   (bmc_ds5_awlock  ),
    .ds5_awprot   (bmc_ds5_awprot  ),
    .ds5_awready  (bmc_ds5_awready ),
    .ds5_awsize   (bmc_ds5_awsize  ),
    .ds5_awvalid  (bmc_ds5_awvalid ),
    .ds5_bid      (bmc_ds5_bid     ),
    .ds5_bready   (bmc_ds5_bready  ),
    .ds5_bresp    (bmc_ds5_bresp   ),
    .ds5_bvalid   (bmc_ds5_bvalid  ),
    .ds5_rdata    (bmc_ds5_rdata   ),
    .ds5_rid      (bmc_ds5_rid     ),
    .ds5_rlast    (bmc_ds5_rlast   ),
    .ds5_rready   (bmc_ds5_rready  ),
    .ds5_rresp    (bmc_ds5_rresp   ),
    .ds5_rvalid   (bmc_ds5_rvalid  ),
    .ds5_wdata    (bmc_ds5_wdata   ),
    .ds5_wlast    (bmc_ds5_wlast   ),
    .ds5_wready   (bmc_ds5_wready  ),
    .ds5_wstrb    (bmc_ds5_wstrb   ),
    .ds5_wvalid   (bmc_ds5_wvalid  ),

    // ---- SLV6 = HBM_AXI4_4 ----
    .ds6_araddr   (bmc_ds6_araddr  ),
    .ds6_arburst  (bmc_ds6_arburst ),
    .ds6_arcache  (bmc_ds6_arcache ),
    .ds6_arid     (bmc_ds6_arid    ),
    .ds6_arlen    (bmc_ds6_arlen   ),
    .ds6_arlock   (bmc_ds6_arlock  ),
    .ds6_arprot   (bmc_ds6_arprot  ),
    .ds6_arready  (bmc_ds6_arready ),
    .ds6_arsize   (bmc_ds6_arsize  ),
    .ds6_arvalid  (bmc_ds6_arvalid ),
    .ds6_awaddr   (bmc_ds6_awaddr  ),
    .ds6_awburst  (bmc_ds6_awburst ),
    .ds6_awcache  (bmc_ds6_awcache ),
    .ds6_awid     (bmc_ds6_awid    ),
    .ds6_awlen    (bmc_ds6_awlen   ),
    .ds6_awlock   (bmc_ds6_awlock  ),
    .ds6_awprot   (bmc_ds6_awprot  ),
    .ds6_awready  (bmc_ds6_awready ),
    .ds6_awsize   (bmc_ds6_awsize  ),
    .ds6_awvalid  (bmc_ds6_awvalid ),
    .ds6_bid      (bmc_ds6_bid     ),
    .ds6_bready   (bmc_ds6_bready  ),
    .ds6_bresp    (bmc_ds6_bresp   ),
    .ds6_bvalid   (bmc_ds6_bvalid  ),
    .ds6_rdata    (bmc_ds6_rdata   ),
    .ds6_rid      (bmc_ds6_rid     ),
    .ds6_rlast    (bmc_ds6_rlast   ),
    .ds6_rready   (bmc_ds6_rready  ),
    .ds6_rresp    (bmc_ds6_rresp   ),
    .ds6_rvalid   (bmc_ds6_rvalid  ),
    .ds6_wdata    (bmc_ds6_wdata   ),
    .ds6_wlast    (bmc_ds6_wlast   ),
    .ds6_wready   (bmc_ds6_wready  ),
    .ds6_wstrb    (bmc_ds6_wstrb   ),
    .ds6_wvalid   (bmc_ds6_wvalid  ),

    // ---- SLV7 = HBM_AXI4_5 ----
    .ds7_araddr   (bmc_ds7_araddr  ),
    .ds7_arburst  (bmc_ds7_arburst ),
    .ds7_arcache  (bmc_ds7_arcache ),
    .ds7_arid     (bmc_ds7_arid    ),
    .ds7_arlen    (bmc_ds7_arlen   ),
    .ds7_arlock   (bmc_ds7_arlock  ),
    .ds7_arprot   (bmc_ds7_arprot  ),
    .ds7_arready  (bmc_ds7_arready ),
    .ds7_arsize   (bmc_ds7_arsize  ),
    .ds7_arvalid  (bmc_ds7_arvalid ),
    .ds7_awaddr   (bmc_ds7_awaddr  ),
    .ds7_awburst  (bmc_ds7_awburst ),
    .ds7_awcache  (bmc_ds7_awcache ),
    .ds7_awid     (bmc_ds7_awid    ),
    .ds7_awlen    (bmc_ds7_awlen   ),
    .ds7_awlock   (bmc_ds7_awlock  ),
    .ds7_awprot   (bmc_ds7_awprot  ),
    .ds7_awready  (bmc_ds7_awready ),
    .ds7_awsize   (bmc_ds7_awsize  ),
    .ds7_awvalid  (bmc_ds7_awvalid ),
    .ds7_bid      (bmc_ds7_bid     ),
    .ds7_bready   (bmc_ds7_bready  ),
    .ds7_bresp    (bmc_ds7_bresp   ),
    .ds7_bvalid   (bmc_ds7_bvalid  ),
    .ds7_rdata    (bmc_ds7_rdata   ),
    .ds7_rid      (bmc_ds7_rid     ),
    .ds7_rlast    (bmc_ds7_rlast   ),
    .ds7_rready   (bmc_ds7_rready  ),
    .ds7_rresp    (bmc_ds7_rresp   ),
    .ds7_rvalid   (bmc_ds7_rvalid  ),
    .ds7_wdata    (bmc_ds7_wdata   ),
    .ds7_wlast    (bmc_ds7_wlast   ),
    .ds7_wready   (bmc_ds7_wready  ),
    .ds7_wstrb    (bmc_ds7_wstrb   ),
    .ds7_wvalid   (bmc_ds7_wvalid  ),

    // ---- SLV8 = HBM_AXI4_6 ----
    .ds8_araddr   (bmc_ds8_araddr  ),
    .ds8_arburst  (bmc_ds8_arburst ),
    .ds8_arcache  (bmc_ds8_arcache ),
    .ds8_arid     (bmc_ds8_arid    ),
    .ds8_arlen    (bmc_ds8_arlen   ),
    .ds8_arlock   (bmc_ds8_arlock  ),
    .ds8_arprot   (bmc_ds8_arprot  ),
    .ds8_arready  (bmc_ds8_arready ),
    .ds8_arsize   (bmc_ds8_arsize  ),
    .ds8_arvalid  (bmc_ds8_arvalid ),
    .ds8_awaddr   (bmc_ds8_awaddr  ),
    .ds8_awburst  (bmc_ds8_awburst ),
    .ds8_awcache  (bmc_ds8_awcache ),
    .ds8_awid     (bmc_ds8_awid    ),
    .ds8_awlen    (bmc_ds8_awlen   ),
    .ds8_awlock   (bmc_ds8_awlock  ),
    .ds8_awprot   (bmc_ds8_awprot  ),
    .ds8_awready  (bmc_ds8_awready ),
    .ds8_awsize   (bmc_ds8_awsize  ),
    .ds8_awvalid  (bmc_ds8_awvalid ),
    .ds8_bid      (bmc_ds8_bid     ),
    .ds8_bready   (bmc_ds8_bready  ),
    .ds8_bresp    (bmc_ds8_bresp   ),
    .ds8_bvalid   (bmc_ds8_bvalid  ),
    .ds8_rdata    (bmc_ds8_rdata   ),
    .ds8_rid      (bmc_ds8_rid     ),
    .ds8_rlast    (bmc_ds8_rlast   ),
    .ds8_rready   (bmc_ds8_rready  ),
    .ds8_rresp    (bmc_ds8_rresp   ),
    .ds8_rvalid   (bmc_ds8_rvalid  ),
    .ds8_wdata    (bmc_ds8_wdata   ),
    .ds8_wlast    (bmc_ds8_wlast   ),
    .ds8_wready   (bmc_ds8_wready  ),
    .ds8_wstrb    (bmc_ds8_wstrb   ),
    .ds8_wvalid   (bmc_ds8_wvalid  ),

    // ---- SLV9 = HBM_AXI4_7 ----
    .ds9_araddr   (bmc_ds9_araddr  ),
    .ds9_arburst  (bmc_ds9_arburst ),
    .ds9_arcache  (bmc_ds9_arcache ),
    .ds9_arid     (bmc_ds9_arid    ),
    .ds9_arlen    (bmc_ds9_arlen   ),
    .ds9_arlock   (bmc_ds9_arlock  ),
    .ds9_arprot   (bmc_ds9_arprot  ),
    .ds9_arready  (bmc_ds9_arready ),
    .ds9_arsize   (bmc_ds9_arsize  ),
    .ds9_arvalid  (bmc_ds9_arvalid ),
    .ds9_awaddr   (bmc_ds9_awaddr  ),
    .ds9_awburst  (bmc_ds9_awburst ),
    .ds9_awcache  (bmc_ds9_awcache ),
    .ds9_awid     (bmc_ds9_awid    ),
    .ds9_awlen    (bmc_ds9_awlen   ),
    .ds9_awlock   (bmc_ds9_awlock  ),
    .ds9_awprot   (bmc_ds9_awprot  ),
    .ds9_awready  (bmc_ds9_awready ),
    .ds9_awsize   (bmc_ds9_awsize  ),
    .ds9_awvalid  (bmc_ds9_awvalid ),
    .ds9_bid      (bmc_ds9_bid     ),
    .ds9_bready   (bmc_ds9_bready  ),
    .ds9_bresp    (bmc_ds9_bresp   ),
    .ds9_bvalid   (bmc_ds9_bvalid  ),
    .ds9_rdata    (bmc_ds9_rdata   ),
    .ds9_rid      (bmc_ds9_rid     ),
    .ds9_rlast    (bmc_ds9_rlast   ),
    .ds9_rready   (bmc_ds9_rready  ),
    .ds9_rresp    (bmc_ds9_rresp   ),
    .ds9_rvalid   (bmc_ds9_rvalid  ),
    .ds9_wdata    (bmc_ds9_wdata   ),
    .ds9_wlast    (bmc_ds9_wlast   ),
    .ds9_wready   (bmc_ds9_wready  ),
    .ds9_wstrb    (bmc_ds9_wstrb   ),
    .ds9_wvalid   (bmc_ds9_wvalid  ),

    // ---- Clock & Reset (active low) ----
    .aclk         (clk    ),
    .aresetn      (rst_n )
    );

    // ==========================================================================
    // SMI Sub-system (Instruction Frontend)
    // ==========================================================================
    smi_top #(
        .DATA_WIDTH(DATA_WIDTH),
        .PARAM_SMC_NUM(NUM_SMC)
    ) u_smi_top (
        .clk                 (clk),
        .rst_n               (rst_n),
        
        // AXI Interface
        .s_axi_awid          (s_axi_awid),
        .s_axi_awaddr        (s_axi_awaddr),
        .s_axi_awlen         (s_axi_awlen),
        .s_axi_awsize        (s_axi_awsize),
        .s_axi_awburst       (s_axi_awburst),
        .s_axi_awvalid       (s_axi_awvalid),
        .s_axi_awready       (s_axi_awready),
        .s_axi_wdata         (s_axi_wdata),
        .s_axi_wstrb         (s_axi_wstrb),
        .s_axi_wvalid        (s_axi_wvalid),
        .s_axi_wlast         (s_axi_wlast),
        .s_axi_wready        (s_axi_wready),
        .s_axi_bid           (s_axi_bid),
        .s_axi_bresp         (s_axi_bresp),
        .s_axi_bvalid        (s_axi_bvalid),
        .s_axi_bready        (s_axi_bready),
        .s_axi_arid          (s_axi_arid),
        .s_axi_araddr        (s_axi_araddr),
        .s_axi_arlen         (s_axi_arlen),
        .s_axi_arsize        (s_axi_arsize),
        .s_axi_arburst       (s_axi_arburst),
        .s_axi_arvalid       (s_axi_arvalid),
        .s_axi_arready       (s_axi_arready),
        .s_axi_rid           (s_axi_rid),
        .s_axi_rdata         (s_axi_rdata),
        .s_axi_rresp         (s_axi_rresp),
        .s_axi_rlast         (s_axi_rlast),
        .s_axi_rvalid        (s_axi_rvalid),
        .s_axi_rready        (s_axi_rready),

        // CRD Feedbacks from Core
        .i_crd_shiftdn       (crd_shiftdn_chain[0]),
        
        .i_crd_stb           ({1'b0,crd_stb_chain[0]}),
        .i_crd_stbaxi        (crd_stbaxi_chain[0]),
        .i_crd_ldb           ({1'b0,crd_ldb_chain[0]}),
        .i_crd_ldbaxi        (crd_ldbaxi_chain[0]),
        .i_crd_ds            ({1'b0,crd_ds_chain[0]}),

        // CRU Upstream to Core
        .o_cru_intadd        (cru_intadd),
        .o_cru_fp16mul       (cru_fp16mul),
        .o_cru_fp16mul_s0123 (cru_fp16mul_s0123),
        .o_cru_fp16mul_s4567 (cru_fp16mul_s4567),
        .o_cru_fp32addtree5to1(cru_fp32addtree5to1),
        .o_cru_fp32addtree8to1(cru_fp32addtree8to1),
        .o_cru_fpadd         (cru_fpadd),
        .o_cru_fpmul         (cru_fpmul),
        .o_cru_fptoint       (cru_fptoint),
        .o_cru_fptofp        (cru_fptofp),
        .o_cru_inttoint      (cru_inttoint),
        .o_cru_inttofp       (cru_inttofp),
        .o_cru_logic         (cru_logic),
        .o_cru_int8tofp16    (cru_int8tofp16),
        .o_cru_shiftup       (cru_shiftup),
        .o_cru_shiftdn       (cru_shiftdn),
        .o_cru_rtovr         (cru_rtovr),
        .o_cru_urrd0         (cru_urrd0),
        .o_cru_urrd1         (cru_urrd1),
        .o_cru_urrd2         (cru_urrd2),
        .o_cru_urrd3         (cru_urrd3),
        .o_cru_urwr0         (cru_urwr0),
        .o_cru_urwr1         (cru_urwr1),
        .o_cru_urwr2         (cru_urwr2),
        .o_cru_urwr3         (cru_urwr3),
        .o_cru_stb           (cru_stb),
        .o_cru_stb_axi       (cru_stb_axi),
        .o_cru_ldb           (cru_ldb),
        .o_cru_ldb_axi       (cru_ldb_axi),
        .o_cru_vin0          (cru_vin0),
        .o_cru_vin1          (cru_vin1),
        .o_cru_vout0         (cru_vout0),
        .o_cru_ds            (cru_ds),

        // Status
        .o_cfg_rst           (o_cfg_rst),
        .o_intr              (o_intr),
        .o_debug_iq_vld      (o_debug_iq_vld)
    );

    assign cru_ur = {cru_urrd3, cru_urrd2, cru_urrd1, cru_urrd0,
                     cru_urwr3, cru_urwr2, cru_urwr1, cru_urwr0};

    // ===========================================================================
    // 2026-10-31 wrfix 配置骰子修复：SMC 数据面复位并入 host cfg_rst。
    // 原 u_smc/u_smc_more 接裸 rst_n，host 的 cfg_rst 软复位（smi_top 内
    // 已拉伸为 16 拍电平，经 o_cfg_rst 引出）只覆盖 SMI 控制面，引擎 64B
    // 缓冲/指针/FSM 跨 case 残留 → 配置骰子态一旦形成永久锁定。
    // 现在每次发射前的 cfg_rst 都会清空整个 SMC 数据面。
    // 注意：cfg_rst 不得回接 smi_axi_wrapper/DW_axi_gs（CSR 写通路自挂）。
    // ===========================================================================
    wire smc_rst_n = rst_n & ~o_cfg_rst;

    // ---- 2026-10-31 v8 BAD-A 二分探针：顶层复位状态 + BMC ds1(AIACC 主口聚合)写通道 ----
    // ds1 = atcbmc300 上 8 个 AIACC m 口汇聚后通向 HBM 的口；若 ds1 有事务而 BMC 上游
    // us3-10 无，则死在 BMC 内部仲裁；若全零则死在上游。
    (* mark_debug = "true", keep = "true" *) wire        dbg_top_smc_rst_n;   // 1=SMC 已出复位
    (* mark_debug = "true", keep = "true" *) wire        dbg_top_ds1_awvalid;
    (* mark_debug = "true", keep = "true" *) wire [15:0] dbg_top_ds1_awaddr;  // 低16位足够辨 0x2000/0x10000000
    (* mark_debug = "true", keep = "true" *) wire        dbg_top_ds1_wvalid;
    (* mark_debug = "true", keep = "true" *) wire        dbg_top_ds1_bvalid;

    assign dbg_top_smc_rst_n   = smc_rst_n;
    assign dbg_top_ds1_awvalid = ds1_awvalid;
    assign dbg_top_ds1_awaddr  = ds1_awaddr[15:0];
    assign dbg_top_ds1_wvalid  = ds1_wvalid;
    assign dbg_top_ds1_bvalid  = ds1_bvalid;

    // ===========================================================================
    // SMC Sub-system (data_engine/SMC.v)
    // SMC0 instance name remains u_smc for compatibility with existing TB/data_list paths.
    // ===========================================================================
    SMC_ALL #(
        .SMC_ID              (0),
        .IEEE_754            (IEEE_754),
        .AXI_ID_WIDTH        (AXI_ID_WIDTH)
    ) u_smc (
        .clk                            (clk),
        .rst_n                          (smc_rst_n),
        .i_rounding_mode                (0),
`ifdef USE_XILINX_UR_BRAM
        .BRAM_PORTA_addr                (15'd0),
        .BRAM_PORTA_din                 (128'd0),
        .BRAM_PORTA_dout                (),
        .BRAM_PORTA_en                  (1'b0),
        .BRAM_PORTA_we                  (16'd0),
`endif
        .cru_intadd          		    (cru_intadd),
        .cru_fp16mul                    (cru_fp16mul),
        .cru_fp16mul_s0123              (cru_fp16mul_s0123),
        .cru_fp16mul_s4567              (cru_fp16mul_s4567),
        .cru_fp32addtree5to1            (cru_fp32addtree5to1),
        .cru_fp32addtree8to1            (cru_fp32addtree8to1),
        .cru_fpadd                      (cru_fpadd),
        .cru_fpmul                      (cru_fpmul),
        .cru_fptoint                    (cru_fptoint),
        .cru_fptofp                     (cru_fptofp),
        .cru_inttoint                   (cru_inttoint),
        .cru_inttofp                    (cru_inttofp),
        .cru_logic                      (cru_logic),
        .cru_int8tofp16                 (cru_int8tofp16),
        .cru_shiftup                    (cru_shiftup),
        .cru_rtovr                      (cru_rtovr),
        .cru_ur                         (cru_ur),
        .cru_vin0                       (cru_vin0),
        .cru_vin1                       (cru_vin1),
        .cru_vout0                      (cru_vout0),
        .cru_shiftdn                    (cru_shiftdn),
        .crd_shiftdn       			    (crd_shiftdn_chain[1]),         
        .cru_shiftdn_o                  (cru_shiftdn_o_bank[0]),
        .crd_shiftdn_out                (crd_shiftdn_chain[0]),
        .cru_fpadd_o                    (cru_fpadd_o_bank[0]),
        .cru_fpmul_o                    (cru_fpmul_o_bank[0]),
        .cru_fp16mul_o                  (cru_fp16mul_o_bank[0]),
        .cru_fp16mul_s0123_o            (cru_fp16mul_s0123_o_bank[0]),
        .cru_fp16mul_s4567_o            (cru_fp16mul_s4567_o_bank[0]),
        .cru_fp32addtree5to1_o          (cru_fp32addtree5to1_o_bank[0]),
        .cru_fp32addtree8to1_o          (cru_fp32addtree8to1_o_bank[0]),
        .cru_fptoint_o                  (cru_fptoint_o_bank[0]),
        .cru_fptofp_o                   (cru_fptofp_o_bank[0]),
        .cru_int8tofp16_o               (cru_int8tofp16_o_bank[0]),
        .cru_inttoint_o                 (cru_inttoint_o_bank[0]),
        .cru_inttofp_o                  (cru_inttofp_o_bank[0]),
        .cru_logic_o                    (cru_logic_o_bank[0]),
        .cru_intadd_o                   (cru_intadd_o_bank[0]),
        .cru_shiftup_o                  (cru_shiftup_o_bank[0]),
        .cru_rtovr_o                    (cru_rtovr_o_bank[0]),
        .cru_ur_o                       (cru_ur_o_bank[0]),
        .cru_vin0_o                     (cru_vin0_o_bank[0]),
        .cru_vin1_o                     (cru_vin1_o_bank[0]),
        .cru_vout0_o                    (cru_vout0_o_bank[0]),

        .ds_crd_ds                      (crd_ds_chain[1]),
        .ds_cru_ds                      (cru_ds),
        .ds_crd_ds_o                    (crd_ds_chain[0]),
        .ds_cru_ds_o                    (de_ds_cru_ds_o_bank[0]),
        .ldb_arready                    (de_ldb_arready[0]),
        .ldb_rdata                      (de_ldb_rdata[0*DATA_WIDTH +: DATA_WIDTH]),
        .ldb_rid                        (de_ldb_rid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
        .ldb_rlast                      (de_ldb_rlast[0]),
        .ldb_rresp                      (de_ldb_rresp[0*2 +: 2]),
        .ldb_rvalid                     (de_ldb_rvalid[0]),
        .ldb_araddr                     (de_ldb_araddr[0*ADDR_WIDTH +: ADDR_WIDTH]),
        .ldb_arburst                    (de_ldb_arburst[0*2 +: 2]),
        .ldb_arcache                    (de_ldb_arcache[0*4 +: 4]),
        .ldb_arid                       (de_ldb_arid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
        .ldb_arlen                      (de_ldb_arlen[0*4 +: 4]),
        .ldb_arlock                     (de_ldb_arlock[0*1 +: 1]),
        .ldb_arprot                     (de_ldb_arprot[0*3 +: 3]),
        .ldb_arsize                     (de_ldb_arsize[0*3 +: 3]),
        .ldb_arvalid                    (de_ldb_arvalid[0]),
        .ldb_rready                     (de_ldb_rready[0]),
        .ldb_axism_m_tdest              (de_ldb_axism_m_tdest),
        .ldb_axism_m_tuser              (de_ldb_axism_m_tuser),
        .ldb_crd_ldb_i                  (crd_ldb_chain[1]),
        .ldb_crd_ldbaxi_i               (crd_ldbaxi_chain[1]),
        .ldb_crd_ldb_o                  (crd_ldb_chain[0]),
        .ldb_crd_ldbaxi_o               (crd_ldbaxi_chain[0]),
        .ldb_cru_ldb_i                  (cru_ldb),
        .ldb_cru_ldbaxi_i               (cru_ldb_axi),
        .ldb_cru_ldb_o                  (de_ldb_cru_ldb_o_bank[0]),
        .ldb_cru_ldbaxi_o               (de_ldb_cru_ldbaxi_o_bank[0]),
        .stb_awready                    (de_stb_awready[0]),
        .stb_bid                        (de_stb_bid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
        .stb_bresp                      (de_stb_bresp[0*2 +: 2]),
        .stb_bvalid                     (de_stb_bvalid[0]),
        .stb_wready                     (de_stb_wready[0]),
        .stb_awaddr                     (de_stb_awaddr[0*ADDR_WIDTH +: ADDR_WIDTH]),
        .stb_awburst                    (de_stb_awburst[0*2 +: 2]),
        .stb_awcache                    (de_stb_awcache[0*4 +: 4]),
        .stb_awid                       (de_stb_awid[0*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
        .stb_awlen                      (de_stb_awlen[0*4 +: 4]),
        .stb_awlock                     (de_stb_awlock[0*1 +: 1]),
        .stb_awprot                     (de_stb_awprot[0*3 +: 3]),
        .stb_awsize                     (de_stb_awsize[0*3 +: 3]),
        .stb_awvalid                    (de_stb_awvalid[0]),
        .stb_bready                     (de_stb_bready[0]),
        .stb_wdata                      (de_stb_wdata[0*DATA_WIDTH +: DATA_WIDTH]),
        .stb_wlast                      (de_stb_wlast[0]),
        .stb_wstrb                      (de_stb_wstrb[0*(DATA_WIDTH/8) +: (DATA_WIDTH/8)]),
        .stb_wvalid                     (de_stb_wvalid[0]),
        .stb_axism_m_tdest              (de_stb_axism_m_tdest),
        .stb_axism_m_tuser              (de_stb_axism_m_tuser),
        .stb_crd_stb_i                  (crd_stb_chain[1]),
        .stb_crd_stbaxi_i               (crd_stbaxi_chain[1]),
        .stb_crd_stb_o                  (crd_stb_chain[0]),
        .stb_crd_stbaxi_o               (crd_stbaxi_chain[0]),
        .stb_cru_stb_i                  (cru_stb),
        .stb_cru_stbaxi_i               (cru_stb_axi),
        .stb_cru_stb_o                  (de_stb_cru_stb_o_bank[0]),
        .stb_cru_stbaxi_o               (de_stb_cru_stbaxi_o_bank[0])
    );

    genvar gi_smc;
    generate
        if (NUM_SMC > 1) begin : gen_smc_extra
            for (gi_smc = 1; gi_smc < NUM_SMC; gi_smc = gi_smc + 1) begin : smc_more
                SMC_ALL #(
                    .SMC_ID              (gi_smc),
                    .IEEE_754            (IEEE_754),
                    .AXI_ID_WIDTH        (AXI_ID_WIDTH)
                ) u_smc_more (
                    .clk                            (clk),
                    .rst_n                          (smc_rst_n),
                    .i_rounding_mode                (0),
`ifdef USE_XILINX_UR_BRAM
                    .BRAM_PORTA_addr                (15'd0),
                    .BRAM_PORTA_din                 (128'd0),
                    .BRAM_PORTA_dout                (),
                    .BRAM_PORTA_en                  (1'b0),
                    .BRAM_PORTA_we                  (16'd0),
`endif
                    .cru_intadd                     (cru_intadd_o_bank[gi_smc - 1]),
                    .cru_fp16mul                    (cru_fp16mul_o_bank[gi_smc - 1]),
                    .cru_fp16mul_s0123              (cru_fp16mul_s0123_o_bank[gi_smc - 1]),
                    .cru_fp16mul_s4567              (cru_fp16mul_s4567_o_bank[gi_smc - 1]),
                    .cru_fp32addtree5to1            (cru_fp32addtree5to1_o_bank[gi_smc - 1]),
                    .cru_fp32addtree8to1            (cru_fp32addtree8to1_o_bank[gi_smc - 1]),
                    .cru_fpadd                      (cru_fpadd_o_bank[gi_smc - 1]),
                    .cru_fpmul                      (cru_fpmul_o_bank[gi_smc - 1]),
                    .cru_fptoint                    (cru_fptoint_o_bank[gi_smc - 1]),
                    .cru_fptofp                     (cru_fptofp_o_bank[gi_smc - 1]),
                    .cru_inttoint                   (cru_inttoint_o_bank[gi_smc - 1]),
                    .cru_inttofp                    (cru_inttofp_o_bank[gi_smc - 1]),
                    .cru_logic                      (cru_logic_o_bank[gi_smc - 1]),
                    .cru_int8tofp16                 (cru_int8tofp16_o_bank[gi_smc - 1]),
                    .cru_shiftup                    (cru_shiftup_o_bank[gi_smc - 1]),
                    .cru_rtovr                      (cru_rtovr_o_bank[gi_smc - 1]),
                    .cru_ur                         (cru_ur_o_bank[gi_smc - 1]),
                    .cru_vin0                       (cru_vin0_o_bank[gi_smc - 1]),
                    .cru_vin1                       (cru_vin1_o_bank[gi_smc - 1]),
                    .cru_vout0                      (cru_vout0_o_bank[gi_smc - 1]),
                    .cru_shiftdn                    (cru_shiftdn_o_bank[gi_smc - 1]),
                    .crd_shiftdn                    (crd_shiftdn_chain[gi_smc + 1]),
                    .cru_shiftdn_o                  (cru_shiftdn_o_bank[gi_smc]),
                    .crd_shiftdn_out                (crd_shiftdn_chain[gi_smc]),
                    .cru_fpadd_o                    (cru_fpadd_o_bank[gi_smc]),
                    .cru_fpmul_o                    (cru_fpmul_o_bank[gi_smc]),
                    .cru_fp16mul_o                  (cru_fp16mul_o_bank[gi_smc]),
                    .cru_fp16mul_s0123_o            (cru_fp16mul_s0123_o_bank[gi_smc]),
                    .cru_fp16mul_s4567_o            (cru_fp16mul_s4567_o_bank[gi_smc]),
                    .cru_fp32addtree5to1_o          (cru_fp32addtree5to1_o_bank[gi_smc]),
                    .cru_fp32addtree8to1_o          (cru_fp32addtree8to1_o_bank[gi_smc]),
                    .cru_fptoint_o                  (cru_fptoint_o_bank[gi_smc]),
                    .cru_fptofp_o                   (cru_fptofp_o_bank[gi_smc]),
                    .cru_int8tofp16_o               (cru_int8tofp16_o_bank[gi_smc]),
                    .cru_inttoint_o                 (cru_inttoint_o_bank[gi_smc]),
                    .cru_inttofp_o                  (cru_inttofp_o_bank[gi_smc]),
                    .cru_logic_o                    (cru_logic_o_bank[gi_smc]),
                    .cru_intadd_o                   (cru_intadd_o_bank[gi_smc]),
                    .cru_shiftup_o                  (cru_shiftup_o_bank[gi_smc]),
                    .cru_rtovr_o                    (cru_rtovr_o_bank[gi_smc]),
                    .cru_ur_o                       (cru_ur_o_bank[gi_smc]),
                    .cru_vin0_o                     (cru_vin0_o_bank[gi_smc]),
                    .cru_vin1_o                     (cru_vin1_o_bank[gi_smc]),
                    .cru_vout0_o                    (cru_vout0_o_bank[gi_smc]),

                    .ds_crd_ds                      (crd_ds_chain[gi_smc + 1]),
                    .ds_cru_ds                      (de_ds_cru_ds_o_bank[gi_smc - 1]),
                    .ds_crd_ds_o                    (crd_ds_chain[gi_smc]),
                    .ds_cru_ds_o                    (de_ds_cru_ds_o_bank[gi_smc]),
                    .ldb_arready                    (de_ldb_arready[gi_smc]),
                    .ldb_rdata                      (de_ldb_rdata[gi_smc*DATA_WIDTH +: DATA_WIDTH]),
                    .ldb_rid                        (de_ldb_rid[gi_smc*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
                    .ldb_rlast                      (de_ldb_rlast[gi_smc]),
                    .ldb_rresp                      (de_ldb_rresp[gi_smc*2 +: 2]),
                    .ldb_rvalid                     (de_ldb_rvalid[gi_smc]),
                    .ldb_araddr                     (de_ldb_araddr[gi_smc*ADDR_WIDTH +: ADDR_WIDTH]),
                    .ldb_arburst                    (de_ldb_arburst[gi_smc*2 +: 2]),
                    .ldb_arcache                    (de_ldb_arcache[gi_smc*4 +: 4]),
                    .ldb_arid                       (de_ldb_arid[gi_smc*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
                    .ldb_arlen                      (de_ldb_arlen[gi_smc*4 +: 4]),
                    .ldb_arlock                     (de_ldb_arlock[gi_smc*1 +: 1]),
                    .ldb_arprot                     (de_ldb_arprot[gi_smc*3 +: 3]),
                    .ldb_arsize                     (de_ldb_arsize[gi_smc*3 +: 3]),
                    .ldb_arvalid                    (de_ldb_arvalid[gi_smc]),
                    .ldb_rready                     (de_ldb_rready[gi_smc]),
                    .ldb_crd_ldb_i                  (crd_ldb_chain[gi_smc + 1]),
                    .ldb_crd_ldbaxi_i               (crd_ldbaxi_chain[gi_smc + 1]),
                    .ldb_crd_ldb_o                  (crd_ldb_chain[gi_smc]),
                    .ldb_crd_ldbaxi_o               (crd_ldbaxi_chain[gi_smc]),
                    .ldb_cru_ldb_i                  (de_ldb_cru_ldb_o_bank[gi_smc - 1]),
                    .ldb_cru_ldbaxi_i               (de_ldb_cru_ldbaxi_o_bank[gi_smc - 1]),
                    .ldb_cru_ldb_o                  (de_ldb_cru_ldb_o_bank[gi_smc]),
                    .ldb_cru_ldbaxi_o               (de_ldb_cru_ldbaxi_o_bank[gi_smc]),
                    .stb_awready                    (de_stb_awready[gi_smc]),
                    .stb_bid                        (de_stb_bid[gi_smc*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
                    .stb_bresp                      (de_stb_bresp[gi_smc*2 +: 2]),
                    .stb_bvalid                     (de_stb_bvalid[gi_smc]),
                    .stb_wready                     (de_stb_wready[gi_smc]),
                    .stb_awaddr                     (de_stb_awaddr[gi_smc*ADDR_WIDTH +: ADDR_WIDTH]),
                    .stb_awburst                    (de_stb_awburst[gi_smc*2 +: 2]),
                    .stb_awcache                    (de_stb_awcache[gi_smc*4 +: 4]),
                    .stb_awid                       (de_stb_awid[gi_smc*AXI_ID_WIDTH +: AXI_ID_WIDTH]),
                    .stb_awlen                      (de_stb_awlen[gi_smc*4 +: 4]),
                    .stb_awlock                     (de_stb_awlock[gi_smc*1 +: 1]),
                    .stb_awprot                     (de_stb_awprot[gi_smc*3 +: 3]),
                    .stb_awsize                     (de_stb_awsize[gi_smc*3 +: 3]),
                    .stb_awvalid                    (de_stb_awvalid[gi_smc]),
                    .stb_bready                     (de_stb_bready[gi_smc]),
                    .stb_wdata                      (de_stb_wdata[gi_smc*DATA_WIDTH +: DATA_WIDTH]),
                    .stb_wlast                      (de_stb_wlast[gi_smc]),
                    .stb_wstrb                      (de_stb_wstrb[gi_smc*(DATA_WIDTH/8) +: (DATA_WIDTH/8)]),
                    .stb_wvalid                     (de_stb_wvalid[gi_smc]),
                    .stb_crd_stb_i                  (crd_stb_chain[gi_smc + 1]),
                    .stb_crd_stbaxi_i               (crd_stbaxi_chain[gi_smc + 1]),
                    .stb_crd_stb_o                  (crd_stb_chain[gi_smc]),
                    .stb_crd_stbaxi_o               (crd_stbaxi_chain[gi_smc]),
                    .stb_cru_stb_i                  (de_stb_cru_stb_o_bank[gi_smc - 1]),
                    .stb_cru_stbaxi_i               (de_stb_cru_stbaxi_o_bank[gi_smc - 1]),
                    .stb_cru_stb_o                  (de_stb_cru_stb_o_bank[gi_smc]),
                    .stb_cru_stbaxi_o               (de_stb_cru_stbaxi_o_bank[gi_smc])
                );
            end
        end
    endgenerate

    // assign cru_fpadd_o           = cru_fpadd_o_bank[NUM_SMC-1];
    // assign cru_fpmul_o           = cru_fpmul_o_bank[NUM_SMC-1];
    // assign cru_fp16mul_o         = cru_fp16mul_o_bank[NUM_SMC-1];
    // assign cru_fp16mul_s0123_o   = cru_fp16mul_s0123_o_bank[NUM_SMC-1][1:0];
    // assign cru_fp16mul_s4567_o   = cru_fp16mul_s4567_o_bank[NUM_SMC-1][3:0];
    // assign cru_fp32addtree5to1_o = cru_fp32addtree5to1_o_bank[NUM_SMC-1];
    // assign cru_fp32addtree8to1_o = cru_fp32addtree8to1_o_bank[NUM_SMC-1];
    // assign cru_fptoint_o         = cru_fptoint_o_bank[NUM_SMC-1];
    // assign cru_fptofp_o          = cru_fptofp_o_bank[NUM_SMC-1];
    // assign cru_int8tofp16_o      = cru_int8tofp16_o_bank[NUM_SMC-1];
    // assign cru_inttoint_o        = cru_inttoint_o_bank[NUM_SMC-1];
    // assign cru_inttofp_o         = cru_inttofp_o_bank[NUM_SMC-1];
    // assign cru_logic_o           = cru_logic_o_bank[NUM_SMC-1];
    // assign cru_intadd_o          = cru_intadd_o_bank[NUM_SMC-1];
    // assign cru_shiftup_o         = cru_shiftup_o_bank[NUM_SMC-1];
    // assign cru_rtovr_o           = cru_rtovr_o_bank[NUM_SMC-1];
    // assign cru_ur_o              = cru_ur_o_bank[NUM_SMC-1];
    // assign cru_vin0_o            = cru_vin0_o_bank[NUM_SMC-1];
    // assign cru_vin1_o            = cru_vin1_o_bank[NUM_SMC-1];
    // assign cru_vout0_o           = cru_vout0_o_bank[NUM_SMC-1];
    // assign crd_shiftdn_out      = crd_shiftdn_chain[0];

    // Concatenate Banked UR ports into unified SMC CRU bus
    // Mapping: WR0-3 (33 bits each) -> RD0-3 (17 bits each)
    // Total used: 132 + 68 = 200 bits. Padding upper 12 bits to reach 212.

endmodule
