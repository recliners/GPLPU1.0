/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
**                                      **                                  **
** File name:  SMC.sv                     **             AIACC Team          **
** Designer :  AIACC RTL Generator      **  NPU Design Division            **
**                                      **                                  **
******************************************************************************
******************************************************************************
**                                                                          **
** Module Description:                                                      **
**                                                                          **
** SMC (Stream Multiprocessor Compute Unit) Top Module                    **
**                                                                          **
** This module integrates all compute units in the SMC:                    **
**   - fp16mul: FP16 multiplication unit                                  **
**   - fp32addtree5to1: FP32 5-to-1 adder tree                            **
**   - fp32addtree8to1: FP32 8-to-1 adder tree                            **
**   - fpadd: Floating-point addition/subtraction                          **
**   - fpmul: Floating-point multiplication                                **
**   - fpto_int: Floating-point to integer conversion                     **
**   - fptofp: Floating-point to floating-point conversion                **
**   - int_to_int: Integer to integer conversion                          **
**   - inttofp: Integer to floating-point conversion                      **
**   - logical: Logical operations                                        **
**   - shift_up: Shift up operation                                       **
**   - shift_down: Shift down operation                                   **
**   - user_register: User register module (UR)                            **
**   - IPR: Input Pipeline Register (VIN0, VIN1)                         **
**   - OPR: Output Pipeline Register (VOUT0)                             **
**   - RtoVR: Register to Vector Register routing module                  **
**                                                                          **
** All modules are connected through the RtoVR crossbar switch.           **
**                                                                          **
******************************************************************************
******************************************************************************
**                                                                          **
** Hierarchy:                                                               **
**                                                                          **
** SMC (top)                                                                **
**   |-- RtoVR (routing crossbar)                                          **
**   |-- fp16mul                                                            **
**   |-- fp32addtree5to1                                                   **
**   |-- fp32addtree8to1                                                   **
**   |-- fpadd                                                              **
**   |-- fpmul                                                              **
**   |-- fpto_int                                                           **
**   |-- fptofp                                                             **
**   |-- int_to_int                                                         **
**   |-- inttofp                                                            **
**   |-- logical                                                            **
**   |-- shift_up                                                           **
**   |-- shift_down                                                         **
**   |-- user_register                                                      **
**   |-- IPR (VIN0)                                                        **
**   |-- IPR (VIN1)                                                        **
**   |-- OPR (VOUT0)                                                       **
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
** and proprietary information of AIACC and is protected                    **
*****************************************************************************/
// $Revision: 1.0 $

`timescale 1ns/1ps
`include "fp32_defines.vh"
module SMC_ALL #(
    /*************************************************** PARAMETER DECLARATIONS ***************************************************/
    parameter SMC_ID = 5'd0,                // SMC ID for this module
    parameter IEEE_754 = 1,               // IEEE 754 mode
    parameter ADDR_WIDTH = 40,
    parameter AXI_ID_WIDTH = 3,
    parameter BYTE_STRB = (128)/8,
    parameter DATA_WIDTH = (16) * 8,
    parameter DS_PARAM_TRANSPOSE_SIZE = 32,
    parameter PARAM_AXI_EN = 1,
    parameter PARAM_UR_BYTE_CNT = 16,
    parameter PARAM_OUTSTANDING_INST_NUM = 4,
    parameter UR_ADDR_WIDTH = 15,
    parameter UR_INTERFACE_ADDR_WIDTH = 15
) (
    /*AUTOARG*/
    
    /******************************************************** INPUTS **************************************************************/
    // Global Clock and Reset
    input  wire        clk,
    input  wire        rst_n,
    
    // Rounding Mode Control
    input  wire [2:0]  i_rounding_mode,  // 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    
    // CRU (Command Register Upstream) - Control signals for each unit
    input  wire [17:0]  cru_intadd,               // INTADD control
    input  wire [7:0]   cru_fp16mul,              // FP16 multiplication control
    input  wire [6:0]   cru_fp16mul_s0123,        // FP16mul S0-S3 control
    input  wire [8:0]   cru_fp16mul_s4567,        // FP16mul S4-S7 control
    input  wire [6:0]   cru_fp32addtree5to1,      // FP32 5-to-1 adder tree control
    input  wire [7:0]   cru_fp32addtree8to1,      // FP32 8-to-1 adder tree control
    input  wire [9:0]   cru_fpadd,                // FP addition/subtraction control
    input  wire [7:0]   cru_fpmul,                // FP multiplication control
    input  wire [9:0]   cru_fptoint,              // FP to INT control
    input  wire [9:0]   cru_fptofp,               // FP to FP control
    input  wire [11:0]  cru_inttoint,             // INT to INT control
    input  wire [10:0]  cru_inttofp,              // INT to FP control
    input  wire [10:0]  cru_logic,                // Logical operations control
    input  wire [6:0]   cru_int8tofp16,           // INT8toFP16 control
    input  wire [134:0] cru_shiftup,              // Shift up control
    input  wire [6:0]   cru_shiftdn,              // Shift down control (vld/broadcast/smc_id_en)
    input  wire [128:0] crd_shiftdn,             // Shift down control (downstream data path)
    input  wire [279:0] cru_rtovr,                // RtoVR routing control (40 outputs × 7 bits = 280 bits)
    input  wire [199:0] cru_ur,                  // User register control
    input  wire [5:0]   cru_vin0,                // VIN0 control: [5:1]=smc_id_en, [0]=vld
    input  wire [5:0]   cru_vin1,                // VIN1 control: [5:1]=smc_id_en, [0]=vld
    input  wire [5:0]   cru_vout0,               // VOUT0 control: [5:1]=smc_id_en, [0]=vld


    // -------- DS interface --------,
    input  wire [5:0] ds_crd_ds,
    input  wire [38:0] ds_cru_ds,
    output wire [5:0] ds_crd_ds_o,
    output wire [38:0] ds_cru_ds_o,
    // -------- LDB AXI interface --------,
    input  wire ldb_arready,
    input  wire [DATA_WIDTH-1:0] ldb_rdata,
    input  wire [AXI_ID_WIDTH-1:0] ldb_rid,
    input  wire ldb_rlast,
    input  wire [1:0] ldb_rresp,
    input  wire ldb_rvalid,
    output wire [ADDR_WIDTH-1:0] ldb_araddr,
    output wire [1:0] ldb_arburst,
    output wire [3:0] ldb_arcache,
    output wire [AXI_ID_WIDTH-1:0] ldb_arid,
    output wire [3:0] ldb_arlen,
    output wire [0:0] ldb_arlock,
    output wire [2:0] ldb_arprot,
    output wire [2:0] ldb_arsize,
    output wire ldb_arvalid,
    output wire ldb_rready,
    // -------- LDB AXI-stream interface --------,
    output wire [3:0] ldb_axism_m_tdest,
    output wire [DATA_WIDTH-1:0] ldb_axism_m_tuser,
    // -------- LDB CRD interface --------,
    input  wire [5:0] ldb_crd_ldb_i,
    input  wire [6:0] ldb_crd_ldbaxi_i,
    output wire [5:0] ldb_crd_ldb_o,
    output wire [6:0] ldb_crd_ldbaxi_o,
    // -------- LDB CRU interface --------,
    input  wire [55:0] ldb_cru_ldb_i,
    input  wire [103:0] ldb_cru_ldbaxi_i,
    output wire [55:0] ldb_cru_ldb_o,
    output wire [103:0] ldb_cru_ldbaxi_o,
    // -------- STB AXI interface --------,
    input  wire stb_awready,
    input  wire [AXI_ID_WIDTH-1:0] stb_bid,
    input  wire [1:0] stb_bresp,
    input  wire stb_bvalid,
    input  wire stb_wready,
    output wire [ADDR_WIDTH-1:0] stb_awaddr,
    output wire [1:0] stb_awburst,
    output wire [3:0] stb_awcache,
    output wire [AXI_ID_WIDTH-1:0] stb_awid,
    output wire [3:0] stb_awlen,
    output wire [0:0] stb_awlock,
    output wire [2:0] stb_awprot,
    output wire [2:0] stb_awsize,
    output wire stb_awvalid,
    output wire stb_bready,
    output wire [DATA_WIDTH-1:0] stb_wdata,
    output wire stb_wlast,
    output wire [BYTE_STRB-1:0] stb_wstrb,
    output wire stb_wvalid,
    // -------- STB AXI-stream interface --------,
    output wire [3:0] stb_axism_m_tdest,
    output wire [DATA_WIDTH-1:0] stb_axism_m_tuser,
    // -------- STB CRD interface --------,
    input  wire [5:0] stb_crd_stb_i,
    input  wire [6:0] stb_crd_stbaxi_i,
    output wire [5:0] stb_crd_stb_o,
    output wire [6:0] stb_crd_stbaxi_o,
    // -------- STB CRU interface --------,
    input  wire [49:0] stb_cru_stb_i,
    input  wire [101:0] stb_cru_stbaxi_i,
    output wire [49:0] stb_cru_stb_o,
    output wire [101:0] stb_cru_stbaxi_o,

`ifdef USE_XILINX_UR_BRAM
    // FPGA BRAM Port A (用于 UR 初始化/结果读取)
    input  wire [14:0]  BRAM_PORTA_addr,
    input  wire [127:0] BRAM_PORTA_din,
    output wire [127:0] BRAM_PORTA_dout,
    input  wire         BRAM_PORTA_en,
    input  wire [15:0]  BRAM_PORTA_we,
`endif
    
    /******************************************************** OUTPUTS *************************************************************/
    // Control Outputs
    output wire [6:0]   cru_shiftdn_o,            // SHIFTDN control output
    output wire [128:0] crd_shiftdn_out,          // SHIFTDN downstream control output
    
    // CRU Outputs (Command Register Upstream Output)
    // Only modules that actually modify or pass through CRU signals have outputs
    output wire [9:0]   cru_fpadd_o,              // FPADD CRU output (from fp_adder module)
    output wire [7:0]   cru_fpmul_o,              // FPMUL CRU output (from fpmul module)
    output wire [7:0]   cru_fp16mul_o,            // FP16MUL CRU output
    output wire [6:0]   cru_fp16mul_s0123_o,      // FP16MUL S0123 CRU output
    output wire [8:0]   cru_fp16mul_s4567_o,      // FP16MUL S4567 CRU output
    output wire [6:0]   cru_fp32addtree5to1_o,    // FP32 5to1 adder tree CRU output
    output wire [7:0]   cru_fp32addtree8to1_o,    // FP32 8to1 adder tree CRU output
    output wire [9:0]   cru_fptoint_o,            // FPtoINT CRU output
    output wire [9:0]   cru_fptofp_o,             // FPtoFP CRU output
    output wire [6:0]   cru_int8tofp16_o,         // INT8toFP16 CRU output
    output wire [11:0]  cru_inttoint_o,           // INTtoINT CRU output (from int_to_int_array module)
    output wire [10:0]  cru_inttofp_o,            // INTtoFP CRU output (from inttofp module)
    output wire [10:0]  cru_logic_o,              // LOGICAL CRU output (from logical module)
    output wire [17:0]  cru_intadd_o,             // INTADD CRU output (from intadd module)
    output wire [134:0] cru_shiftup_o,            // SHIFTUP CRU output (from shift_up module)
    output wire [279:0] cru_rtovr_o,              // RtoVR CRU output (from RtoVR module, 40 outputs × 7 bits = 280 bits)
    output wire [199:0] cru_ur_o,                 // User register CRU output (from user_register module)
    output wire [5:0]   cru_vin0_o,               // VIN0 CRU output (from IPR module)
    output wire [5:0]   cru_vin1_o,               // VIN1 CRU output (from IPR module)
    output wire [5:0]   cru_vout0_o               // VOUT0 CRU output (from OPR module)
);

/*************************************************** WIRE DECLARATIONS ********************************************************/
// Internal wires for connecting modules to RtoVR
// RtoVR inputs (64 inputs from DR outputs)
wire [127:0] dr_fpmul_d_w;
wire [127:0] dr_fpadd_d_w;
wire [127:0] dr_fpadd_st_w;
wire [127:0] dr_fptofp_d_w;
wire [127:0] dr_inttoint_d_w;
wire [127:0] dr_fptoint_d_w;
wire [127:0] dr_inttofp_d_w;
wire [127:0] dr_logic_d_w;
wire [127:0] dr_shiftup_d_w;
wire [127:0] dr_fp16mul_d0_w;
wire [127:0] dr_fp16mul_d1_w;
wire [127:0] dr_fp16mul_d2_w;
wire [127:0] dr_fp16mul_d3_w;
wire [127:0] dr_fp16mul_d4_w;
wire [127:0] dr_fp16mul_d5_w;
wire [127:0] dr_fp16mul_d6_w;
wire [127:0] dr_fp16mul_d7_w;
wire [127:0] dr_fp32addtree5to1_d0_w;
wire [127:0] dr_fp32addtree5to1_d1_w;
wire [127:0] dr_fp32addtree8to1_d_w;

// RtoVR outputs (40 outputs to DVR inputs)
wire [127:0] dvr_intadd_s0_w;
wire [127:0] dvr_intadd_s1_w;
wire [127:0] dvr_intadd_s2_w;
wire [127:0] dvr_fpmul_s0_w;
wire [127:0] dvr_fpmul_s1_w;
wire [127:0] dvr_fpadd_s0_w;
wire [127:0] dvr_fpadd_s1_w;
wire [127:0] dvr_fptofp_s_w;
wire [127:0] dvr_inttoint_s_w;
wire [127:0] dvr_fptoint_s_w;
wire [127:0] dvr_inttofp_s_w;
wire [127:0] dvr_logic_s0_w;
wire [127:0] dvr_logic_s1_w;
wire [127:0] dvr_logic_st_w;
wire [127:0] dvr_int8tofp16_s0_w;
wire [127:0] dvr_int8tofp16_s1_w;
wire [127:0] dvr_fp16mul_s0_w;
wire [127:0] dvr_fp16mul_s1_w;
wire [127:0] dvr_fp16mul_s2_w;
wire [127:0] dvr_fp16mul_s3_w;
wire [127:0] dvr_fp16mul_s4567_w;
wire [127:0] dvr_fp32addtree5to1_s0_w;
wire [127:0] dvr_fp32addtree5to1_s1_w;
wire [127:0] dvr_fp32addtree5to1_s2_w;
wire [127:0] dvr_fp32addtree5to1_s3_w;
wire [127:0] dvr_fp32addtree5to1_s4_w;
wire [127:0] dvr_fp32addtree5to1_s5_w;
wire [127:0] dvr_fp32addtree5to1_s6_w;
wire [127:0] dvr_fp32addtree5to1_s7_w;
wire [127:0] dvr_fp32addtree8to1_s0_w;
wire [127:0] dvr_fp32addtree8to1_s1_w;
wire [127:0] dvr_vin0_s_w;          // Reserved (Output 14)
wire [127:0] dvr_vin1_s_w;          // Reserved (Output 15)
wire [127:0] dvr_vout0_s_w;         // Reserved (Output 16)
wire [127:0] dvr_shiftdn_s_w;
wire [127:0] uvr_wdata_0_w;
wire [127:0] uvr_wdata_1_w;
wire [127:0] uvr_wdata_2_w;
wire [127:0] uvr_wdata_3_w;
wire [127:0] reserved_out_39_w;     // Reserved (Output 39)

// IPR/OPR module outputs (connected to RtoVR inputs)
wire [127:0] dr_vin0_d_w;      // From IPR (VIN0)
wire [127:0] dr_vin1_d_w;      // From IPR (VIN1)
wire [127:0] dr_vout0_d_w;     // From OPR (VOUT0)

// Exception flags (optional, for monitoring)
wire [159:0] exception_flags_fp16mul;              // fp16mul: 32*5 flattened
wire [39:0]  exception_flags_fp32addtree5to1;      // fp32addtree5to1: 8*5 flattened
wire [39:0]  exception_flags_fpadd;                // fp_adder: 8*5 flattened
wire [19:0]  exception_flags_fpmul;                 // fpmul: 4*5 flattened

// Internal wires for intadd and int8tofp16 modules
wire [127:0] dr_intadd_d0_internal;
wire [127:0] dr_intadd_d1_internal;
wire [127:0] dr_intadd_st_internal;
wire [127:0] dr_int8tofp16_d0_internal;
wire [127:0] dr_int8tofp16_d1_internal;
wire [127:0] dr_int8tofp16_d2_internal;
wire [127:0] dr_int8tofp16_d3_internal;

// Internal wires for user_register module
wire [127:0] ur_rdata_0_w;
wire [127:0] ur_rdata_1_w;
wire [127:0] ur_rdata_2_w;
wire [127:0] ur_rdata_3_w;

// ==========================================================================
// ILA debug mirror wires (w4f16 all-zero debug: fp16mul operands/results,
// 8-to-1 adder tree result, and their CRU control words).
// MARK_DEBUG+KEEP preserves these exact nets for the portable post-synthesis
// probe flow (see u280_debug/scripts/probe_spec.tcl).
// ==========================================================================
(* mark_debug = "true", keep = "true" *) wire [31:0] dbg_fp16mul_d0;
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fp16mul_s0;  // 20261021 扩全宽：SPEC 表510 S0~S3 各 128bit，验证 VOUT0→s0123
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fp16mul_s1;  // 20261021 新增：S1 全宽（SPEC 128bit）
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fp16mul_s2;  // 20261021 新增：S2 全宽（SPEC 128bit）
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fp16mul_s3;  // 20261021 新增：S3 全宽（SPEC 128bit）
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_fp16mul_s4567;  // 20261021 扩全宽：验证 VOUT0→s4567 全 8 车道
(* mark_debug = "true", keep = "true" *) wire [127:0] dbg_vout0_d;        // 20261021 新增：VOUT0 输出数据（s4567 新连接的源）
(* mark_debug = "true", keep = "true" *) wire [31:0] dbg_addtree8to1_d;
(* mark_debug = "true", keep = "true" *) wire [7:0]  dbg_cru_fp16mul;
(* mark_debug = "true", keep = "true" *) wire [6:0]  dbg_cru_fp16mul_s0123;
(* mark_debug = "true", keep = "true" *) wire [7:0]  dbg_cru_addtree8to1;

assign dbg_fp16mul_d0        = dr_fp16mul_d0_w[31:0];
assign dbg_fp16mul_s0        = dvr_fp16mul_s0_w;
assign dbg_fp16mul_s1        = dvr_fp16mul_s1_w;
assign dbg_fp16mul_s2        = dvr_fp16mul_s2_w;
assign dbg_fp16mul_s3        = dvr_fp16mul_s3_w;
assign dbg_fp16mul_s4567     = dvr_fp16mul_s4567_w;
assign dbg_vout0_d           = dr_vout0_d_w;
assign dbg_addtree8to1_d     = dr_fp32addtree8to1_d_w[31:0];
assign dbg_cru_fp16mul       = cru_fp16mul;
assign dbg_cru_fp16mul_s0123 = cru_fp16mul_s0123;
assign dbg_cru_addtree8to1   = cru_fp32addtree8to1;

/*************************************************** MODULE INSTANTIATIONS ****************************************************/

  // -------- Localparams (per-module, excluding unified @param) --------
  localparam DS__PARAM_TRANSPOSE_SRC = 0;
  localparam DS__PARAM_TRANSPOSE_DST = 0;

  // -------- Internal connection wires (same as in .vh) --------
  wire [DATA_WIDTH-1:0] ds_axism_m_ldb_tdata__to__ldb_axism_s_tdata;
  wire [1:0] ds_axism_m_ldb_tid__to__ldb_axism_s_tid;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_ldb_tkeep__to__ldb_axism_s_tkeep;
  wire ds_axism_m_ldb_tlast__to__ldb_axism_s_tlast;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_ldb_tstrb__to__ldb_axism_s_tstrb;
  wire ds_axism_m_ldb_tvalid__to__ldb_axism_s_tvalid;
  wire [DATA_WIDTH-1:0] ds_axism_m_ldb_tdata_raw;
  wire [1:0] ds_axism_m_ldb_tid_raw;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_ldb_tkeep_raw;
  wire ds_axism_m_ldb_tlast_raw;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_ldb_tstrb_raw;
  wire ds_axism_m_ldb_tvalid_raw;
  wire ds_axism_m_ldb_tready_raw;
  wire [DATA_WIDTH-1:0] ds_axism_m_stb_tdata__to__stb_axism_s_tdata;
  wire [1:0] ds_axism_m_stb_tid__to__stb_axism_s_tid;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_stb_tkeep__to__stb_axism_s_tkeep;
  wire ds_axism_m_stb_tlast__to__stb_axism_s_tlast;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_stb_tstrb__to__stb_axism_s_tstrb;
  wire ds_axism_m_stb_tvalid__to__stb_axism_s_tvalid;
  wire [DATA_WIDTH-1:0] ds_axism_m_stb_tdata_raw;
  wire [1:0] ds_axism_m_stb_tid_raw;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_stb_tkeep_raw;
  wire ds_axism_m_stb_tlast_raw;
  wire [DATA_WIDTH/8-1:0] ds_axism_m_stb_tstrb_raw;
  wire ds_axism_m_stb_tvalid_raw;
  wire ds_axism_m_stb_tready_raw;
  wire ds_axism_s_ldb_tready__to__ldb_axism_m_tready;
  wire ds_axism_s_stb_tready__to__stb_axism_m_tready;
  wire [DATA_WIDTH-1:0] ldb_axism_m_tdata__to__ds_axism_s_ldb_tdata;
  wire [1:0] ldb_axism_m_tid__to__ds_axism_s_ldb_tid;
  wire [BYTE_STRB-1:0] ldb_axism_m_tkeep__to__ds_axism_s_ldb_tkeep;
  wire ldb_axism_m_tlast__to__ds_axism_s_ldb_tlast;
  wire [BYTE_STRB-1:0] ldb_axism_m_tstrb__to__ds_axism_s_ldb_tstrb;
  wire ldb_axism_m_tvalid__to__ds_axism_s_ldb_tvalid;
  wire ldb_axism_s_tready__to__ds_axism_m_ldb_tready;
  wire [UR_INTERFACE_ADDR_WIDTH-1:0] ldb_ur_waddr__to__ur_i_ura_waddr;
  wire [DATA_WIDTH-1:0] ldb_ur_wdata__to__ur_i_ura_wdata;

  // ---- 第二轮排错探针（shiftdn/shiftup/uvr/ldb_ur 写数 + stb AXI 写通道）----
  (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_ldb_ur_wdata;
  (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_shiftdn_s;
  (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_shiftup_d;
  (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_uvr_wdata0;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_awvalid;
  (* mark_debug = "true", keep = "true" *) wire [39:0]  dbg_stb_awaddr;
  (* mark_debug = "true", keep = "true" *) wire [127:0] dbg_stb_wdata;

  assign dbg_ldb_ur_wdata = ldb_ur_wdata__to__ur_i_ura_wdata;
  assign dbg_shiftdn_s    = dvr_shiftdn_s_w;
  assign dbg_shiftup_d    = dr_shiftup_d_w;
  assign dbg_uvr_wdata0   = uvr_wdata_0_w;
  assign dbg_stb_awvalid  = stb_awvalid;
  assign dbg_stb_awaddr   = stb_awaddr;
  assign dbg_stb_wdata    = stb_wdata;

  // ---- 2026-10-31 v8 BAD-A 二分探针：LDB AR/R 全通道 + STB W/B 补全 + conv diag 总线 ----
  (* mark_debug = "true", keep = "true" *) wire         dbg_ldb_arvalid;
  (* mark_debug = "true", keep = "true" *) wire [39:0]  dbg_ldb_araddr;
  (* mark_debug = "true", keep = "true" *) wire         dbg_ldb_arready;
  (* mark_debug = "true", keep = "true" *) wire         dbg_ldb_rvalid;
  (* mark_debug = "true", keep = "true" *) wire         dbg_ldb_rready;
  (* mark_debug = "true", keep = "true" *) wire         dbg_ldb_rlast;
  (* mark_debug = "true", keep = "true" *) wire [1:0]   dbg_ldb_rresp;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_awready;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_wvalid;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_wready;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_wlast;
  (* mark_debug = "true", keep = "true" *) wire         dbg_stb_bvalid;
  (* mark_debug = "true", keep = "true" *) wire [1:0]   dbg_stb_bresp;
  (* mark_debug = "true", keep = "true" *) wire         dbg_ds2ldb_vld;
  (* mark_debug = "true", keep = "true" *) wire [13:0]  dbg_ldb_diag;
  (* mark_debug = "true", keep = "true" *) wire [13:0]  dbg_stb_diag;

  assign dbg_ldb_arvalid = ldb_arvalid;
  assign dbg_ldb_araddr  = ldb_araddr;
  assign dbg_ldb_arready = ldb_arready;
  assign dbg_ldb_rvalid  = ldb_rvalid;
  assign dbg_ldb_rready  = ldb_rready;
  assign dbg_ldb_rlast   = ldb_rlast;
  assign dbg_ldb_rresp   = ldb_rresp;
  assign dbg_stb_awready = stb_awready;
  assign dbg_stb_wvalid  = stb_wvalid;
  assign dbg_stb_wready  = stb_wready;
  assign dbg_stb_wlast   = stb_wlast;
  assign dbg_stb_bvalid  = stb_bvalid;
  assign dbg_stb_bresp   = stb_bresp;
  // dbg_ds2ldb_vld 的 assign 在 ds2ldb_q_valid 声明之后（VCS 不允许前向引用）
  // dbg_ldb_diag / dbg_stb_diag 由 u_ldb/u_stb 实例输出直接驱动（见下方实例连接）
  wire [BYTE_STRB-1:0] ldb_ur_we__to__ur_i_ura_we;
  wire [DATA_WIDTH-1:0] stb_axism_m_tdata__to__ds_axism_s_stb_tdata;
  wire [1:0] stb_axism_m_tid__to__ds_axism_s_stb_tid;
  wire [BYTE_STRB-1:0] stb_axism_m_tkeep__to__ds_axism_s_stb_tkeep;
  wire stb_axism_m_tlast__to__ds_axism_s_stb_tlast;
  wire [BYTE_STRB-1:0] stb_axism_m_tstrb__to__ds_axism_s_stb_tstrb;
  wire stb_axism_m_tvalid__to__ds_axism_s_stb_tvalid;
  wire stb_axism_s_tready__to__ds_axism_m_stb_tready;
  wire [UR_INTERFACE_ADDR_WIDTH-1:0] stb_ur_addr__to__ur_i_ura_raddr;
  wire stb_ur_re__to__ur_i_ura_re;
  wire [127:0] ur_o_ura_rdata__to__stb_ur_rdata;

  // Independent one-entry AXI-Stream elastic registers on the data_shuffle
  // outputs. They cut the long reshape/router -> STB/LDB circular-buffer
  // combinational paths while preserving full throughput and backpressure.
  reg ds2ldb_q_valid;
  reg ds2ldb_q_last;
  reg [DATA_WIDTH-1:0] ds2ldb_q_data;
  reg [DATA_WIDTH/8-1:0] ds2ldb_q_keep;
  reg [DATA_WIDTH/8-1:0] ds2ldb_q_strb;
  reg [1:0] ds2ldb_q_tid;

  assign dbg_ds2ldb_vld = ds2ldb_q_valid;

  wire ds2ldb_q_ready =
      !ds2ldb_q_valid || ldb_axism_s_tready__to__ds_axism_m_ldb_tready;

  assign ds_axism_m_ldb_tready_raw = ds2ldb_q_ready;
  assign ds_axism_m_ldb_tvalid__to__ldb_axism_s_tvalid = ds2ldb_q_valid;
  assign ds_axism_m_ldb_tdata__to__ldb_axism_s_tdata = ds2ldb_q_data;
  assign ds_axism_m_ldb_tkeep__to__ldb_axism_s_tkeep = ds2ldb_q_keep;
  assign ds_axism_m_ldb_tstrb__to__ldb_axism_s_tstrb = ds2ldb_q_strb;
  assign ds_axism_m_ldb_tlast__to__ldb_axism_s_tlast = ds2ldb_q_last;
  assign ds_axism_m_ldb_tid__to__ldb_axism_s_tid = ds2ldb_q_tid;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ds2ldb_q_valid <= 1'b0;
      ds2ldb_q_last  <= 1'b0;
      ds2ldb_q_data  <= {DATA_WIDTH{1'b0}};
      ds2ldb_q_keep  <= {(DATA_WIDTH/8){1'b0}};
      ds2ldb_q_strb  <= {(DATA_WIDTH/8){1'b0}};
      ds2ldb_q_tid   <= 2'b0;
    end else if (ds2ldb_q_ready) begin
      ds2ldb_q_valid <= ds_axism_m_ldb_tvalid_raw;
      if (ds_axism_m_ldb_tvalid_raw) begin
        ds2ldb_q_data <= ds_axism_m_ldb_tdata_raw;
        ds2ldb_q_keep <= ds_axism_m_ldb_tkeep_raw;
        ds2ldb_q_strb <= ds_axism_m_ldb_tstrb_raw;
        ds2ldb_q_last <= ds_axism_m_ldb_tlast_raw;
        ds2ldb_q_tid  <= ds_axism_m_ldb_tid_raw;
      end
    end
  end

  reg ds2stb_q_valid;
  reg ds2stb_q_last;
  reg [DATA_WIDTH-1:0] ds2stb_q_data;
  reg [DATA_WIDTH/8-1:0] ds2stb_q_keep;
  reg [DATA_WIDTH/8-1:0] ds2stb_q_strb;
  reg [1:0] ds2stb_q_tid;

  wire ds2stb_q_ready =
      !ds2stb_q_valid || stb_axism_s_tready__to__ds_axism_m_stb_tready;

  assign ds_axism_m_stb_tready_raw = ds2stb_q_ready;
  assign ds_axism_m_stb_tvalid__to__stb_axism_s_tvalid = ds2stb_q_valid;
  assign ds_axism_m_stb_tdata__to__stb_axism_s_tdata = ds2stb_q_data;
  assign ds_axism_m_stb_tkeep__to__stb_axism_s_tkeep = ds2stb_q_keep;
  assign ds_axism_m_stb_tstrb__to__stb_axism_s_tstrb = ds2stb_q_strb;
  assign ds_axism_m_stb_tlast__to__stb_axism_s_tlast = ds2stb_q_last;
  assign ds_axism_m_stb_tid__to__stb_axism_s_tid = ds2stb_q_tid;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ds2stb_q_valid <= 1'b0;
      ds2stb_q_last  <= 1'b0;
      ds2stb_q_data  <= {DATA_WIDTH{1'b0}};
      ds2stb_q_keep  <= {(DATA_WIDTH/8){1'b0}};
      ds2stb_q_strb  <= {(DATA_WIDTH/8){1'b0}};
      ds2stb_q_tid   <= 2'b0;
    end else if (ds2stb_q_ready) begin
      ds2stb_q_valid <= ds_axism_m_stb_tvalid_raw;
      if (ds_axism_m_stb_tvalid_raw) begin
        ds2stb_q_data <= ds_axism_m_stb_tdata_raw;
        ds2stb_q_keep <= ds_axism_m_stb_tkeep_raw;
        ds2stb_q_strb <= ds_axism_m_stb_tstrb_raw;
        ds2stb_q_last <= ds_axism_m_stb_tlast_raw;
        ds2stb_q_tid  <= ds_axism_m_stb_tid_raw;
      end
    end
  end

  // -------- Sub-module instances --------
  data_shuffle #(
    .PARAM_UR_BYTE_CNT(PARAM_UR_BYTE_CNT),
    .PARAM_TRANSPOSE_SIZE(DS_PARAM_TRANSPOSE_SIZE),
    .PARAM_TRANSPOSE_SRC(DS__PARAM_TRANSPOSE_SRC),
    .PARAM_TRANSPOSE_DST(DS__PARAM_TRANSPOSE_DST),
    .PARAM_OUTSTANDING_INST_NUM(PARAM_OUTSTANDING_INST_NUM),
    .SMC_ID(SMC_ID),
    .DATA_W(DATA_WIDTH)
  ) u_ds (
    .clk(clk),
    .rst_n(rst_n),
    .axism_m_stb_tdata(ds_axism_m_stb_tdata_raw),
    .axism_m_stb_tvalid(ds_axism_m_stb_tvalid_raw),
    .axism_m_stb_tready(ds_axism_m_stb_tready_raw),
    .axism_m_stb_tid(ds_axism_m_stb_tid_raw),
    .axism_m_stb_tlast(ds_axism_m_stb_tlast_raw),
    .axism_m_stb_tkeep(ds_axism_m_stb_tkeep_raw),
    .axism_m_stb_tstrb(ds_axism_m_stb_tstrb_raw),
    .axism_s_stb_tdata(stb_axism_m_tdata__to__ds_axism_s_stb_tdata),
    .axism_s_stb_tvalid(stb_axism_m_tvalid__to__ds_axism_s_stb_tvalid),
    .axism_s_stb_tready(ds_axism_s_stb_tready__to__stb_axism_m_tready),
    .axism_s_stb_tid(stb_axism_m_tid__to__ds_axism_s_stb_tid),
    .axism_s_stb_tlast(stb_axism_m_tlast__to__ds_axism_s_stb_tlast),
    .axism_s_stb_tkeep(stb_axism_m_tkeep__to__ds_axism_s_stb_tkeep),
    .axism_s_stb_tstrb(stb_axism_m_tstrb__to__ds_axism_s_stb_tstrb),
    .axism_m_ldb_tdata(ds_axism_m_ldb_tdata_raw),
    .axism_m_ldb_tvalid(ds_axism_m_ldb_tvalid_raw),
    .axism_m_ldb_tready(ds_axism_m_ldb_tready_raw),
    .axism_m_ldb_tid(ds_axism_m_ldb_tid_raw),
    .axism_m_ldb_tlast(ds_axism_m_ldb_tlast_raw),
    .axism_m_ldb_tkeep(ds_axism_m_ldb_tkeep_raw),
    .axism_m_ldb_tstrb(ds_axism_m_ldb_tstrb_raw),
    .axism_s_ldb_tdata(ldb_axism_m_tdata__to__ds_axism_s_ldb_tdata),
    .axism_s_ldb_tvalid(ldb_axism_m_tvalid__to__ds_axism_s_ldb_tvalid),
    .axism_s_ldb_tready(ds_axism_s_ldb_tready__to__ldb_axism_m_tready),
    .axism_s_ldb_tid(ldb_axism_m_tid__to__ds_axism_s_ldb_tid),
    .axism_s_ldb_tlast(ldb_axism_m_tlast__to__ds_axism_s_ldb_tlast),
    .axism_s_ldb_tkeep(ldb_axism_m_tkeep__to__ds_axism_s_ldb_tkeep),
    .axism_s_ldb_tstrb(ldb_axism_m_tstrb__to__ds_axism_s_ldb_tstrb),
    .cru_ds(ds_cru_ds),
    .cru_ds_o(ds_cru_ds_o),
    .crd_ds(ds_crd_ds),
    .crd_ds_o(ds_crd_ds_o)
  );

  stb_top #(
    .UR_ADDR_WIDTH(UR_ADDR_WIDTH),
    .UR_INTERFACE_ADDR_WIDTH(UR_INTERFACE_ADDR_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH),
    .DATA_WIDTH(DATA_WIDTH),
    .BYTE_STRB(BYTE_STRB),
    .AXI_ID_WIDTH(AXI_ID_WIDTH),
    .PARAM_UR_BYTE_CNT(PARAM_UR_BYTE_CNT),
    .PARAM_OUTSTANDING_INST_NUM(PARAM_OUTSTANDING_INST_NUM),
    .PARAM_AXI_EN(PARAM_AXI_EN)
  ) u_stb (
    .clk(clk),
    .rst_n(rst_n),
    .cru_stb_i(stb_cru_stb_i),
    .cru_stb_o(stb_cru_stb_o),
    .cru_stbaxi_i(stb_cru_stbaxi_i),
    .cru_stbaxi_o(stb_cru_stbaxi_o),
    .crd_stb_i(stb_crd_stb_i),
    .crd_stb_o(stb_crd_stb_o),
    .crd_stbaxi_i(stb_crd_stbaxi_i),
    .crd_stbaxi_o(stb_crd_stbaxi_o),
    .ur_re(stb_ur_re__to__ur_i_ura_re),
    .ur_addr(stb_ur_addr__to__ur_i_ura_raddr),
    .ur_rdata(ur_o_ura_rdata__to__stb_ur_rdata),
    .smc_id(SMC_ID),
    .awid(stb_awid),
    .awvalid(stb_awvalid),
    .awaddr(stb_awaddr),
    .awlen(stb_awlen),
    .awsize(stb_awsize),
    .awburst(stb_awburst),
    .awlock(stb_awlock),
    .awcache(stb_awcache),
    .awprot(stb_awprot),
    .awready(stb_awready),
    .wvalid(stb_wvalid),
    .wlast(stb_wlast),
    .wdata(stb_wdata),
    .wstrb(stb_wstrb),
    .wready(stb_wready),
    .bid(stb_bid),
    .bvalid(stb_bvalid),
    .bresp(stb_bresp),
    .bready(stb_bready),
    .axism_m_tvalid(stb_axism_m_tvalid__to__ds_axism_s_stb_tvalid),
    .axism_m_tready(ds_axism_s_stb_tready__to__stb_axism_m_tready),
    .axism_m_tdata(stb_axism_m_tdata__to__ds_axism_s_stb_tdata),
    .axism_m_tstrb(stb_axism_m_tstrb__to__ds_axism_s_stb_tstrb),
    .axism_m_tkeep(stb_axism_m_tkeep__to__ds_axism_s_stb_tkeep),
    .axism_m_tlast(stb_axism_m_tlast__to__ds_axism_s_stb_tlast),
    .axism_m_tid(stb_axism_m_tid__to__ds_axism_s_stb_tid),
    .axism_m_tdest(stb_axism_m_tdest),
    .axism_m_tuser(stb_axism_m_tuser),
    .axism_s_tvalid(ds_axism_m_stb_tvalid__to__stb_axism_s_tvalid),
    .axism_s_tready(stb_axism_s_tready__to__ds_axism_m_stb_tready),
    .axism_s_tdata(ds_axism_m_stb_tdata__to__stb_axism_s_tdata),
    .axism_s_tstrb(ds_axism_m_stb_tstrb__to__stb_axism_s_tstrb),
    .axism_s_tkeep(ds_axism_m_stb_tkeep__to__stb_axism_s_tkeep),
    .axism_s_tlast(ds_axism_m_stb_tlast__to__stb_axism_s_tlast),
    .axism_s_tid(ds_axism_m_stb_tid__to__stb_axism_s_tid),
    .axism_s_tdest(0),
    .axism_s_tuser(0),
    .dbg_stb_diag(dbg_stb_diag)
  );

  ldb_top #(
    .UR_ADDR_WIDTH(UR_ADDR_WIDTH),
    .UR_INTERFACE_ADDR_WIDTH(UR_INTERFACE_ADDR_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH),
    .DATA_WIDTH(DATA_WIDTH),
    .BYTE_STRB(BYTE_STRB),
    .AXI_ID_WIDTH(AXI_ID_WIDTH),
    .PARAM_UR_BYTE_CNT(PARAM_UR_BYTE_CNT),
    .PARAM_OUTSTANDING_INST_NUM(PARAM_OUTSTANDING_INST_NUM),
    .PARAM_AXI_EN(PARAM_AXI_EN)
  ) u_ldb (
    .clk(clk),
    .rst_n(rst_n),
    .cru_ldb_i(ldb_cru_ldb_i),
    .cru_ldb_o(ldb_cru_ldb_o),
    .cru_ldbaxi_i(ldb_cru_ldbaxi_i),
    .cru_ldbaxi_o(ldb_cru_ldbaxi_o),
    .crd_ldb_i(ldb_crd_ldb_i),
    .crd_ldb_o(ldb_crd_ldb_o),
    .crd_ldbaxi_i(ldb_crd_ldbaxi_i),
    .crd_ldbaxi_o(ldb_crd_ldbaxi_o),
    .ur_we(ldb_ur_we__to__ur_i_ura_we),
    .ur_waddr(ldb_ur_waddr__to__ur_i_ura_waddr),
    .ur_wdata(ldb_ur_wdata__to__ur_i_ura_wdata),
    .smc_id(SMC_ID),
    .arid(ldb_arid),
    .arvalid(ldb_arvalid),
    .araddr(ldb_araddr),
    .arlen(ldb_arlen),
    .arsize(ldb_arsize),
    .arburst(ldb_arburst),
    .arlock(ldb_arlock),
    .arcache(ldb_arcache),
    .arprot(ldb_arprot),
    .arready(ldb_arready),
    .rid(ldb_rid),
    .rvalid(ldb_rvalid),
    .rlast(ldb_rlast),
    .rdata(ldb_rdata),
    .rresp(ldb_rresp),
    .rready(ldb_rready),
    .axism_m_tvalid(ldb_axism_m_tvalid__to__ds_axism_s_ldb_tvalid),
    .axism_m_tready(ds_axism_s_ldb_tready__to__ldb_axism_m_tready),
    .axism_m_tdata(ldb_axism_m_tdata__to__ds_axism_s_ldb_tdata),
    .axism_m_tstrb(ldb_axism_m_tstrb__to__ds_axism_s_ldb_tstrb),
    .axism_m_tkeep(ldb_axism_m_tkeep__to__ds_axism_s_ldb_tkeep),
    .axism_m_tlast(ldb_axism_m_tlast__to__ds_axism_s_ldb_tlast),
    .axism_m_tid(ldb_axism_m_tid__to__ds_axism_s_ldb_tid),
    .axism_m_tdest(ldb_axism_m_tdest),
    .axism_m_tuser(ldb_axism_m_tuser),
    .axism_s_tvalid(ds_axism_m_ldb_tvalid__to__ldb_axism_s_tvalid),
    .axism_s_tready(ldb_axism_s_tready__to__ds_axism_m_ldb_tready),
    .axism_s_tdata(ds_axism_m_ldb_tdata__to__ldb_axism_s_tdata),
    .axism_s_tstrb(ds_axism_m_ldb_tstrb__to__ldb_axism_s_tstrb),
    .axism_s_tkeep(ds_axism_m_ldb_tkeep__to__ldb_axism_s_tkeep),
    .axism_s_tlast(ds_axism_m_ldb_tlast__to__ldb_axism_s_tlast),
    .axism_s_tid(ds_axism_m_ldb_tid__to__ldb_axism_s_tid),
    .axism_s_tdest(0),
    .axism_s_tuser(0),
    .dbg_ldb_diag(dbg_ldb_diag)
  );

// ========================================================================
// RtoVR: Register to Vector Register Routing Crossbar
// ========================================================================


RtoVR #(
    .SMC_ID(SMC_ID)
) u_rtovr (
    // Clock and Reset
    .clk                (clk),
    .rst_n              (rst_n),
    
    // CRU
    .cru_rtovr          (cru_rtovr),
    .cru_rtovr_o        (cru_rtovr_o),
    
    // 64 Inputs (from DR outputs)
    .dr_intadd_d0       (dr_intadd_d0_internal),
    .dr_intadd_d1       (dr_intadd_d1_internal),
    .dr_intadd_st       (dr_intadd_st_internal),
    .dr_fpmul_d         (dr_fpmul_d_w),
    .dr_fpadd_d         (dr_fpadd_d_w),
    .dr_fpadd_st        (dr_fpadd_st_w),
    .dr_fptofp_d        (dr_fptofp_d_w),
    .dr_inttoint_d      (dr_inttoint_d_w),
    .dr_fptoint_d       (dr_fptoint_d_w),
    .dr_inttofp_d       (dr_inttofp_d_w),
    .dr_logic_d         (dr_logic_d_w),
    .dr_vin0_d          (dr_vin0_d_w),
    .dr_vin1_d          (dr_vin1_d_w),
    .dr_vout0_d         (dr_vout0_d_w),
    .dr_int8tofp16_d0   (dr_int8tofp16_d0_internal),
    .dr_int8tofp16_d1   (dr_int8tofp16_d1_internal),
    .dr_int8tofp16_d2   (dr_int8tofp16_d2_internal),
    .dr_int8tofp16_d3   (dr_int8tofp16_d3_internal),
    .dr_fp16mul_d0      (dr_fp16mul_d0_w),
    .dr_fp16mul_d1      (dr_fp16mul_d1_w),
    .dr_fp16mul_d2      (dr_fp16mul_d2_w),
    .dr_fp16mul_d3      (dr_fp16mul_d3_w),
    .dr_fp16mul_d4      (dr_fp16mul_d4_w),
    .dr_fp16mul_d5      (dr_fp16mul_d5_w),
    .dr_fp16mul_d6      (dr_fp16mul_d6_w),
    .dr_fp16mul_d7      (dr_fp16mul_d7_w),
    .dr_fp32addtree5to1_d0 (dr_fp32addtree5to1_d0_w),
    .dr_fp32addtree5to1_d1 (dr_fp32addtree5to1_d1_w),
    .dr_fp32addtree8to1_d (dr_fp32addtree8to1_d_w),
    .dr_shiftup_d       (dr_shiftup_d_w),
    .ur_rdata_0         (ur_rdata_0_w),
    .ur_rdata_1         (ur_rdata_1_w),
    .ur_rdata_2         (ur_rdata_2_w),
    .ur_rdata_3         (ur_rdata_3_w),
    
    // 40 Outputs (to DVR inputs)
    .dvr_intadd_s0      (dvr_intadd_s0_w),
    .dvr_intadd_s1      (dvr_intadd_s1_w),
    .dvr_intadd_s2      (dvr_intadd_s2_w),
    .dvr_fpmul_s0       (dvr_fpmul_s0_w),
    .dvr_fpmul_s1       (dvr_fpmul_s1_w),
    .dvr_fpadd_s0       (dvr_fpadd_s0_w),
    .dvr_fpadd_s1       (dvr_fpadd_s1_w),
    .dvr_fptofp_s       (dvr_fptofp_s_w),
    .dvr_inttoint_s     (dvr_inttoint_s_w),
    .dvr_fptoint_s      (dvr_fptoint_s_w),
    .dvr_inttofp_s      (dvr_inttofp_s_w),
    .dvr_logic_s0       (dvr_logic_s0_w),
    .dvr_logic_s1       (dvr_logic_s1_w),
    .dvr_logic_st        (dvr_logic_st_w),
    .dvr_vin0_s          (dvr_vin0_s_w),          // Reserved (Output 14)
    .dvr_vin1_s          (dvr_vin1_s_w),          // Reserved (Output 15)
    .dvr_vout0_s         (dvr_vout0_s_w),         // Reserved (Output 16)
    .dvr_int8tofp16_s0   (dvr_int8tofp16_s0_w),
    .dvr_int8tofp16_s1   (dvr_int8tofp16_s1_w),
    .dvr_fp16mul_s0     (dvr_fp16mul_s0_w),
    .dvr_fp16mul_s1     (dvr_fp16mul_s1_w),
    .dvr_fp16mul_s2     (dvr_fp16mul_s2_w),
    .dvr_fp16mul_s3     (dvr_fp16mul_s3_w),
    .dvr_fp16mul_s4567  (dvr_fp16mul_s4567_w),
    .dvr_fp32addtree5to1_s0 (dvr_fp32addtree5to1_s0_w),
    .dvr_fp32addtree5to1_s1 (dvr_fp32addtree5to1_s1_w),
    .dvr_fp32addtree5to1_s2 (dvr_fp32addtree5to1_s2_w),
    .dvr_fp32addtree5to1_s3 (dvr_fp32addtree5to1_s3_w),
    .dvr_fp32addtree5to1_s4 (dvr_fp32addtree5to1_s4_w),
    .dvr_fp32addtree5to1_s5 (dvr_fp32addtree5to1_s5_w),
    .dvr_fp32addtree5to1_s6 (dvr_fp32addtree5to1_s6_w),
    .dvr_fp32addtree5to1_s7 (dvr_fp32addtree5to1_s7_w),
    .dvr_fp32addtree8to1_s0 (dvr_fp32addtree8to1_s0_w),
    .dvr_fp32addtree8to1_s1 (dvr_fp32addtree8to1_s1_w),
    .dvr_shiftdn_s      (dvr_shiftdn_s_w),
    .uvr_wdata_0        (uvr_wdata_0_w),
    .uvr_wdata_1        (uvr_wdata_1_w),
    .uvr_wdata_2        (uvr_wdata_2_w),
    .uvr_wdata_3        (uvr_wdata_3_w),
    .reserved_out_39    (reserved_out_39_w)      // Reserved (Output 39)
);

// ========================================================================
// fp16mul: FP16 Multiplication Unit
// ========================================================================
fp16mul #(
    .SMC_ID(SMC_ID),
    .IEEE_754(IEEE_754)
) u_fp16mul (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_fp16mul_s0         (dvr_fp16mul_s0_w),
    .dvr_fp16mul_s1         (dvr_fp16mul_s1_w),
    .dvr_fp16mul_s2         (dvr_fp16mul_s2_w),
    .dvr_fp16mul_s3         (dvr_fp16mul_s3_w),
    .dvr_fp16mul_s4567      (dvr_fp16mul_s4567_w),
    .cru_fp16mul_s0123      (cru_fp16mul_s0123),
    .cru_fp16mul_s4567      (cru_fp16mul_s4567),
    .cru_fp16mul            (cru_fp16mul),
    .i_rounding_mode        (i_rounding_mode),
    .dr_fp16mul_d0          (dr_fp16mul_d0_w),
    .dr_fp16mul_d1          (dr_fp16mul_d1_w),
    .dr_fp16mul_d2          (dr_fp16mul_d2_w),
    .dr_fp16mul_d3          (dr_fp16mul_d3_w),
    .dr_fp16mul_d4          (dr_fp16mul_d4_w),
    .dr_fp16mul_d5          (dr_fp16mul_d5_w),
    .dr_fp16mul_d6          (dr_fp16mul_d6_w),
    .dr_fp16mul_d7          (dr_fp16mul_d7_w),
    .cru_fp16mul_s0123_o    (cru_fp16mul_s0123_o),
    .cru_fp16mul_s4567_o    (cru_fp16mul_s4567_o),
    .cru_fp16mul_o          (cru_fp16mul_o),
    .o_exception_flags      (exception_flags_fp16mul)
);

// ========================================================================
// fp32addtree5to1: FP32 5-to-1 Adder Tree
// ========================================================================
fp32_adder_tree_final_pipeline_5to1 #(
    .SMC_ID(SMC_ID),
    .IEEE_754(IEEE_754)
) u_fp32addtree5to1 (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .cru_fp32addtree5to1    (cru_fp32addtree5to1),
    .i_rounding_mode        (i_rounding_mode),
    .dvr_fp32addtree5to1_s0 (dvr_fp32addtree5to1_s0_w),
    .dvr_fp32addtree5to1_s1 (dvr_fp32addtree5to1_s1_w),
    .dvr_fp32addtree5to1_s2 (dvr_fp32addtree5to1_s2_w),
    .dvr_fp32addtree5to1_s3 (dvr_fp32addtree5to1_s3_w),
    .dvr_fp32addtree5to1_s4 (dvr_fp32addtree5to1_s4_w),
    .dvr_fp32addtree5to1_s5 (dvr_fp32addtree5to1_s5_w),
    .dvr_fp32addtree5to1_s6 (dvr_fp32addtree5to1_s6_w),
    .dvr_fp32addtree5to1_s7 (dvr_fp32addtree5to1_s7_w),
    .dr_fp32addtree5to1_d0  (dr_fp32addtree5to1_d0_w),
    .dr_fp32addtree5to1_d1  (dr_fp32addtree5to1_d1_w),
    .cru_fp32addtree5to1_o  (cru_fp32addtree5to1_o),
    .o_exception_flags      (exception_flags_fp32addtree5to1)
);

// ========================================================================
// fp32addtree8to1: FP32 8-to-1 Adder Tree
// ========================================================================
fp32_adder_tree_8_inputs_8to1 #(
    .SMC_ID(SMC_ID),
    .IEEE_754(IEEE_754)
) u_fp32addtree8to1 (
    .i_clk                  (clk),
    .i_rst_n                (rst_n),
    .i_dvr_fp32addtree8to1_s0 (dvr_fp32addtree8to1_s0_w),
    .i_dvr_fp32addtree8to1_s1 (dvr_fp32addtree8to1_s1_w),
    .i_cru_fp32addtree8to1  (cru_fp32addtree8to1),
    .i_rounding_mode        (i_rounding_mode),
    .o_dr_fp32addtree8to1_d (dr_fp32addtree8to1_d_w),
    .o_cru_fp32addtree8to1_o(cru_fp32addtree8to1_o),
    .o_exception_flags      ()  // Exception flags (optional)
);

// ========================================================================
// fpadd: Floating-Point Addition/Subtraction
// ========================================================================
fp_adder #(
    .SMC_ID(SMC_ID),
    .IEEE_754(IEEE_754)
) u_fpadd (
    .i_clk                  (clk),
    .i_rst_n                (rst_n),
    .i_dvr_fpadd_s0         (dvr_fpadd_s0_w),
    .i_dvr_fpadd_s1         (dvr_fpadd_s1_w),
    .i_cru_fpadd            (cru_fpadd),
    .i_rounding_mode        (i_rounding_mode),
    .o_dr_fpadd_d           (dr_fpadd_d_w),
    .o_dr_fpadd_st          (dr_fpadd_st_w),
    .o_exception_flags      (exception_flags_fpadd),
    .o_cru_fpadd_o          (cru_fpadd_o)
);

// ========================================================================
// fpmul: Floating-Point Multiplication
// ========================================================================
fpmul #(
    .SMC_ID(SMC_ID),
    .IEEE_754(IEEE_754)
) u_fpmul (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_fpmul_s0           (dvr_fpmul_s0_w),
    .dvr_fpmul_s1           (dvr_fpmul_s1_w),
    .cru_fpmul              (cru_fpmul),
    .i_rounding_mode        (i_rounding_mode),
    .cru_fpmul_o            (cru_fpmul_o),
    .dr_fpmul_d             (dr_fpmul_d_w),
    .o_exception_flags      (exception_flags_fpmul)
);

// ========================================================================
// fpto_int: Floating-Point to Integer Conversion
// ========================================================================
fpto_int_array #(
    .SMC_ID(SMC_ID)
) u_fpto_int (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_fptoint_s_in       (dvr_fptoint_s_w),
    .cru_fptoint_in         (cru_fptoint),
    .dr_fptoint_d_out       (dr_fptoint_d_w),
    .cru_fptoint_out        (cru_fptoint_o)
);

// ========================================================================
// fptofp: Floating-Point to Floating-Point Conversion
// ========================================================================
fptofp_array #(
    .SMC_ID(SMC_ID)
) u_fptofp (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_fptofp_s           (dvr_fptofp_s_w),
    .cru_fptofp             (cru_fptofp),
    .dr_fptofp_d            (dr_fptofp_d_w),
    .cru_fptofp_o           (cru_fptofp_o)
);

// ========================================================================
// int_to_int: Integer to Integer Conversion
// ========================================================================
int_to_int_array #(
    .SMC_ID(SMC_ID)
) u_int_to_int (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_inttoint_s_in      (dvr_inttoint_s_w),
    .cru_inttoint_in        (cru_inttoint),
    .dr_inttoint_d_out      (dr_inttoint_d_w),
    .cru_inttoint_out       (cru_inttoint_o)
);

// ========================================================================
// inttofp: Integer to Floating-Point Conversion
// ========================================================================
inttofp #(
    .SMC_ID(SMC_ID)
) u_inttofp (
    .i_clk                  (clk),
    .i_rst_n                (rst_n),
    .i_dvr_inttofp_s        (dvr_inttofp_s_w),
    .i_cru_inttofp          (cru_inttofp),
    .o_dr_inttofp_d         (dr_inttofp_d_w),
    .o_cru_inttofp_o        (cru_inttofp_o)
);

// ========================================================================
// intadd: Integer Addition (if exists in cells directory)
// ========================================================================
intadd u_intadd (
    .clk                 (clk),
    .rst_n               (rst_n),
    .src_reg0            (dvr_intadd_s0_w),
    .src_reg1            (dvr_intadd_s1_w),
    .src_reg2            (dvr_intadd_s2_w),
    .cru_intadd          (cru_intadd),
    .dst_reg0            (dr_intadd_d0_internal),
    .dst_reg1            (dr_intadd_d1_internal),
    .st                  (dr_intadd_st_internal),
    .o_cru_intadd        (cru_intadd_o)
);

// ========================================================================
// int8tofp16: INT8 to FP16 Conversion
// ========================================================================
int8_to_fp16_array u_int8tofp16 (
    .clk                 (clk),
    .rst_n               (rst_n),
    .dvr_int8tofp16_s0   (dvr_int8tofp16_s0_w),
    .dvr_int8tofp16_s1   (dvr_int8tofp16_s1_w),
    .cru_int8tofp16      (cru_int8tofp16),
    .dr_int8tofp16_d0    (dr_int8tofp16_d0_internal),
    .dr_int8tofp16_d1    (dr_int8tofp16_d1_internal),
    .dr_int8tofp16_d2    (dr_int8tofp16_d2_internal),
    .dr_int8tofp16_d3    (dr_int8tofp16_d3_internal),
    .cru_int8tofp16_o    (cru_int8tofp16_o)
);

// ========================================================================
// logical: Logical Operations
// ========================================================================
logical #(
    .SMC_ID(SMC_ID)
) u_logical (
    .i_clk                  (clk),
    .i_rst_n                (rst_n),
    .i_cru_logic            (cru_logic),
    .i_dvr_logic_s0         (dvr_logic_s0_w),
    .i_dvr_logic_s1         (dvr_logic_s1_w),
    .i_dvr_logic_st         (dvr_logic_st_w),
    .o_dr_logic_d           (dr_logic_d_w),
    .o_cru_logic_o          (cru_logic_o)
);

// ========================================================================
// shift_up: Shift Up Operation
// ========================================================================
shift_up #(
    .SMC_ID(SMC_ID)
) u_shift_up (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .cru_shiftup_in         (cru_shiftup),
    .dr_shiftup_out         (dr_shiftup_d_w),
    .cru_shiftup_out        (cru_shiftup_o)
);

// ========================================================================
// shift_down: Shift Down Operation
// ========================================================================
shift_down #(
    .SMC_ID(SMC_ID)
) u_shift_down (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .dvr_shiftdn_s          (dvr_shiftdn_s_w),
    .crd_shiftdn_i          (crd_shiftdn),
    .cru_shiftdn_i          (cru_shiftdn),
    .cru_shiftdn_o          (cru_shiftdn_o),
    .crd_shiftdn_o          (crd_shiftdn_out)
);

// ========================================================================
// user_register: User Register Module (UR)
// ========================================================================
user_register #(
    .SMC_ID                     (SMC_ID)
) u_user_register (
    .i_clk                      (clk),
    .i_rst_n                    (rst_n),
    .i_cru_ur                   (cru_ur),
`ifdef USE_XILINX_UR_BRAM
    .BRAM_PORTA_addr            (BRAM_PORTA_addr),
    .BRAM_PORTA_din             (BRAM_PORTA_din),
    .BRAM_PORTA_dout            (BRAM_PORTA_dout),
    .BRAM_PORTA_en              (BRAM_PORTA_en),
    .BRAM_PORTA_we              (BRAM_PORTA_we),
`endif
    // LDB 异步访问接口，从 SMC 端口透传
    .i_ura_re                   (stb_ur_re__to__ur_i_ura_re),
    .i_ura_raddr                (stb_ur_addr__to__ur_i_ura_raddr),
    .o_ura_rdata                (ur_o_ura_rdata__to__stb_ur_rdata),
    .i_ura_we                   (ldb_ur_we__to__ur_i_ura_we),
    .i_ura_waddr                (ldb_ur_waddr__to__ur_i_ura_waddr),
    .i_ura_wdata                (ldb_ur_wdata__to__ur_i_ura_wdata),
    // UVR 写端口与 UR 读端口
    .i_uvr_wdata_0              (uvr_wdata_0_w),
    .i_uvr_wdata_1              (uvr_wdata_1_w),
    .i_uvr_wdata_2              (uvr_wdata_2_w),
    .i_uvr_wdata_3              (uvr_wdata_3_w),
    .o_ur_rdata_0               (ur_rdata_0_w),
    .o_ur_rdata_1               (ur_rdata_1_w),
    .o_ur_rdata_2               (ur_rdata_2_w),
    .o_ur_rdata_3               (ur_rdata_3_w),
    .o_cru_ur                   (cru_ur_o)
);

// ========================================================================
// IPR: Input Pipeline Register - VIN0
// ========================================================================
IPR #(
    .SMC_ID(SMC_ID)
) u_ipr_vin0 (
    .clk                        (clk),
    .rst_n                      (rst_n),
    .cru_vin0                   (cru_vin0),
    .dvr_vin0_s                 (dvr_vin0_s_w),      // From RtoVR output
    .dr_vin0_d                  (dr_vin0_d_w),       // To RtoVR input
    .cru_vin0_o                 (cru_vin0_o)
);

// ========================================================================
// IPR: Input Pipeline Register - VIN1
// ========================================================================
IPR #(
    .SMC_ID(SMC_ID)
) u_ipr_vin1 (
    .clk                        (clk),
    .rst_n                      (rst_n),
    .cru_vin0                   (cru_vin1),          // Note: IPR module uses cru_vin0 port name
    .dvr_vin0_s                 (dvr_vin1_s_w),      // From RtoVR output
    .dr_vin0_d                  (dr_vin1_d_w),       // To RtoVR input
    .cru_vin0_o                 (cru_vin1_o)
);

// ========================================================================
// OPR: Output Pipeline Register - VOUT0
// ========================================================================
OPR #(
    .SMC_ID(SMC_ID)
) u_opr_vout0 (
    .clk                        (clk),
    .rst_n                      (rst_n),
    .cru_vout0                  (cru_vout0),
    .dvr_vout0_s                (dvr_vout0_s_w),     // From RtoVR output
    .dr_vout0_d                 (dr_vout0_d_w),      // To RtoVR input
    .cru_vout0_o                (cru_vout0_o)
);

/*************************************************** OUTPUT ASSIGNMENTS ******************************************************/
// CRU outputs are directly connected from module instances
// No assignments needed - outputs are directly wired from modules

endmodule
