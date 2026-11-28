/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
** File name:  smi_top.v                                                     **
** Designer :  AI-Assisted (Refined)                                         **
** Module Description:                                                       **
** SMI_TOP - Self-contained Stream Multiprocessor Micro Instruction Unit.    **
** Encapsulates Instruction Queues, Dispatcher, IR, DS_T, and Ctrl Regs.     **
******************************************************************************/

`timescale 1ns/1ps
`include "smi_iq_cru_widths.vh"

module smi_top #(
    parameter DATA_WIDTH             = 128,
    parameter PARAM_SMC_NUM          = 4,
    parameter PARAM_SMC_ID_W         = 5,
    parameter PARAM_UR_BYTE_CNT      = 32,
    parameter PARAM_OUTSTANDING_NUM  = 4,
    parameter PARAM_INST_ID_WIDTH    = 6,
    parameter SMI_IQ_CNT             = 94,
    parameter SMI_IQ_INSTQ_DEPTH     = 128,
    parameter SMI_IQ_WRI_ADDR_WIDTH  = $clog2(SMI_IQ_INSTQ_DEPTH)+2
) (
    input  wire                             clk,
    input  wire                             rst_n,

    // === AXI Slave Interface ===
    input  wire [11:0]                      s_axi_awid,
    input  wire [33:0]                      s_axi_awaddr,
    input  wire [3:0]                       s_axi_awlen,
    input  wire [2:0]                       s_axi_awsize,
    input  wire [1:0]                       s_axi_awburst,
    input  wire                             s_axi_awvalid,
    output wire                             s_axi_awready,
    input  wire [DATA_WIDTH-1:0]            s_axi_wdata,
    input  wire [(DATA_WIDTH/8)-1:0]        s_axi_wstrb,
    input  wire                             s_axi_wvalid,
    input  wire                             s_axi_wlast,
    output wire                             s_axi_wready,
    output wire [11:0]                      s_axi_bid,
    output wire [1:0]                       s_axi_bresp,
    output wire [0:0]                       s_axi_bvalid,
    input  wire                             s_axi_bready,
    input  wire [11:0]                      s_axi_arid,
    input  wire  [33:0]                     s_axi_araddr,
    input  wire  [3:0]                      s_axi_arlen,
    input  wire [2:0]                       s_axi_arsize,
    input  wire [1:0]                       s_axi_arburst,
    input  wire                             s_axi_arvalid,
    output wire                             s_axi_arready,
    output wire [11:0]                      s_axi_rid,
    output wire [DATA_WIDTH-1:0]            s_axi_rdata,
    output wire [1:0]                       s_axi_rresp,
    output wire                             s_axi_rlast,
    output wire                             s_axi_rvalid,
    input  wire                             s_axi_rready,

    // === CRD Downstream Feedback ===
    input  wire [DATA_WIDTH:0]              i_crd_shiftdn,
    input  wire [PARAM_INST_ID_WIDTH:0]     i_crd_stb,
    input  wire [PARAM_INST_ID_WIDTH:0]     i_crd_stbaxi,
    input  wire [PARAM_INST_ID_WIDTH:0]     i_crd_ldb,
    input  wire [PARAM_INST_ID_WIDTH:0]     i_crd_ldbaxi,
    input  wire [PARAM_INST_ID_WIDTH:0]     i_crd_ds,

    // === CRU Upstream Instructions (Aligned with CSV v0.1.0 Golden Source) ===
    output wire `W_RANGE(`CRU_INTADD_W)      o_cru_intadd,
    output wire `W_RANGE(`CRU_INT8TOFP16_W)  o_cru_int8tofp16,
    output wire `W_RANGE(`CRU_FP16MUL_W)     o_cru_fp16mul,
    output wire `W_RANGE(`CRU_FP16MUL_S0123_W) o_cru_fp16mul_s0123,
    output wire `W_RANGE(`CRU_FP16MUL_S4567_W) o_cru_fp16mul_s4567,
    output wire `W_RANGE(`CRU_FP32ADDTREE5TO1_W) o_cru_fp32addtree5to1,
    output wire `W_RANGE(`CRU_FP32ADDTREE8TO1_W) o_cru_fp32addtree8to1,
    output wire `W_RANGE(`CRU_FPMUL_W)       o_cru_fpmul,
    output wire `W_RANGE(`CRU_FPADD_W)       o_cru_fpadd,
    output wire `W_RANGE(`CRU_FPTOFP_W)      o_cru_fptofp,
    output wire `W_RANGE(`CRU_INTTOINT_W)    o_cru_inttoint,
    output wire `W_RANGE(`CRU_FPTOINT_W)     o_cru_fptoint,
    output wire `W_RANGE(`CRU_INTTOFP_W)     o_cru_inttofp,
    output wire `W_RANGE(`CRU_LOGIC_W)       o_cru_logic,
    output wire `W_RANGE(`CRU_SHIFTUP_IQ_W)  o_cru_shiftup,
    output wire `W_RANGE(`CRU_SHIFTDN_CTRL_W)  o_cru_shiftdn,
    output wire `W_RANGE(`CRU_URRD_W)        o_cru_urrd0,
    output wire `W_RANGE(`CRU_URRD_W)        o_cru_urrd1,
    output wire `W_RANGE(`CRU_URRD_W)        o_cru_urrd2,
    output wire `W_RANGE(`CRU_URRD_W)        o_cru_urrd3,
    output wire `W_RANGE(`CRU_URWR_W)        o_cru_urwr0,
    output wire `W_RANGE(`CRU_URWR_W)        o_cru_urwr1,
    output wire `W_RANGE(`CRU_URWR_W)        o_cru_urwr2,
    output wire `W_RANGE(`CRU_URWR_W)        o_cru_urwr3,
    output wire `W_RANGE(`CRU_STB_W)         o_cru_stb,
    output wire `W_RANGE(`CRU_STB_AXI_W)     o_cru_stb_axi,
    output wire `W_RANGE(`CRU_LDB_W)         o_cru_ldb,
    output wire `W_RANGE(`CRU_LDB_AXI_W)     o_cru_ldb_axi,
    output wire `W_RANGE(`CRU_RTOVR_W)       o_cru_rtovr,
    output wire `W_RANGE(`CRU_DS_W)          o_cru_ds,
    output wire `W_RANGE(`CRU_VIN_W)         o_cru_vin0,
    output wire `W_RANGE(`CRU_VIN_W)         o_cru_vin1,
    output wire `W_RANGE(`CRU_VOUT_W)        o_cru_vout0,

    // === Control Sideband ===
    output wire                             o_cfg_rst,
    output wire                             o_intr,
    output wire [93:0]                      o_debug_iq_vld // Added for TB monitoring
);

    // Forward declarations for signals used in top-level output assignments
    wire [SMI_IQ_CNT-1:0]            iq_inst_vld;
    wire [SMI_IQ_CNT-1:0][134:0]     iq_inst;
    wire [SMI_IQ_CNT-1:0][136:0]     iq_cru_o;
    wire [SMI_IQ_CNT-1:0]            rdi_done_dispatch;
    wire [SMI_IQ_CNT-1:0]            rdi_done_bus;
    // F2 fix (2026-11-16): per-lane 引擎侧静息（smi_iq.drain_idle 直出）
    //   —— ctrl_regs F2 迭代重发的排空安全门
    wire [SMI_IQ_CNT-1:0]            iq_drain_bus;
    wire [SMI_IQ_CNT*2-1:0]          rdi_iqeid;
    wire [1:0]                       iq_outstanding_24;
    wire [1:0]                       iq_outstanding_25;
    wire [1:0]                       iq_outstanding_26;
    wire [1:0]                       iq_outstanding_27;
    wire [1:0]                       iq_outstanding_92;

    assign o_debug_iq_vld = iq_inst_vld;

    // ==========================================================================
    // Internal Signal Declarations
    // ==========================================================================
    // Raw GIF from AXI wrapper.  User BAR accesses are 32-bit transactions
    // carried on this 128-bit bus with lane-select WSTRB.
    wire                             raw_gif_valid;
    wire                             raw_gif_write;
    wire                             raw_gif_ready;
    wire [31:0]                      raw_gif_addr;
    wire [DATA_WIDTH-1:0]            raw_gif_wdata;
    wire [(DATA_WIDTH/8)-1:0]        raw_gif_wstrb;

    // Effective GIF into the dispatcher: a direct pass-through of raw_gif.
    wire                             gif_valid;
    wire                             gif_write;
    wire                             gif_ready;
    wire [31:0]                      gif_addr;
    wire [DATA_WIDTH-1:0]            gif_wdata;
    wire [(DATA_WIDTH/8)-1:0]        gif_wstrb;

    // smi_iq_bar_packer removed 2026-10-28 (route-2: bulk IQ download moves to
    // XDMA M_AXI/SGDMA; BAR keeps control plane + direct 32-bit window writes).
    // The 0xF00-0xF20 staging CSRs no longer exist; reads there return 0
    // (CAP "IQP1" is gone, which the host can use to detect the new bitstream).

    // The XDMA AXI-Lite width converter selects one 32-bit lane from the
    // 128-bit SMI read bus according to address[3:2]; smi_ctrl_regs already
    // places its read data in the matching lane.

    wire [93:0]                      iq_wri_vld;
    wire [SMI_IQ_CNT*SMI_IQ_WRI_ADDR_WIDTH-1:0] iq_wri_addr;
    localparam integer IQ_WRI_DATA_ALL_W = (
        `SMI_IQ_WIDTH_0+`SMI_IQ_WIDTH_1+`SMI_IQ_WIDTH_2+`SMI_IQ_WIDTH_3+`SMI_IQ_WIDTH_4+`SMI_IQ_WIDTH_5+`SMI_IQ_WIDTH_6+
        `SMI_IQ_WIDTH_7+`SMI_IQ_WIDTH_8+`SMI_IQ_WIDTH_9+`SMI_IQ_WIDTH_10+`SMI_IQ_WIDTH_11+`SMI_IQ_WIDTH_12+`SMI_IQ_WIDTH_13+
        `SMI_IQ_WIDTH_14+`SMI_IQ_WIDTH_15+`SMI_IQ_WIDTH_16+`SMI_IQ_WIDTH_17+`SMI_IQ_WIDTH_18+`SMI_IQ_WIDTH_19+`SMI_IQ_WIDTH_20+
        `SMI_IQ_WIDTH_21+`SMI_IQ_WIDTH_22+`SMI_IQ_WIDTH_23+`SMI_IQ_WIDTH_24+`SMI_IQ_WIDTH_25+`SMI_IQ_WIDTH_26+`SMI_IQ_WIDTH_27+
        (64*`SMI_IQ_WIDTH_RTOVR)+`SMI_IQ_WIDTH_92+`SMI_IQ_WIDTH_93
    );
    wire [IQ_WRI_DATA_ALL_W-1:0]     iq_wri_data_all;


    // --- Bit Offset Synchronization (Must match dispatcher exactly) ---
    localparam WIDTH_0=`SMI_IQ_WIDTH_0,WIDTH_1=`SMI_IQ_WIDTH_1,WIDTH_2=`SMI_IQ_WIDTH_2,WIDTH_3=`SMI_IQ_WIDTH_3,WIDTH_4=`SMI_IQ_WIDTH_4,WIDTH_5=`SMI_IQ_WIDTH_5,WIDTH_6=`SMI_IQ_WIDTH_6,WIDTH_7=`SMI_IQ_WIDTH_7,WIDTH_8=`SMI_IQ_WIDTH_8,WIDTH_9=`SMI_IQ_WIDTH_9,WIDTH_10=`SMI_IQ_WIDTH_10,WIDTH_11=`SMI_IQ_WIDTH_11,WIDTH_12=`SMI_IQ_WIDTH_12,WIDTH_13=`SMI_IQ_WIDTH_13;
    localparam WIDTH_14=`SMI_IQ_WIDTH_14, WIDTH_15=`SMI_IQ_WIDTH_15;
    localparam WIDTH_16=`SMI_IQ_WIDTH_16, WIDTH_17=`SMI_IQ_WIDTH_17, WIDTH_18=`SMI_IQ_WIDTH_18, WIDTH_19=`SMI_IQ_WIDTH_19, WIDTH_20=`SMI_IQ_WIDTH_20, WIDTH_21=`SMI_IQ_WIDTH_21, WIDTH_22=`SMI_IQ_WIDTH_22, WIDTH_23=`SMI_IQ_WIDTH_23;
    localparam WIDTH_24=`SMI_IQ_WIDTH_24, WIDTH_25=`SMI_IQ_WIDTH_25, WIDTH_26=`SMI_IQ_WIDTH_26, WIDTH_27=`SMI_IQ_WIDTH_27;
    localparam WIDTH_RtoVR = `SMI_IQ_WIDTH_RTOVR;
    localparam WIDTH_92 = `SMI_IQ_WIDTH_92;
    localparam WIDTH_93 = `SMI_IQ_WIDTH_93;
    // Bit Offsets Synchronized with Dispatcher (Spec v0.1.0 Tight Packing)
    localparam OFF_0  = 0;
    localparam OFF_1  = OFF_0  + WIDTH_0;
    localparam OFF_2  = OFF_1  + WIDTH_1;
    localparam OFF_3  = OFF_2  + WIDTH_2;
    localparam OFF_4  = OFF_3  + WIDTH_3;
    localparam OFF_5  = OFF_4  + WIDTH_4;
    localparam OFF_6  = OFF_5  + WIDTH_5;
    localparam OFF_7  = OFF_6  + WIDTH_6;
    localparam OFF_8  = OFF_7  + WIDTH_7;
    localparam OFF_9  = OFF_8  + WIDTH_8;
    localparam OFF_10 = OFF_9  + WIDTH_9;
    localparam OFF_11 = OFF_10 + WIDTH_10;
    localparam OFF_12 = OFF_11 + WIDTH_11;
    localparam OFF_13 = OFF_12 + WIDTH_12;
    localparam OFF_14 = OFF_13 + WIDTH_13;
    localparam OFF_15 = OFF_14 + WIDTH_14;
    localparam OFF_16 = OFF_15 + WIDTH_15;
    localparam OFF_17 = OFF_16 + WIDTH_16;
    localparam OFF_18 = OFF_17 + WIDTH_17;
    localparam OFF_19 = OFF_18 + WIDTH_18;
    localparam OFF_20 = OFF_19 + WIDTH_19;
    localparam OFF_21 = OFF_20 + WIDTH_20;
    localparam OFF_22 = OFF_21 + WIDTH_21;
    localparam OFF_23 = OFF_22 + WIDTH_22;
    localparam OFF_24 = OFF_23 + WIDTH_23;
    localparam OFF_25 = OFF_24 + WIDTH_24;
    localparam OFF_26 = OFF_25 + WIDTH_25;
    localparam OFF_27 = OFF_26 + WIDTH_26;
    localparam OFF_28 = OFF_27 + WIDTH_27;
    localparam OFF_92 = OFF_28 + (64 * WIDTH_RtoVR); // IQ92 DS
    localparam OFF_93 = OFF_92 + WIDTH_92;          // IQ93 SMI_DS_T

    wire [3:0]                       cfg_reg_we;   // §25 fix: per-lane strobes
    wire [11:0]                      cfg_reg_addr;
    wire [DATA_WIDTH-1:0]            cfg_wdata;
    reg  [DATA_WIDTH-1:0]            cfg_rdata;
    wire [DATA_WIDTH-1:0]            ctrl_cfg_rdata;
    wire                             csr_axi_read;

    wire [PARAM_SMC_ID_W-1:0]        smc_id_out;
    wire                             smc_id_valid;

    wire [127:0]                     iq_en_bus;
    wire [127:0]                     rdi_active_en;
    // F1 (2026-11-15): per-lane keep 位图（IQ_KEEP_MASK 0x0E0-0x0EC，cfg_rst 豁免）
    wire [SMI_IQ_CNT-1:0]            iq_keep_bus;
    wire [1:0]                       csr_rdi_iqsid;
    wire                             csr_rdi_start;

    // F2 (2026-11-15): AGU iter×stride 补丁积扇出。仅 lane 27（B/zp/scale 组选）
    // 与 lane 25（store 每拍）消费真值，其余 lane 恒 0（常量折叠，无布线/时序开销）。
    // ctrl_regs 的 loop FSM 是唯一驱动源；iter=0 → 全 0 → 位级等价现状。
    wire [39:0]                      ctrl_f2_patch_b;
    wire [39:0]                      ctrl_f2_patch_zp;
    wire [39:0]                      ctrl_f2_patch_scale;
    wire [39:0]                      ctrl_f2_patch_store;
    wire                             ctrl_f2_phase_mode;
    wire [SMI_IQ_CNT*40-1:0]         f2_patch_b_bus;
    wire [SMI_IQ_CNT*40-1:0]         f2_patch_zp_bus;
    wire [SMI_IQ_CNT*40-1:0]         f2_patch_scale_bus;
    wire [SMI_IQ_CNT*40-1:0]         f2_patch_store_bus;
    // F2 路线二 (2026-11-20) bank 窗补丁积 + 累加模式位：lane 16-26 消费真值
    //   （UR 16-23 词域 / STB-U 24 排干源 / LDB-U 26 写目的地含清拍），其余恒 0。
    wire [15:0]                      ctrl_f2_bank_patch;
    wire                             ctrl_f2_acc_mode;
    wire [SMI_IQ_CNT*16-1:0]         f2_bank_patch_bus;

    genvar f2_fp;
    generate
        for (f2_fp = 0; f2_fp < SMI_IQ_CNT; f2_fp = f2_fp + 1) begin : gen_f2_patch_fanout
            assign f2_patch_b_bus[f2_fp*40 +: 40]      = (f2_fp == 27) ? ctrl_f2_patch_b      : 40'd0;
            assign f2_patch_zp_bus[f2_fp*40 +: 40]     = (f2_fp == 27) ? ctrl_f2_patch_zp     : 40'd0;
            assign f2_patch_scale_bus[f2_fp*40 +: 40]  = (f2_fp == 27) ? ctrl_f2_patch_scale  : 40'd0;
            assign f2_patch_store_bus[f2_fp*40 +: 40]  = (f2_fp == 25) ? ctrl_f2_patch_store  : 40'd0;
            assign f2_bank_patch_bus[f2_fp*16 +: 16]   = ((f2_fp >= 16) && (f2_fp <= 26)) ? ctrl_f2_bank_patch : 16'd0;
        end
    endgenerate

    // iq_wr_addr_ptr logic moved into dispatcher

    wire                             cfg_rst_pulse;
    wire                             intr_out;
    wire                             smi_rst_n;

    // ----------------------------------------------------------------------
    // 2026-10-31 wrfix 配置骰子修复：cfg_rst 由 1 拍脉冲拉伸为 16 拍电平。
    // 原因：rst_sync2 释放跨 SLR 有 ≥1 拍逐配置随机偏斜（xdc false_path
    // 豁免的 recovery 违例），1 拍脉冲可能完全错过远端 SLR 的复位窗；
    // 16 拍电平保证所有 SLR 上的模块（含 SMC 数据面）都吃到完整复位。
    // host 通过 PCIe 打 cfg_rst，相邻 CSR 写间隔 ≫ 160ns，拉伸不影响契约。
    // cfg_rst_ext_sr 用裸 rst_n：ctrl_regs 自身吃 smi_rst_n 复位会清掉
    // cfg_rst_pulse，拉伸器必须独立于被复位域。
    // ----------------------------------------------------------------------
    reg  [15:0] cfg_rst_ext_sr;
    wire        cfg_rst_ext;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) cfg_rst_ext_sr <= 16'd0;
        else        cfg_rst_ext_sr <= {cfg_rst_ext_sr[14:0], cfg_rst_pulse};
    end
    assign cfg_rst_ext = |cfg_rst_ext_sr;

    assign smi_rst_n  = rst_n & ~cfg_rst_ext;
    assign o_cfg_rst  = cfg_rst_ext;
    assign o_intr     = intr_out;

    assign csr_axi_read = raw_gif_valid && !raw_gif_write &&
                          (raw_gif_addr < 32'h0000_1000);
    // assign cfg_rdata    = csr_axi_read ? ctrl_cfg_rdata : {DATA_WIDTH{1'b0}};
    // assign gif_rvld     = csr_axi_read;
    reg gif_rvld;
    always @ (posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            gif_rvld <= 1'b0;
            cfg_rdata <= {DATA_WIDTH{1'b0}};
        end else if (csr_axi_read) begin
            gif_rvld <= 1'b1;
            cfg_rdata <= ctrl_cfg_rdata;
        end else begin
            gif_rvld <= 1'b0;
            cfg_rdata <= {DATA_WIDTH{1'b0}};
        end
    end
    // IQ Output Buses (Packed for Hierarchical Visibility)
    // (Declarations moved to top to satisfy VCS sequential dependency)
    wire [SMI_IQ_CNT-1:0][5:0]       iq_inst_id;
    wire [SMI_IQ_CNT-1:0]            iq_wra_full;
    wire [SMI_IQ_CNT-1:0]            iq_wrd_full;
    wire [SMI_IQ_CNT-1:0]            iq_err_sink;
    wire [SMI_IQ_CNT-1:0]            iq_inst_rdy_unused;
    // v13 (2026-11-05 §44) 判别总线：
    //   ⑧ per-lane dly_queen 三路粘滞 err（lane k = [k*3 +: 3] = {invalid, underflow, inorder}）
    //   ⑨ per-lane inst_queen F1 hold
    //   ⑦/⑦b dispatcher 判别计数（⑦ sid beat 4×16b；⑦b per-lane commit 94×7b flatten）
    wire [SMI_IQ_CNT*3-1:0]          iq_err_detail_flat;
    wire [SMI_IQ_CNT-1:0]            iq_f1_hold;
    wire [63:0]                      dbg_sid_beat_cnt;
    wire [94*(SMI_IQ_WRI_ADDR_WIDTH-2)-1:0] dbg_q_addr_cnt;
    // axi_addr_clr 声明前移（v13 dbg_smi_addr_clr 引用点早于原声明位）
    wire                             axi_addr_clr;

    // IQ93 SMI_DS_T (cri). IQ92 DS drives o_cru_ds to SMC data_shuffle.
    wire [DATA_WIDTH-1:0]            ds_t_data_out;
    wire                             ds_t_data_vld;
    wire                             ds_t_inst_done;
    wire [4:0]                       crd_ds_iq_i;

    assign crd_ds_iq_i   = {i_crd_ds[1], i_crd_ds[5:2]};

    // Preserve the complete IQ68-70 control boundary for ILA correlation.
    (* mark_debug = "true", keep = "true" *) wire [2:0] dbg_smi_iq_en_68_70;
    (* mark_debug = "true", keep = "true" *) wire [2:0] dbg_smi_iq_wri_vld_68_70;
    (* mark_debug = "true", keep = "true" *) wire [2:0] dbg_smi_iq_inst_vld_68_70;
    (* mark_debug = "true", keep = "true" *) wire [2:0] dbg_smi_rdi_done_68_70;
    (* mark_debug = "true", keep = "true" *) wire [5:0] dbg_smi_cru_vin0;
    (* mark_debug = "true", keep = "true" *) wire [5:0] dbg_smi_cru_vin1;
    (* mark_debug = "true", keep = "true" *) wire [5:0] dbg_smi_cru_vout0;
    // Stable-named start trigger for the ILA capture flow (replaces the
    // synthesis-generated rdi_start0109_out net name, which is not stable
    // across builds).
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_rdi_start;

    assign dbg_smi_iq_en_68_70       = iq_en_bus[70:68];
    assign dbg_smi_iq_wri_vld_68_70  = iq_wri_vld[70:68];
    assign dbg_smi_iq_inst_vld_68_70 = iq_inst_vld[70:68];
    assign dbg_smi_rdi_done_68_70     = rdi_done_bus[70:68];
    assign dbg_smi_cru_vin0           = o_cru_vin0;
    assign dbg_smi_cru_vin1           = o_cru_vin1;
    assign dbg_smi_cru_vout0          = o_cru_vout0;
    assign dbg_smi_rdi_start          = csr_rdi_start;

    // ---- 2026-10-31 v8 BAD-A 二分探针：dispatcher 发出点 + IQ 槽 valid + 复位状态 ----
    // o_cru_*_axi[0] = 引擎消费的 valid/start 位（conv 内 if(cru_*axi_i[0]) 启动 FSM）
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_cru_ldbaxi_v;
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_cru_stbaxi_v;
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_iq_vld27;   // IQ 槽27 = LDBAXI 广播槽
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_iq_vld25;   // IQ 槽25 = STBAXI 广播槽
    (* mark_debug = "true", keep = "true" *) wire       dbg_smi_cfg_rst_ext; // 1=引擎仍在 cfg 复位中

    assign dbg_smi_cru_ldbaxi_v = o_cru_ldb_axi[0];
    assign dbg_smi_cru_stbaxi_v = o_cru_stb_axi[0];
    assign dbg_smi_iq_vld27     = iq_inst_vld[27];
    assign dbg_smi_iq_vld25     = iq_inst_vld[25];

    // v11 (2026-11-03 §35.5①): q27 逐 AR 发射记录——V-a′ 冒烟枪对：
    //   [17]=inst_vld[27]（FSM 发射闸，独立于 payload） vs [16]=payload bit0（引擎阵列写闸门）
    //   inst_vld 脉冲而 bit0=0 → queen 输出/传输段位0腐蚀实锤（queen 占号、八站齐跳写）。
    (* mark_debug = "true", keep = "true" *) wire [17:0] dbg_smi_q27_issue;
    assign dbg_smi_q27_issue = {iq_inst_vld[27],        // [17]    FSM 发射闸
                                iq_inst[27][0],         // [16]    payload bit0（引擎写闸门）
                                iq_inst[27][4:1],       // [15:12] first_byte_strb
                                iq_inst[27][8:5],       // [11:8]  last_byte_strb
                                iq_inst[27][12:9],      // [7:4]   brst
                                iq_inst[27][96:93]};    // [3:0]   inst_id（queen 重编号后）
    assign dbg_smi_cfg_rst_ext  = cfg_rst_ext;

    // ---- 2026-11-02 v9 信用链末端/SMI 尾段探针（§27 R1 定位：链到 SMI 的对拍）----
    // i_crd_ldb[5:0]=crd_ldb_chain[0]（bit6 恒 0）；i_crd_ldbaxi[6:0]=crd_ldbaxi_chain[0]
    (* mark_debug = "true", keep = "true" *) wire [6:0] dbg_smi_crd_ldb;
    (* mark_debug = "true", keep = "true" *) wire [6:0] dbg_smi_crd_ldbaxi;
    (* mark_debug = "true", keep = "true" *) wire [3:0] dbg_smi_iq_outst_26_27;
    (* mark_debug = "true", keep = "true" *) wire [1:0] dbg_smi_rdi_done_disp_27_26;

    assign dbg_smi_crd_ldb             = i_crd_ldb;
    assign dbg_smi_crd_ldbaxi          = i_crd_ldbaxi;
    assign dbg_smi_iq_outst_26_27      = {iq_outstanding_27, iq_outstanding_26};
    assign dbg_smi_rdi_done_disp_27_26 = rdi_done_dispatch[27:26];

    // ---- 2026-11-02 v11 §31 复盘探针：prefill 挂组走 STB(24/25)+DS(92) 链，
    // 此前完全无观测。补齐链末端对拍 + outstanding + 派遣脉冲（纯观测，零功能变更）----
    (* mark_debug = "true", keep = "true" *) wire [6:0] dbg_smi_crd_stb;
    (* mark_debug = "true", keep = "true" *) wire [6:0] dbg_smi_crd_stbaxi;
    (* mark_debug = "true", keep = "true" *) wire [6:0] dbg_smi_crd_ds;
    (* mark_debug = "true", keep = "true" *) wire [5:0] dbg_smi_iq_outst_25_24_92;
    (* mark_debug = "true", keep = "true" *) wire [2:0] dbg_smi_rdi_done_disp_92_25_24;

    assign dbg_smi_crd_stb                 = i_crd_stb;
    assign dbg_smi_crd_stbaxi              = i_crd_stbaxi;
    assign dbg_smi_crd_ds                  = i_crd_ds;
    assign dbg_smi_iq_outst_25_24_92       = {iq_outstanding_92, iq_outstanding_25, iq_outstanding_24};
    assign dbg_smi_rdi_done_disp_92_25_24  = {rdi_done_dispatch[92], rdi_done_dispatch[25], rdi_done_dispatch[24]};

    // ---- v13 (2026-11-05 §44) 挂死判别探针组 ----
    // ⑥ dispatcher 入口 GIF 写口 63b {accept_qual, addr[13:0], wstrb[15:0], wdata[31:0]}
    //    C1 复测：gif 层 wdata 已为零 → 丢失在 GIF 之上（H2C/SGDMA 侧）；
    //    gif 层非零而 queen 写口为零 → 丢失在 dispatcher→queen 段。trigger=下载首拍。
    (* mark_debug = "true", keep = "true" *) wire [62:0]  dbg_smi_gif_wr;
    assign dbg_smi_gif_wr = {gif_valid && gif_write, gif_addr[13:0], gif_wstrb, gif_wdata[31:0]};

    // ⑦ sid beat 计数 ILA 镜像 32b = {sid1, sid0}（CSR 0x02C/0x030 为全量 4 sid）
    (* mark_debug = "true", keep = "true" *) wire [31:0]  dbg_smi_sid_beat;
    assign dbg_smi_sid_beat = dbg_sid_beat_cnt[31:0];

    // stage 起点锚（⑦/⑦b 计数清零沿；ILA 触发对齐基准）
    (* mark_debug = "true", keep = "true" *) wire          dbg_smi_addr_clr;
    assign dbg_smi_addr_clr = axi_addr_clr;

    // ⑨ 53 lane × 3b 动态 {inst_vld, rdi_done, f1_hold}：F5/F1 回归 + C2 晚写复测
    // lane 集 = mm_down52 ∪ rotate-compute13 − q68-70
    //   = q0-9, q13-20, q23, q28-35, q39-40, q42-63, q66, q93
    // group k 在 [k*3 +: 3] = {inst_vld, rdi_done, f1_hold}，k 序 = 下表自上而下之逆（q0=k0 在 [2:0]）
    (* mark_debug = "true", keep = "true" *) wire [158:0] dbg_smi_lane_dyn;
    assign dbg_smi_lane_dyn = {
        iq_inst_vld[93], rdi_done_dispatch[93], iq_f1_hold[93], // k52 q93
        iq_inst_vld[66], rdi_done_dispatch[66], iq_f1_hold[66], // k51 q66
        iq_inst_vld[63], rdi_done_dispatch[63], iq_f1_hold[63], // k50 q63
        iq_inst_vld[62], rdi_done_dispatch[62], iq_f1_hold[62], // k49 q62
        iq_inst_vld[61], rdi_done_dispatch[61], iq_f1_hold[61], // k48 q61
        iq_inst_vld[60], rdi_done_dispatch[60], iq_f1_hold[60], // k47 q60
        iq_inst_vld[59], rdi_done_dispatch[59], iq_f1_hold[59], // k46 q59
        iq_inst_vld[58], rdi_done_dispatch[58], iq_f1_hold[58], // k45 q58
        iq_inst_vld[57], rdi_done_dispatch[57], iq_f1_hold[57], // k44 q57
        iq_inst_vld[56], rdi_done_dispatch[56], iq_f1_hold[56], // k43 q56
        iq_inst_vld[55], rdi_done_dispatch[55], iq_f1_hold[55], // k42 q55
        iq_inst_vld[54], rdi_done_dispatch[54], iq_f1_hold[54], // k41 q54
        iq_inst_vld[53], rdi_done_dispatch[53], iq_f1_hold[53], // k40 q53
        iq_inst_vld[52], rdi_done_dispatch[52], iq_f1_hold[52], // k39 q52
        iq_inst_vld[51], rdi_done_dispatch[51], iq_f1_hold[51], // k38 q51
        iq_inst_vld[50], rdi_done_dispatch[50], iq_f1_hold[50], // k37 q50
        iq_inst_vld[49], rdi_done_dispatch[49], iq_f1_hold[49], // k36 q49
        iq_inst_vld[48], rdi_done_dispatch[48], iq_f1_hold[48], // k35 q48
        iq_inst_vld[47], rdi_done_dispatch[47], iq_f1_hold[47], // k34 q47
        iq_inst_vld[46], rdi_done_dispatch[46], iq_f1_hold[46], // k33 q46
        iq_inst_vld[45], rdi_done_dispatch[45], iq_f1_hold[45], // k32 q45
        iq_inst_vld[44], rdi_done_dispatch[44], iq_f1_hold[44], // k31 q44
        iq_inst_vld[43], rdi_done_dispatch[43], iq_f1_hold[43], // k30 q43
        iq_inst_vld[42], rdi_done_dispatch[42], iq_f1_hold[42], // k29 q42
        iq_inst_vld[40], rdi_done_dispatch[40], iq_f1_hold[40], // k28 q40
        iq_inst_vld[39], rdi_done_dispatch[39], iq_f1_hold[39], // k27 q39
        iq_inst_vld[35], rdi_done_dispatch[35], iq_f1_hold[35], // k26 q35
        iq_inst_vld[34], rdi_done_dispatch[34], iq_f1_hold[34], // k25 q34
        iq_inst_vld[33], rdi_done_dispatch[33], iq_f1_hold[33], // k24 q33
        iq_inst_vld[32], rdi_done_dispatch[32], iq_f1_hold[32], // k23 q32
        iq_inst_vld[31], rdi_done_dispatch[31], iq_f1_hold[31], // k22 q31
        iq_inst_vld[30], rdi_done_dispatch[30], iq_f1_hold[30], // k21 q30
        iq_inst_vld[29], rdi_done_dispatch[29], iq_f1_hold[29], // k20 q29
        iq_inst_vld[28], rdi_done_dispatch[28], iq_f1_hold[28], // k19 q28
        iq_inst_vld[23], rdi_done_dispatch[23], iq_f1_hold[23], // k18 q23
        iq_inst_vld[20], rdi_done_dispatch[20], iq_f1_hold[20], // k17 q20
        iq_inst_vld[19], rdi_done_dispatch[19], iq_f1_hold[19], // k16 q19
        iq_inst_vld[18], rdi_done_dispatch[18], iq_f1_hold[18], // k15 q18
        iq_inst_vld[17], rdi_done_dispatch[17], iq_f1_hold[17], // k14 q17
        iq_inst_vld[16], rdi_done_dispatch[16], iq_f1_hold[16], // k13 q16
        iq_inst_vld[15], rdi_done_dispatch[15], iq_f1_hold[15], // k12 q15
        iq_inst_vld[14], rdi_done_dispatch[14], iq_f1_hold[14], // k11 q14
        iq_inst_vld[13], rdi_done_dispatch[13], iq_f1_hold[13], // k10 q13
        iq_inst_vld[9], rdi_done_dispatch[9], iq_f1_hold[9], // k 9 q9
        iq_inst_vld[8], rdi_done_dispatch[8], iq_f1_hold[8], // k 8 q8
        iq_inst_vld[7], rdi_done_dispatch[7], iq_f1_hold[7], // k 7 q7
        iq_inst_vld[6], rdi_done_dispatch[6], iq_f1_hold[6], // k 6 q6
        iq_inst_vld[5], rdi_done_dispatch[5], iq_f1_hold[5], // k 5 q5
        iq_inst_vld[4], rdi_done_dispatch[4], iq_f1_hold[4], // k 4 q4
        iq_inst_vld[3], rdi_done_dispatch[3], iq_f1_hold[3], // k 3 q3
        iq_inst_vld[2], rdi_done_dispatch[2], iq_f1_hold[2], // k 2 q2
        iq_inst_vld[1], rdi_done_dispatch[1], iq_f1_hold[1], // k 1 q1
        iq_inst_vld[0], rdi_done_dispatch[0], iq_f1_hold[0]  // k 0 q0
    };

    // IR Backpressure
    wire                             ir_stb_rdy;
    wire                             ir_stbaxi_rdy;
    wire                             ir_ldb_rdy;
    wire                             ir_ldbaxi_rdy;
    wire                             ir_ds_rdy;
    wire [SMI_IQ_CNT-1:0]            ir_ready_bus;

    assign ir_ds_rdy = 1'b1;



    // ==========================================================================
    // Backpressure Routing (Logical IDs)
    // ==========================================================================
    assign ir_ready_bus = {
        1'b1,                          // ID 93: SMI_DS_T
        ir_ds_rdy,                     // ID 92: DS (data_shuffle crd)
        {24{1'b1}},                    // 91..68
        {40{1'b1}},                    // 67..28: RtoVR
        ir_ldbaxi_rdy,                 // 27
        ir_ldb_rdy,                    // 26
        ir_stbaxi_rdy,                 // 25
        ir_stb_rdy,                    // 24
        {8{1'b1}},                     // 23..16: UR
        {2{1'b1}},                     // 15..14: Shifters
        {14{1'b1}}                     // 13..0: Compute
    };

    // ==========================================================================
    // Module Instantiations
    // ==========================================================================

    // --- IQ WRITE MONITOR (BIT-ACCURATE) ---
    always @(posedge clk) begin
        if (iq_wri_vld[8])   $display("[IQ_WRI_AUDIT] @%0t | ID:08 (FPADD) | Data: %h", $time, iq_wri_data_all[OFF_8  +: WIDTH_8]);
        if (iq_wri_vld[16])  $display("[IQ_WRI_AUDIT] @%0t | ID:16 (UR-RD) | Data: %h", $time, iq_wri_data_all[OFF_16 +: WIDTH_16]);
        if (iq_wri_vld[17])  $display("[IQ_WRI_AUDIT] @%0t | ID:17 (UR-RD) | Data: %h", $time, iq_wri_data_all[OFF_17 +: WIDTH_17]);
        if (iq_wri_vld[20])  $display("[IQ_WRI_AUDIT] @%0t | ID:20 (UR-WR) | Data: %h", $time, iq_wri_data_all[OFF_20 +: WIDTH_20]);
        // RtoVR IDs (28-91) use calculated offsets
        if (iq_wri_vld[33])  $display("[IQ_WRI_AUDIT] @%0t | ID:33 (RtoVR) | Data: %h", $time, iq_wri_data_all[OFF_28 + (33-28)*WIDTH_RtoVR +: WIDTH_RtoVR]);
        if (iq_wri_vld[34])  $display("[IQ_WRI_AUDIT] @%0t | ID:34 (RtoVR) | Data: %h", $time, iq_wri_data_all[OFF_28 + (34-28)*WIDTH_RtoVR +: WIDTH_RtoVR]);
        if (iq_wri_vld[63])  $display("[IQ_WRI_AUDIT] @%0t | ID:63 (RtoVR) | Data: %h", $time, iq_wri_data_all[OFF_28 + (63-28)*WIDTH_RtoVR +: WIDTH_RtoVR]);
    end

    // AXI Bus Handshake Monitor (Debug Hangs)
    always @(posedge clk) begin
        if (raw_gif_valid && raw_gif_write && !raw_gif_ready)
            $display("[PROBE] @%0t | AXI_GIF_STALL: Addr: %h | Write: %b", $time, raw_gif_addr, raw_gif_write);
    end
    // --- GIF pass-through (packer removed 2026-10-28) ---
    // AXI beats (BAR 32-bit words or native 128-bit DMA bursts) go straight
    // to the dispatcher; IQ RAM window 0x1000-0x4FFF writes land via wstrb.
    assign gif_valid      = raw_gif_valid;
    assign gif_addr       = raw_gif_addr;
    assign gif_wdata      = raw_gif_wdata;
    assign gif_wstrb      = raw_gif_wstrb;
    assign gif_write      = raw_gif_write;
    assign raw_gif_ready  = gif_ready;

    // --- Dispatcher ---
    smi_axi_dispatcher #(
        .DATA_WIDTH(DATA_WIDTH),
        .IQ_WRI_ADDR_WIDTH(SMI_IQ_WRI_ADDR_WIDTH)
    ) u_disp (
        .clk(clk), .rst_n(smi_rst_n),.axi_addr_clr(axi_addr_clr),
        .gif_valid(gif_valid), .gif_addr(gif_addr), .gif_wdata(gif_wdata), .gif_wstrb(gif_wstrb), .gif_write(gif_write),
        .gif_ready(gif_ready),
        .cfg_reg_we(cfg_reg_we), .cfg_reg_addr(cfg_reg_addr), .cfg_wdata(cfg_wdata),
        .iq_wri_vld(iq_wri_vld), .iq_wri_addr(iq_wri_addr), .iq_wri_data_all(iq_wri_data_all),
        .dbg_sid_beat_cnt(dbg_sid_beat_cnt), .dbg_q_addr_cnt(dbg_q_addr_cnt)
    );

    // --- Control Registers ---
    wire ir_err;
    wire err_stb, err_stbaxi, err_ldb, err_ldbaxi, err_ds, err_ds_t;

    // v13 ⑧: unpack 三路 err 位图（纯连线；非信用 lane 恒 0 由 dly_queen else 分支保证）
    wire [93:0] err_inorder_map, err_underflow_map, err_invalid_map;
    genvar em;
    generate
        for (em = 0; em < 94; em = em + 1) begin : gen_err_map
            assign err_inorder_map[em]   = iq_err_detail_flat[em*3 + 0];
            assign err_underflow_map[em] = iq_err_detail_flat[em*3 + 1];
            assign err_invalid_map[em]   = iq_err_detail_flat[em*3 + 2];
        end
    endgenerate

    smi_ctrl_regs #(
        .PARAM_SMC_NUM    (PARAM_SMC_NUM),
        .PARAM_SMI_IQ_CNT (SMI_IQ_CNT)
    ) u_ctrl_regs (
        .clk(clk), .rst_n(rst_n),
        .cfg_reg_we(cfg_reg_we), .cfg_reg_addr(cfg_reg_addr), .cfg_wdata(cfg_wdata),
        .ir_err_in(ir_err),
        // v11 (2026-11-03 §35 修复④): 五 LSU queen err 逐位解沉 → CSR 0x028 粘滞
        .queen_err_in({err_ds, err_ldbaxi, err_ldb, err_stbaxi, err_stb}),
        // v13 ⑦/⑦b/⑧: 判别计数与三路 err 位图直读（0x02C-0x0B8）
        .sid_beat_cnt(dbg_sid_beat_cnt),
        .q_addr_cnt(dbg_q_addr_cnt),
        .err_inorder_map(err_inorder_map),
        .err_underflow_map(err_underflow_map),
        .err_invalid_map(err_invalid_map),
        .rdi_done_bus (rdi_done_bus),
        .rdi_iqeid_bus(rdi_iqeid),
        .rdi_drain_bus(iq_drain_bus),
        .iq_en_bus(iq_en_bus),
        .iq_keep_bus(iq_keep_bus),
        .rdi_active_en(rdi_active_en),
        .cfg_rst_pulse(cfg_rst_pulse),
        .rdi_iqsid(csr_rdi_iqsid),
        .rdi_start(csr_rdi_start),
        .intr_out(intr_out),
        .smc_id_out(smc_id_out), .smc_id_valid(smc_id_valid),
        .axi_addr_clr(axi_addr_clr),
        .cfg_rdata(ctrl_cfg_rdata),
        .f2_patch_b(ctrl_f2_patch_b),
        .f2_patch_zp(ctrl_f2_patch_zp),
        .f2_patch_scale(ctrl_f2_patch_scale),
        .f2_patch_store(ctrl_f2_patch_store),
        .f2_phase_mode(ctrl_f2_phase_mode),
        .f2_bank_patch(ctrl_f2_bank_patch),
        .f2_acc_mode(ctrl_f2_acc_mode)
    );
    assign ir_err = err_stb | err_stbaxi | err_ldb | err_ldbaxi | err_ds;

    // BMC SLV1 base 0x2_0000_0000 (8G 之上，不占 HBM): ports carry absolute addresses; wrapper/dispatcher use the local offset
    localparam [33:0] SMI_AXI_ADDR_BASE = 34'h2_0000_0000;
    wire [33:0] s_axi_awaddr_local;
    wire [33:0] s_axi_araddr_local;
    assign s_axi_awaddr_local = s_axi_awaddr - SMI_AXI_ADDR_BASE;
    assign s_axi_araddr_local = s_axi_araddr - SMI_AXI_ADDR_BASE;

    // --- AXI Wrapper ---
    smi_axi_wrapper #( .DATA_WIDTH(DATA_WIDTH) ) u_axi_wrapper (
        .clk(clk), .rst_n(rst_n),
        .awid(s_axi_awid), .awaddr(s_axi_awaddr_local[31:0]), .awlen({4'b0, s_axi_awlen}), .awsize(s_axi_awsize), .awburst(s_axi_awburst),
        .awlock(2'b00), .awcache(4'b0000), .awprot(3'b000), // Tied off missing sidebands
        .awvalid(s_axi_awvalid), .awready(s_axi_awready),
        .wdata(s_axi_wdata), .wstrb(s_axi_wstrb), .wlast(s_axi_wlast), .wvalid(s_axi_wvalid), .wready(s_axi_wready),
        .bid(s_axi_bid), .bresp(s_axi_bresp), .bvalid(s_axi_bvalid), .bready(s_axi_bready),
        .arid(s_axi_arid), .araddr(s_axi_araddr_local[31:0]), .arlen({4'b0, s_axi_arlen}), .arsize(s_axi_arsize), .arburst(s_axi_arburst),
        .arlock(2'b00), .arcache(4'b0000), .arprot(3'b000), // Tied off missing sidebands
        .arvalid(s_axi_arvalid), .arready(s_axi_arready),
        .rid(s_axi_rid), .rdata(s_axi_rdata), .rresp(s_axi_rresp), .rlast(s_axi_rlast), .rvalid(s_axi_rvalid), .rready(s_axi_rready),
        .gif_valid(raw_gif_valid), .gif_addr(raw_gif_addr),
        .gif_wdata(raw_gif_wdata), .gif_wstrb(raw_gif_wstrb),
        .gif_write(raw_gif_write), .gif_ready(raw_gif_ready),
        .gif_rvld(gif_rvld), .gif_rdata(cfg_rdata)
    );

    generate
        for (genvar iq_map_i = 0; iq_map_i < SMI_IQ_CNT; iq_map_i = iq_map_i + 1) begin : gen_iq_cru_map
            assign iq_inst_vld[iq_map_i] = iq_cru_o[iq_map_i][0];
            assign iq_inst[iq_map_i]     = iq_cru_o[iq_map_i][136:2];
        end
    endgenerate

    // --- Instruction Queues (SMI_IQ_CNT Instances) ---
    // Explicit mapping covers unique-width instructions (0-27, 92-93).
    // IQ28-66 are the 39 active RtoVR outputs, IQ67 is reserved,
    // IQ68-70 control VIN0/VIN1/VOUT0, and IQ71-91 remain reserved.

    `define SMI_IQ_INST(ID, WRI_OFF, WRI_W, CRD_I, ERR) \
        smi_iq #( \
            .PARA_IQ_ID(ID), .SMI_IQ_AMOUNT(SMI_IQ_CNT), \
            .INSTQ_DEPTH(SMI_IQ_INSTQ_DEPTH), \
            .EXTRA_ADDR(0), \
            .EXTRA_DATA((ID == 14) ? 1 : 0), \
            .WR_DATA_WIDTH((ID == 14) ? 128 : 32), \
            .DATAQ_DEPTH((ID == 14) ? 128 : 8), \
            .PARA_OUTSTANDING_INST_NUM((ID == 93) ? 4 : 0) \
        ) u_iq_``ID ( \
            .clk(clk), .rst_n(smi_rst_n), \
            .cru_o(iq_cru_o[ID]), .inst_id(iq_inst_id[ID]), .inst_rdy(iq_inst_rdy_unused[ID]), \
            .inst_rdy_in(ir_ready_bus), .inst_jump_in(32'h0), \
            .rdi_start(csr_rdi_start && rdi_active_en[ID]), .rdi_iqsid(csr_rdi_iqsid), \
            .rdi_done(rdi_done_dispatch[ID]), .rdi_iqeid(rdi_iqeid[ID*2 +: 2]), \
            .wri_vld(iq_wri_vld[ID]), .wri_addr(iq_wri_addr[ID*SMI_IQ_WRI_ADDR_WIDTH +: SMI_IQ_WRI_ADDR_WIDTH]), \
            .wri_data(iq_wri_data_all[WRI_OFF +: WRI_W]), \
            .wra_data(32'b0), .wra_vld(1'b0), .wra_start(1'b0), .wra_end(1'b0), .wra_iqsid(2'b0), \
            .wra_full(iq_wra_full[ID]), \
            .wrd_vld((ID == 14) ? ds_t_data_vld : 1'b0), .wrd_data((ID == 14) ? ds_t_data_out : 32'b0), \
            .wrd_full(iq_wrd_full[ID]), \
            .keep_i(iq_keep_bus[ID]), \
            .f2_patch_b(f2_patch_b_bus[ID*40 +: 40]), \
            .f2_patch_zp(f2_patch_zp_bus[ID*40 +: 40]), \
            .f2_patch_scale(f2_patch_scale_bus[ID*40 +: 40]), \
            .f2_patch_store(f2_patch_store_bus[ID*40 +: 40]), \
            .f2_phase_mode(ctrl_f2_phase_mode), \
            .f2_bank_patch(f2_bank_patch_bus[ID*16 +: 16]), \
            .f2_acc_mode(ctrl_f2_acc_mode), \
            .crd_i(CRD_I), .err(ERR), \
            .err_detail(iq_err_detail_flat[ID*3 +: 3]), \
            .dbg_req_hold_o(iq_f1_hold[ID]), \
            .drain_idle(iq_drain_bus[ID]) \
        );

    `define SMI_IQ_LSU_INST(ID, WRI_OFF, WRI_W, CRD_I, ERR, OS_SIG) \
        smi_iq #( \
            .PARA_IQ_ID(ID), .SMI_IQ_AMOUNT(SMI_IQ_CNT), \
            .INSTQ_DEPTH(SMI_IQ_INSTQ_DEPTH), \
            .EXTRA_ADDR(0), \
            .EXTRA_DATA(0), \
            .WR_DATA_WIDTH(32), \
            .DATAQ_DEPTH(8), \
            .PARA_OUTSTANDING_INST_NUM(4) \
        ) u_iq_``ID ( \
            .clk(clk), .rst_n(smi_rst_n), \
            .cru_o(iq_cru_o[ID]), .inst_id(iq_inst_id[ID]), .inst_rdy(iq_inst_rdy_unused[ID]), \
            .inst_rdy_in(ir_ready_bus), .inst_jump_in(32'h0), \
            .rdi_start(csr_rdi_start && rdi_active_en[ID]), .rdi_iqsid(csr_rdi_iqsid), \
            .rdi_done(rdi_done_dispatch[ID]), .rdi_iqeid(rdi_iqeid[ID*2 +: 2]), \
            .wri_vld(iq_wri_vld[ID]), .wri_addr(iq_wri_addr[ID*SMI_IQ_WRI_ADDR_WIDTH +: SMI_IQ_WRI_ADDR_WIDTH]), \
            .wri_data(iq_wri_data_all[WRI_OFF +: WRI_W]), \
            .wra_data(32'b0), .wra_vld(1'b0), .wra_start(1'b0), .wra_end(1'b0), .wra_iqsid(2'b0), \
            .wra_full(iq_wra_full[ID]), \
            .wrd_vld(1'b0), .wrd_data(32'b0), \
            .wrd_full(iq_wrd_full[ID]), \
            .keep_i(iq_keep_bus[ID]), \
            .f2_patch_b(f2_patch_b_bus[ID*40 +: 40]), \
            .f2_patch_zp(f2_patch_zp_bus[ID*40 +: 40]), \
            .f2_patch_scale(f2_patch_scale_bus[ID*40 +: 40]), \
            .f2_patch_store(f2_patch_store_bus[ID*40 +: 40]), \
            .f2_phase_mode(ctrl_f2_phase_mode), \
            .f2_bank_patch(f2_bank_patch_bus[ID*16 +: 16]), \
            .f2_acc_mode(ctrl_f2_acc_mode), \
            .crd_i(CRD_I), .err(ERR), \
            .err_detail(iq_err_detail_flat[ID*3 +: 3]), \
            .dbg_req_hold_o(iq_f1_hold[ID]), \
            .drain_idle(iq_drain_bus[ID]), \
            .outstanding_inst_num(OS_SIG) \
        );

    `SMI_IQ_INST(0, OFF_0, WIDTH_0, 5'b0, iq_err_sink[0])
    `SMI_IQ_INST(1, OFF_1, WIDTH_1, 5'b0, iq_err_sink[1])
    `SMI_IQ_INST(2, OFF_2, WIDTH_2, 5'b0, iq_err_sink[2])
    `SMI_IQ_INST(3, OFF_3, WIDTH_3, 5'b0, iq_err_sink[3])
    `SMI_IQ_INST(4, OFF_4, WIDTH_4, 5'b0, iq_err_sink[4])
    `SMI_IQ_INST(5, OFF_5, WIDTH_5, 5'b0, iq_err_sink[5])
    `SMI_IQ_INST(6, OFF_6, WIDTH_6, 5'b0, iq_err_sink[6])
    `SMI_IQ_INST(7, OFF_7, WIDTH_7, 5'b0, iq_err_sink[7])
    `SMI_IQ_INST(8, OFF_8, WIDTH_8, 5'b0, iq_err_sink[8])
    
    // Final Verification Probe for FPADD Data Integrity (Local variables only)
    always @(posedge clk) begin
        if (iq_wri_vld[8]) begin
            $display("[HW_DEBUG] SMI_TOP saw IQ[8] VLD! Data from TotalBus: %h at OFF:%0d", iq_wri_data_all[OFF_8 +: WIDTH_8], OFF_8);
        end
    end
    
    wire [5:0] crd_stb_iq_i, crd_stbaxi_iq_i, crd_ldb_iq_i, crd_ldbaxi_iq_i;
    assign crd_stb_iq_i = {i_crd_stb[1],i_crd_stb[5:2]};
    assign crd_stbaxi_iq_i = {i_crd_stbaxi[1],i_crd_stbaxi[5:2]};
    assign crd_ldb_iq_i = {i_crd_ldb[1],i_crd_ldb[5:2]};
    assign crd_ldbaxi_iq_i = {i_crd_ldbaxi[1],i_crd_ldbaxi[5:2]};

    // v11 (2026-11-03 G.5): queen 输入信用包（remap 后，对拍 dbg_smi_crd_ldb/ldbaxi 链末端）
    (* mark_debug = "true", keep = "true" *) wire [11:0] dbg_smi_crd_iq_27_26;
    assign dbg_smi_crd_iq_27_26 = {crd_ldbaxi_iq_i, crd_ldb_iq_i};

    // v12 (2026-11-04 §37): C1 判别镜像——q27 写口 {vld, addr[8:0], data[12:0]}。
    // 抓到写口 wri_data==0 = C1 实锤（SGDMA 下载腐蚀）；首写晚于 start_new = C2（refill 竞争）。
    // 形态同 dbg_smi_crd_iq_27_26 / dbg_smi_iq_wri_vld_68_70：smi_top 级 mark_debug wire
    // 直拍功能总线（inst_queen 模块内镜像 3666/3670 两连被扫，见 verdict doc K.0）。
    (* mark_debug = "true", keep = "true" *) wire [22:0] dbg_smi_iq27_wri;
    assign dbg_smi_iq27_wri = {iq_wri_vld[27],
                               iq_wri_addr[27*SMI_IQ_WRI_ADDR_WIDTH +: SMI_IQ_WRI_ADDR_WIDTH],
                               iq_wri_data_all[OFF_27 +: 13]};

    `SMI_IQ_INST(9, OFF_9, WIDTH_9, 5'b0, iq_err_sink[9])
    `SMI_IQ_INST(10, OFF_10, WIDTH_10, 5'b0, iq_err_sink[10])
    `SMI_IQ_INST(11, OFF_11, WIDTH_11, 5'b0, iq_err_sink[11])
    `SMI_IQ_INST(12, OFF_12, WIDTH_12, 5'b0, iq_err_sink[12])
    `SMI_IQ_INST(13, OFF_13, WIDTH_13, 5'b0, iq_err_sink[13])
    `SMI_IQ_INST(14, OFF_14, WIDTH_14, 5'b0, iq_err_sink[14])
    `SMI_IQ_INST(15, OFF_15, WIDTH_15, 5'b0, iq_err_sink[15])
    `SMI_IQ_INST(16, OFF_16, WIDTH_16, 5'b0, iq_err_sink[16])
    `SMI_IQ_INST(17, OFF_17, WIDTH_17, 5'b0, iq_err_sink[17])
    `SMI_IQ_INST(18, OFF_18, WIDTH_18, 5'b0, iq_err_sink[18])
    `SMI_IQ_INST(19, OFF_19, WIDTH_19, 5'b0, iq_err_sink[19])
    `SMI_IQ_INST(20, OFF_20, WIDTH_20, 5'b0, iq_err_sink[20])
    `SMI_IQ_INST(21, OFF_21, WIDTH_21, 5'b0, iq_err_sink[21])
    `SMI_IQ_INST(22, OFF_22, WIDTH_22, 5'b0, iq_err_sink[22])
    `SMI_IQ_INST(23, OFF_23, WIDTH_23, 5'b0, iq_err_sink[23])
    `SMI_IQ_LSU_INST(24, OFF_24, WIDTH_24, crd_stb_iq_i,     err_stb,    iq_outstanding_24)
    `SMI_IQ_LSU_INST(25, OFF_25, WIDTH_25, crd_stbaxi_iq_i,  err_stbaxi, iq_outstanding_25)
    `SMI_IQ_LSU_INST(26, OFF_26, WIDTH_26, crd_ldb_iq_i,     err_ldb,    iq_outstanding_26)
    `SMI_IQ_LSU_INST(27, OFF_27, WIDTH_27, crd_ldbaxi_iq_i,  err_ldbaxi, iq_outstanding_27)
    
    genvar idx;
    generate
        for (idx = 28; idx <= 66; idx = idx + 1) begin : gen_iq
            localparam [31:0] B_OFF = OFF_28 + (idx - 28) * WIDTH_RtoVR;
            smi_iq #(
                .PARA_IQ_ID(idx), .SMI_IQ_AMOUNT(SMI_IQ_CNT), .WR_DATA_WIDTH(32),
                .INSTQ_DEPTH(SMI_IQ_INSTQ_DEPTH)
            ) u_iq (
                .clk(clk), .rst_n(smi_rst_n),
                .cru_o(iq_cru_o[idx]), .inst_id(iq_inst_id[idx]), .inst_rdy(iq_inst_rdy_unused[idx]),
                .inst_rdy_in(ir_ready_bus), .inst_jump_in(32'h0),
                .rdi_start(csr_rdi_start && rdi_active_en[idx]), .rdi_iqsid(csr_rdi_iqsid),
                .rdi_done(rdi_done_dispatch[idx]), .rdi_iqeid(rdi_iqeid[idx*2 +: 2]),
                .wri_vld(iq_wri_vld[idx]), .wri_addr(iq_wri_addr[idx*SMI_IQ_WRI_ADDR_WIDTH +: SMI_IQ_WRI_ADDR_WIDTH]),
                .wri_data(iq_wri_data_all[B_OFF +: WIDTH_RtoVR]),
                .wra_data(32'b0), .wra_vld(1'b0), .wra_start(1'b0), .wra_end(1'b0), .wra_iqsid(2'b0),
                .wra_full(iq_wra_full[idx]),
                .wrd_vld(1'b0), .wrd_data(32'b0),
                .wrd_full(iq_wrd_full[idx]),
                .keep_i(iq_keep_bus[idx]),
                .f2_patch_b(f2_patch_b_bus[idx*40 +: 40]),
                .f2_patch_zp(f2_patch_zp_bus[idx*40 +: 40]),
                .f2_patch_scale(f2_patch_scale_bus[idx*40 +: 40]),
                .f2_patch_store(f2_patch_store_bus[idx*40 +: 40]),
                .f2_phase_mode(ctrl_f2_phase_mode),
                .f2_bank_patch(f2_bank_patch_bus[idx*16 +: 16]),
                .f2_acc_mode(ctrl_f2_acc_mode),
                .err_detail(iq_err_detail_flat[idx*3 +: 3]),
                .dbg_req_hold_o(iq_f1_hold[idx]),
                .crd_i(5'b0), .err(iq_err_sink[idx]),
                // F2 fix #1 (2026-11-17): bit#3 回归——本 generate 与 68-70 bridge generate
                //   未接 .drain_idle（仅两宏补了），iq_drain_bus[28:66]/[68:70] 无驱动，
                //   综合绑 0 → WAIT_DRAIN 的 w_f2_drain_all 恒差这几位 → keep=1+LOOP>1
                //   首个含 28-66/68-70 活跃 lane 的 stage 进 drain_wait 永锁（板测
                //   B/D 组 stage_2 挂死，ILA 全静息签名）。补齐连接即修复。
                .drain_idle(iq_drain_bus[idx])
            );
        end
    endgenerate

    // VIN/VOUT retain the architectural 48-bit packed IQ slot. Their CODE
    // uses bits [5:0]; bit 6 is reserved so dispatcher offsets stay unchanged.
    genvar bridge_idx;
    generate
        for (bridge_idx = 68; bridge_idx <= 70; bridge_idx = bridge_idx + 1) begin : gen_iq_bridge
            localparam [31:0] B_OFF = OFF_28 + (bridge_idx - 28) * WIDTH_RtoVR;
            smi_iq #(
                .PARA_IQ_ID(bridge_idx), .SMI_IQ_AMOUNT(SMI_IQ_CNT), .WR_DATA_WIDTH(32),
                .INSTQ_DEPTH(SMI_IQ_INSTQ_DEPTH)
            ) u_iq (
                .clk(clk), .rst_n(smi_rst_n),
                .cru_o(iq_cru_o[bridge_idx]), .inst_id(iq_inst_id[bridge_idx]), .inst_rdy(iq_inst_rdy_unused[bridge_idx]),
                .inst_rdy_in(ir_ready_bus), .inst_jump_in(32'h0),
                .rdi_start(csr_rdi_start && rdi_active_en[bridge_idx]), .rdi_iqsid(csr_rdi_iqsid),
                .rdi_done(rdi_done_dispatch[bridge_idx]), .rdi_iqeid(rdi_iqeid[bridge_idx*2 +: 2]),
                .wri_vld(iq_wri_vld[bridge_idx]),
                .wri_addr(iq_wri_addr[bridge_idx*SMI_IQ_WRI_ADDR_WIDTH +: SMI_IQ_WRI_ADDR_WIDTH]),
                .wri_data(iq_wri_data_all[B_OFF +: WIDTH_RtoVR]),
                .wra_data(32'b0), .wra_vld(1'b0), .wra_start(1'b0), .wra_end(1'b0), .wra_iqsid(2'b0),
                .wra_full(iq_wra_full[bridge_idx]),
                .wrd_vld(1'b0), .wrd_data(32'b0),
                .wrd_full(iq_wrd_full[bridge_idx]),
                .keep_i(iq_keep_bus[bridge_idx]),
                .f2_patch_b(f2_patch_b_bus[bridge_idx*40 +: 40]),
                .f2_patch_zp(f2_patch_zp_bus[bridge_idx*40 +: 40]),
                .f2_patch_scale(f2_patch_scale_bus[bridge_idx*40 +: 40]),
                .f2_patch_store(f2_patch_store_bus[bridge_idx*40 +: 40]),
                .f2_phase_mode(ctrl_f2_phase_mode),
                .f2_bank_patch(f2_bank_patch_bus[bridge_idx*16 +: 16]),
                .f2_acc_mode(ctrl_f2_acc_mode),
                .err_detail(iq_err_detail_flat[bridge_idx*3 +: 3]),
                .dbg_req_hold_o(iq_f1_hold[bridge_idx]),
                .crd_i(5'b0), .err(iq_err_sink[bridge_idx]),
                // F2 fix #1 (2026-11-17): 同上——bridge generate 补 .drain_idle 连接
                .drain_idle(iq_drain_bus[bridge_idx])
            );
        end
    endgenerate

    // IQ67 is reserved_out_39; IQ71-91 have no consumer.
    // Keep all architectural, debug, and completion buses fully driven.
    genvar stub_idx;
    generate
        for (stub_idx = 67; stub_idx <= 91; stub_idx = stub_idx + 1) begin : gen_iq_stub
            if ((stub_idx == 67) || (stub_idx >= 71)) begin : gen_reserved
                assign iq_cru_o[stub_idx]           = 137'd0;
                assign iq_inst_id[stub_idx]         = 6'd0;
                assign iq_inst_rdy_unused[stub_idx] = 1'b0;
                assign rdi_done_dispatch[stub_idx]  = 1'b0;
                assign rdi_iqeid[stub_idx*2 +: 2]   = 2'd0;
                assign iq_wra_full[stub_idx]        = 1'b0;
                assign iq_wrd_full[stub_idx]        = 1'b0;
                assign iq_err_sink[stub_idx]        = 1'b0;
                assign iq_err_detail_flat[stub_idx*3 +: 3] = 3'b000;
                assign iq_f1_hold[stub_idx]         = 1'b0;
                // F2 fix: stub lane 恒"未排空"（IQ_EN 掩码已禁其激活，防御性绑 0）
                assign iq_drain_bus[stub_idx]      = 1'b0;
            end
        end
    endgenerate

    `SMI_IQ_LSU_INST(92, OFF_92, WIDTH_92, crd_ds_iq_i, err_ds, iq_outstanding_92)
    `SMI_IQ_INST(93, OFF_93, WIDTH_93, 5'b0, err_ds_t)

    // LSU IQ: delay rdi_done until outstanding_inst_num drains to zero
    smi_iq_lsu_complete u_lsu_complete_24 (
        .clk(clk), .rst_n(smi_rst_n),
        .rdi_done_dispatch(rdi_done_dispatch[24]),
        .outstanding_inst_num(iq_outstanding_24),
        .rdi_done_out(rdi_done_bus[24])
    );
    smi_iq_lsu_complete u_lsu_complete_25 (
        .clk(clk), .rst_n(smi_rst_n),
        .rdi_done_dispatch(rdi_done_dispatch[25]),
        .outstanding_inst_num(iq_outstanding_25),
        .rdi_done_out(rdi_done_bus[25])
    );
    smi_iq_lsu_complete u_lsu_complete_26 (
        .clk(clk), .rst_n(smi_rst_n),
        .rdi_done_dispatch(rdi_done_dispatch[26]),
        .outstanding_inst_num(iq_outstanding_26),
        .rdi_done_out(rdi_done_bus[26])
    );
    smi_iq_lsu_complete u_lsu_complete_27 (
        .clk(clk), .rst_n(smi_rst_n),
        .rdi_done_dispatch(rdi_done_dispatch[27]),
        .outstanding_inst_num(iq_outstanding_27),
        .rdi_done_out(rdi_done_bus[27])
    );
    smi_iq_lsu_complete u_lsu_complete_92 (
        .clk(clk), .rst_n(smi_rst_n),
        .rdi_done_dispatch(rdi_done_dispatch[92]),
        .outstanding_inst_num(iq_outstanding_92),
        .rdi_done_out(rdi_done_bus[92])
    );

    genvar gi_rdi_done;
    generate
        for (gi_rdi_done = 0; gi_rdi_done < SMI_IQ_CNT; gi_rdi_done = gi_rdi_done + 1) begin : gen_rdi_done_bypass
            if ((gi_rdi_done != 24) && (gi_rdi_done != 25) && (gi_rdi_done != 26) &&
                (gi_rdi_done != 27) && (gi_rdi_done != 92)) begin : gen_rdi_done_bypass_lane
                assign rdi_done_bus[gi_rdi_done] = rdi_done_dispatch[gi_rdi_done];
            end
        end
    endgenerate

    // DS_T CRI (declare before u_ds_t — avoid implicit wire; TB may force ds_t_cri_r)
    reg [4:0] ds_t_cri_r;

    // --- DS_T Integration (AIACC ISA v0.4.19 SMI_DS_T) ---
    smi_ds_t u_ds_t (
        .clk(clk),
        .rst_n(smi_rst_n),
        .i_crd_shiftdn(i_crd_shiftdn),
        .cri_ds_t(ds_t_cri_r),
        // F2 fix #4 (2026-11-18): scrub leftover pair-session state on lane14 launch.
        // ds_t is lane14's data source (wrd path), so its session lifecycle is tied to
        // lane14's program refires, not to the CRI bus in general.
        .session_abort(csr_rdi_start && rdi_active_en[14]),
        .data_out(ds_t_data_out),
        .data_out_vld(ds_t_data_vld),
        .inst_done(ds_t_inst_done)
    );


    // ==========================================================================
    // CRU Interface Mapping (To SMC.sv)
    // ==========================================================================

    // CRU outputs: registered on posedge clk (async rst_n), 1-cycle after IQ bus
    reg `W_RANGE(`CRU_INTADD_W)           o_cru_intadd_r;
    reg `W_RANGE(`CRU_INT8TOFP16_W)       o_cru_int8tofp16_r;
    reg `W_RANGE(`CRU_FP16MUL_W)          o_cru_fp16mul_r;
    reg `W_RANGE(`CRU_FP16MUL_S0123_W)    o_cru_fp16mul_s0123_r;
    reg `W_RANGE(`CRU_FP16MUL_S4567_W)    o_cru_fp16mul_s4567_r;
    reg `W_RANGE(`CRU_FP32ADDTREE5TO1_W)  o_cru_fp32addtree5to1_r;
    reg `W_RANGE(`CRU_FP32ADDTREE8TO1_W)  o_cru_fp32addtree8to1_r;
    reg `W_RANGE(`CRU_FPMUL_W)            o_cru_fpmul_r;
    reg `W_RANGE(`CRU_FPADD_W)            o_cru_fpadd_r;
    reg `W_RANGE(`CRU_FPTOFP_W)           o_cru_fptofp_r;
    reg `W_RANGE(`CRU_INTTOINT_W)         o_cru_inttoint_r;
    reg `W_RANGE(`CRU_FPTOINT_W)          o_cru_fptoint_r;
    reg `W_RANGE(`CRU_INTTOFP_W)          o_cru_inttofp_r;
    reg `W_RANGE(`CRU_LOGIC_W)            o_cru_logic_r;
    reg `W_RANGE(`CRU_SHIFTUP_IQ_W)       o_cru_shiftup_r;
    reg `W_RANGE(`CRU_SHIFTDN_CTRL_W)       o_cru_shiftdn_r;
    reg `W_RANGE(`CRU_URRD_W)             o_cru_urrd0_r;
    reg `W_RANGE(`CRU_URRD_W)             o_cru_urrd1_r;
    reg `W_RANGE(`CRU_URRD_W)             o_cru_urrd2_r;
    reg `W_RANGE(`CRU_URRD_W)             o_cru_urrd3_r;
    reg `W_RANGE(`CRU_URWR_W)             o_cru_urwr0_r;
    reg `W_RANGE(`CRU_URWR_W)             o_cru_urwr1_r;
    reg `W_RANGE(`CRU_URWR_W)             o_cru_urwr2_r;
    reg `W_RANGE(`CRU_URWR_W)             o_cru_urwr3_r;
    reg `W_RANGE(`CRU_STB_W)              o_cru_stb_r;
    reg `W_RANGE(`CRU_STB_AXI_W)          o_cru_stb_axi_r;
    reg `W_RANGE(`CRU_LDB_W)              o_cru_ldb_r;
    reg `W_RANGE(`CRU_LDB_AXI_W)          o_cru_ldb_axi_r;
    reg `W_RANGE(`CRU_RTOVR_W)            o_cru_rtovr_r;
    reg `W_RANGE(`CRU_DS_W)               o_cru_ds_r;
    reg `W_RANGE(`CRU_VIN_W)              o_cru_vin0_r;
    reg `W_RANGE(`CRU_VIN_W)              o_cru_vin1_r;
    reg `W_RANGE(`CRU_VOUT_W)             o_cru_vout0_r;
    integer cru_rtovr_i;
    assign o_cru_intadd           = o_cru_intadd_r;
    assign o_cru_int8tofp16       = o_cru_int8tofp16_r;
    assign o_cru_fp16mul          = o_cru_fp16mul_r;
    assign o_cru_fp16mul_s0123    = o_cru_fp16mul_s0123_r;
    assign o_cru_fp16mul_s4567    = o_cru_fp16mul_s4567_r;
    assign o_cru_fp32addtree5to1  = o_cru_fp32addtree5to1_r;
    assign o_cru_fp32addtree8to1  = o_cru_fp32addtree8to1_r;
    assign o_cru_fpmul            = o_cru_fpmul_r;
    assign o_cru_fpadd            = o_cru_fpadd_r;
    assign o_cru_fptofp           = o_cru_fptofp_r;
    assign o_cru_inttoint         = o_cru_inttoint_r;
    assign o_cru_fptoint          = o_cru_fptoint_r;
    assign o_cru_inttofp          = o_cru_inttofp_r;
    assign o_cru_logic            = o_cru_logic_r;
    assign o_cru_shiftup          = o_cru_shiftup_r;
    assign o_cru_shiftdn          = o_cru_shiftdn_r;
    assign o_cru_urrd0            = o_cru_urrd0_r;
    assign o_cru_urrd1            = o_cru_urrd1_r;
    assign o_cru_urrd2            = o_cru_urrd2_r;
    assign o_cru_urrd3            = o_cru_urrd3_r;
    assign o_cru_urwr0            = o_cru_urwr0_r;
    assign o_cru_urwr1            = o_cru_urwr1_r;
    assign o_cru_urwr2            = o_cru_urwr2_r;
    assign o_cru_urwr3            = o_cru_urwr3_r;
    assign o_cru_stb              = o_cru_stb_r;
    assign o_cru_stb_axi          = o_cru_stb_axi_r;
    assign o_cru_ldb              = o_cru_ldb_r;
    assign o_cru_ldb_axi          = o_cru_ldb_axi_r;
    assign o_cru_rtovr            = o_cru_rtovr_r;
    assign o_cru_ds               = o_cru_ds_r;
    assign o_cru_vin0             = o_cru_vin0_r;
    assign o_cru_vin1             = o_cru_vin1_r;
    assign o_cru_vout0            = o_cru_vout0_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_cru_intadd_r           <= {`CRU_INTADD_W{1'b0}};
            o_cru_int8tofp16_r       <= {`CRU_INT8TOFP16_W{1'b0}};
            o_cru_fp16mul_r          <= {`CRU_FP16MUL_W{1'b0}};
            o_cru_fp16mul_s0123_r    <= {`CRU_FP16MUL_S0123_W{1'b0}};
            o_cru_fp16mul_s4567_r    <= {`CRU_FP16MUL_S4567_W{1'b0}};
            o_cru_fp32addtree5to1_r  <= {`CRU_FP32ADDTREE5TO1_W{1'b0}};
            o_cru_fp32addtree8to1_r  <= {`CRU_FP32ADDTREE8TO1_W{1'b0}};
            o_cru_fpmul_r            <= {`CRU_FPMUL_W{1'b0}};
            o_cru_fpadd_r            <= {`CRU_FPADD_W{1'b0}};
            o_cru_fptofp_r           <= {`CRU_FPTOFP_W{1'b0}};
            o_cru_inttoint_r         <= {`CRU_INTTOINT_W{1'b0}};
            o_cru_fptoint_r          <= {`CRU_FPTOINT_W{1'b0}};
            o_cru_inttofp_r          <= {`CRU_INTTOFP_W{1'b0}};
            o_cru_logic_r            <= {`CRU_LOGIC_W{1'b0}};
            o_cru_shiftup_r          <= {`CRU_SHIFTUP_IQ_W{1'b0}};
            o_cru_shiftdn_r          <= {`CRU_SHIFTDN_CTRL_W{1'b0}};
            o_cru_urrd0_r            <= {`CRU_URRD_W{1'b0}};
            o_cru_urrd1_r            <= {`CRU_URRD_W{1'b0}};
            o_cru_urrd2_r            <= {`CRU_URRD_W{1'b0}};
            o_cru_urrd3_r            <= {`CRU_URRD_W{1'b0}};
            o_cru_urwr0_r            <= {`CRU_URWR_W{1'b0}};
            o_cru_urwr1_r            <= {`CRU_URWR_W{1'b0}};
            o_cru_urwr2_r            <= {`CRU_URWR_W{1'b0}};
            o_cru_urwr3_r            <= {`CRU_URWR_W{1'b0}};
            o_cru_stb_r              <= {`CRU_STB_W{1'b0}};
            o_cru_stb_axi_r          <= {`CRU_STB_AXI_W{1'b0}};
            o_cru_ldb_r              <= {`CRU_LDB_W{1'b0}};
            o_cru_ldb_axi_r          <= {`CRU_LDB_AXI_W{1'b0}};
            o_cru_rtovr_r            <= {`CRU_RTOVR_W{1'b0}};
            o_cru_ds_r               <= {`CRU_DS_W{1'b0}};
            ds_t_cri_r               <= 5'b0;
            o_cru_vin0_r             <= {`CRU_VIN_W{1'b0}};
            o_cru_vin1_r             <= {`CRU_VIN_W{1'b0}};
            o_cru_vout0_r            <= {`CRU_VOUT_W{1'b0}};
        end else begin
            o_cru_intadd_r           <= iq_inst_vld[0]  ? iq_inst[0][`CRU_INTADD_W-1:0] : {`CRU_INTADD_W{1'b0}};
            o_cru_int8tofp16_r       <= iq_inst_vld[1]  ? iq_inst[1][`CRU_INT8TOFP16_W-1:0] : {`CRU_INT8TOFP16_W{1'b0}};
            o_cru_fp16mul_r          <= iq_inst_vld[2]  ? iq_inst[2][`CRU_FP16MUL_W-1:0] : {`CRU_FP16MUL_W{1'b0}};
            o_cru_fp16mul_s0123_r    <= iq_inst_vld[3]  ? iq_inst[3][`CRU_FP16MUL_S0123_W-1:0] : {`CRU_FP16MUL_S0123_W{1'b0}};
            o_cru_fp16mul_s4567_r    <= iq_inst_vld[4]  ? iq_inst[4][`CRU_FP16MUL_S4567_W-1:0] : {`CRU_FP16MUL_S4567_W{1'b0}};
            o_cru_fp32addtree5to1_r  <= iq_inst_vld[5]  ? iq_inst[5][`CRU_FP32ADDTREE5TO1_W-1:0] : {`CRU_FP32ADDTREE5TO1_W{1'b0}};
            o_cru_fp32addtree8to1_r  <= iq_inst_vld[6]  ? iq_inst[6][`CRU_FP32ADDTREE8TO1_W-1:0] : {`CRU_FP32ADDTREE8TO1_W{1'b0}};
            o_cru_fpmul_r            <= iq_inst_vld[7]  ? iq_inst[7][`CRU_FPMUL_W-1:0] : {`CRU_FPMUL_W{1'b0}};
            o_cru_fpadd_r            <= iq_inst_vld[8]  ? iq_inst[8][`CRU_FPADD_W-1:0] : {`CRU_FPADD_W{1'b0}};
            o_cru_fptofp_r           <= iq_inst_vld[9]  ? iq_inst[9][`CRU_FPTOFP_W-1:0] : {`CRU_FPTOFP_W{1'b0}};
            o_cru_inttoint_r         <= iq_inst_vld[10] ? iq_inst[10][`CRU_INTTOINT_W-1:0] : {`CRU_INTTOINT_W{1'b0}};
            o_cru_fptoint_r          <= iq_inst_vld[11] ? iq_inst[11][`CRU_FPTOINT_W-1:0] : {`CRU_FPTOINT_W{1'b0}};
            o_cru_inttofp_r          <= iq_inst_vld[12] ? iq_inst[12][`CRU_INTTOFP_W-1:0] : {`CRU_INTTOFP_W{1'b0}};
            o_cru_logic_r            <= iq_inst_vld[13] ? iq_inst[13][`CRU_LOGIC_W-1:0] : {`CRU_LOGIC_W{1'b0}};
            o_cru_shiftup_r          <= iq_inst_vld[14] ? iq_inst[14][`CRU_SHIFTUP_IQ_W-1:0] : {`CRU_SHIFTUP_IQ_W{1'b0}};
            o_cru_shiftdn_r          <= iq_inst_vld[15] ? iq_inst[15][`CRU_SHIFTDN_CTRL_W-1:0] : {`CRU_SHIFTDN_CTRL_W{1'b0}};
            o_cru_urrd0_r            <= iq_inst_vld[16] ? iq_inst[16][`CRU_URRD_W-1:0] : {`CRU_URRD_W{1'b0}};
            o_cru_urrd1_r            <= iq_inst_vld[17] ? iq_inst[17][`CRU_URRD_W-1:0] : {`CRU_URRD_W{1'b0}};
            o_cru_urrd2_r            <= iq_inst_vld[18] ? iq_inst[18][`CRU_URRD_W-1:0] : {`CRU_URRD_W{1'b0}};
            o_cru_urrd3_r            <= iq_inst_vld[19] ? iq_inst[19][`CRU_URRD_W-1:0] : {`CRU_URRD_W{1'b0}};
            o_cru_urwr0_r            <= iq_inst_vld[20] ? iq_inst[20][`CRU_URWR_W-1:0] : {`CRU_URWR_W{1'b0}};
            o_cru_urwr1_r            <= iq_inst_vld[21] ? iq_inst[21][`CRU_URWR_W-1:0] : {`CRU_URWR_W{1'b0}};
            o_cru_urwr2_r            <= iq_inst_vld[22] ? iq_inst[22][`CRU_URWR_W-1:0] : {`CRU_URWR_W{1'b0}};
            o_cru_urwr3_r            <= iq_inst_vld[23] ? iq_inst[23][`CRU_URWR_W-1:0] : {`CRU_URWR_W{1'b0}};
            o_cru_stb_r              <= iq_inst_vld[24] ? iq_inst[24][`CRU_STB_W-1:0] : {`CRU_STB_W{1'b0}};
            o_cru_stb_axi_r          <= iq_inst_vld[25] ? iq_inst[25][`CRU_STB_AXI_W-1:0] : {`CRU_STB_AXI_W{1'b0}};
            o_cru_ldb_r              <= iq_inst_vld[26] ? iq_inst[26][`CRU_LDB_W-1:0] : {`CRU_LDB_W{1'b0}};
            o_cru_ldb_axi_r          <= iq_inst_vld[27] ? iq_inst[27][`CRU_LDB_AXI_W-1:0] : {`CRU_LDB_AXI_W{1'b0}};
            o_cru_ds_r               <= iq_inst_vld[92] ? iq_inst[92][`CRU_DS_W-1:0] : {`CRU_DS_W{1'b0}};
            ds_t_cri_r               <= iq_inst_vld[93] ? iq_inst[93][`CRI_DS_T_W-1:0] : {`CRI_DS_T_W{1'b0}};
            o_cru_vin0_r             <= iq_inst_vld[68] ? iq_inst[68][`CRU_VIN_W-1:0] : {`CRU_VIN_W{1'b0}};
            o_cru_vin1_r             <= iq_inst_vld[69] ? iq_inst[69][`CRU_VIN_W-1:0] : {`CRU_VIN_W{1'b0}};
            o_cru_vout0_r            <= iq_inst_vld[70] ? iq_inst[70][`CRU_VOUT_W-1:0] : {`CRU_VOUT_W{1'b0}};
            for (cru_rtovr_i = 0; cru_rtovr_i < 40; cru_rtovr_i = cru_rtovr_i + 1)
                o_cru_rtovr_r[cru_rtovr_i*`RTOVR_BITS_PER_OUT +: `RTOVR_BITS_PER_OUT] <=
                    iq_inst_vld[28+cru_rtovr_i] ? iq_inst[28+cru_rtovr_i][`RTOVR_BITS_PER_OUT-1:0] : {`RTOVR_BITS_PER_OUT{1'b0}};
        end
    end

    // [CP4_GRAD]    // CP4: Graduation (SMI -> SMC)
    always @(posedge clk) begin
        if (o_cru_fpadd[0]) begin // vld bit for FPADD
            $display("[SMI_TOP] %t | CP4: SMI-EXIT [Graduation] | CODE=%h (vld=%b, prec=%b, sub=%b, smc_id=%h)", 
                     $time, o_cru_fpadd, o_cru_fpadd[0], o_cru_fpadd[1], o_cru_fpadd[4], o_cru_fpadd[9:5]);
        end
    end

endmodule
