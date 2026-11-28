
/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
** File name:  smi_ctrl_regs.v                                               **
** Designer :  AI-Assisted                                                   **
******************************************************************************
** Module Description:                                                       **
** SMI_CTRL_REGS - SMI Control Register Bank (AIACC ISA v0.4.19 §5.4.2.1).   **
**                                                                           **
** Register Map:                                                             **
**   0x000 (cfg):         cfg_en[0], cfg_rst[1]                             **
**   0x004 (int):         intr[0], int_err[1], int_clr[7],                  **
**                        intid_hw[15:8], intid_sw[23:16]                    **
**   0x008 (smc_id):      SMC ID shift chain (WO)                           **
**   0x010-0x01C:         smi_iq_en0..3                                      **
**   0x020 (smi_iq_start): smi_iq_sid[9:8], smi_iq_start[0] WU               **
**   0x024 (smi_iq_done):  smi_iq_eid[9:8], smi_iq_done[0]                  **
**   0x02C-0x030:          v13 ⑦ per-sid IQ beat 计数 {sid1,sid0}/{sid3,sid2} **
**   0x034-0x054:          v13 ⑧ err 三路位图 inorder/underflow/invalid 各 3 字**
**   0x058-0x07C,0x084-0x0B8: v13 ⑦b per-lane commit 计数 24 字×4 lane×7b    **
**   0x080 (rtl_version):  RTL version RO (extension)                        **
******************************************************************************
** Revision        Date            By               Reason                  **
** ------------   ------------   ------------      ------------            **
**     1.0         2026-03-09     AI-Assisted        Creation               **
**     2.0         2026-06-10     AI-Assisted        v0.4.19 alignment       **
******************************************************************************
******************************************************************************
** This file has been provided pursuant to a License Agreement containing   **
** restrictions on its use. This data contains valuable trade secrets       **
** and proprietary information of InchiTech and is protected                **
*****************************************************************************/
// $Revision: 2.0 $

`timescale 1ns/1ps

module smi_ctrl_regs #(
    parameter PARAM_SMC_NUM      = 4,
    parameter PARAM_SMC_ID_W     = 5,
    parameter PARAM_SMI_IQ_CNT   = 128,
    parameter [31:0] PARAM_RTL_VERSION = 32'h0004_2200
) (/*AUTOARG*/
/******************************************************** INPUTS **************************************************************/
    input  wire                          clk,
    input  wire                          rst_n,

    input  wire [3:0]                    cfg_reg_we,   // per-lane strobes: lane k -> word @{cfg_reg_addr[11:4],k}
    input  wire [11:0]                   cfg_reg_addr,
    input  wire [127:0]                  cfg_wdata,

    input  wire                          ir_err_in,
    // v11 (2026-11-03 §35): 五 LSU queen err 解沉——逐位粘滞可读（修复④）
    //   [0]=stb(24) [1]=stbaxi(25) [2]=ldb(26) [3]=ldbaxi(27) [4]=ds(92)
    input  wire [4:0]                    queen_err_in,
    // v13 (2026-11-05 §44): 判别计数与三路 err 位图直读
    //   ⑦  sid_beat_cnt  = dispatcher 4×16b per-sid IQ beat 计数（sid0 在 [15:0]）
    //   ⑦b q_addr_cnt    = dispatcher 94×7b per-lane commit 计数 flatten（7b = WRI_ADDR_WIDTH-2 硬编）
    //   ⑧  err_*_map     = dly_queen 三路粘滞 err 位图（非信用 lane 恒 0）
    input  wire [63:0]                   sid_beat_cnt,
    input  wire [PARAM_SMI_IQ_CNT*7-1:0] q_addr_cnt,
    input  wire [PARAM_SMI_IQ_CNT-1:0]   err_inorder_map,
    input  wire [PARAM_SMI_IQ_CNT-1:0]   err_underflow_map,
    input  wire [PARAM_SMI_IQ_CNT-1:0]   err_invalid_map,
    input  wire [PARAM_SMI_IQ_CNT-1:0]   rdi_done_bus,
    input  wire [PARAM_SMI_IQ_CNT*2-1:0] rdi_iqeid_bus,
    // F2 fix (2026-11-16): per-lane 引擎侧静息（dly FIFO 空+FSM 归位+信用 lane 在途 0）
    //   —— 迭代重发的排空安全门，见 WAIT_DRAIN
    input  wire [PARAM_SMI_IQ_CNT-1:0]   rdi_drain_bus,

/******************************************************** OUTPUTS *************************************************************/
    output wire                          cfg_en,
    output reg                           cfg_rst_pulse,
    output reg  [127:0]                  iq_en_bus,
    output reg  [127:0]                  rdi_active_en,

    output reg  [1:0]                    rdi_iqsid,
    output reg                           rdi_start,

    output wire                          intr_out,

    output wire [PARAM_SMC_ID_W-1:0]     smc_id_out,
    output reg                           smc_id_valid,

    output wire                          axi_addr_clr,
    output wire [127:0]                  cfg_rdata,
    // F1 (2026-11-15): per-lane keep 位图直出 smi_top → inst_queen.keep_i
    output wire [PARAM_SMI_IQ_CNT-1:0]   iq_keep_bus,
    // F2 (2026-11-15): 硬件 N 循环 iter×stride 补丁积（loop FSM 在本模块 RDI glue；
    //   迭代边界更新，iter=0 全零 → 非循环 launch 位级等价现状）
    output wire [39:0]                   f2_patch_b,
    output wire [39:0]                   f2_patch_zp,
    output wire [39:0]                   f2_patch_scale,
    output wire [39:0]                   f2_patch_store,
    // F2 相位模式（0x108[0]）：iic 位置计数组对齐方式，见 ADDR_F2_CTRL 注释
    output wire                          f2_phase_mode,
    // F2 路线二 (2026-11-20)：bank 窗补丁积（字节单位 = iter×F2_BANK_STRIDE）+ 累加模式位
    output wire [15:0]                   f2_bank_patch,
    output wire                          f2_acc_mode
);

// ============================================================================
// Register Address Decodes
// ============================================================================
localparam ADDR_CFG          = 12'h000;
localparam ADDR_INT          = 12'h004;
localparam ADDR_SMC_ID       = 12'h008;
localparam ADDR_IQ_EN_0      = 12'h010;
localparam ADDR_IQ_EN_1      = 12'h014;
localparam ADDR_IQ_EN_2      = 12'h018;
localparam ADDR_IQ_EN_3      = 12'h01C;
localparam ADDR_SMI_IQ_START = 12'h020;
localparam ADDR_SMI_IQ_DONE  = 12'h024;
localparam ADDR_DIAG_ERR     = 12'h028;   // v11: queen err 粘滞诊断字（修复④）
// v13 (2026-11-05 §44) 判别窗（0x028 语义不动、0x080 RTL_VERSION 不动）
localparam ADDR_SID_BEAT_LO     = 12'h02C;   // ⑦ {sid1, sid0}
localparam ADDR_SID_BEAT_HI     = 12'h030;   // ⑦ {sid3, sid2}
localparam ADDR_ERR_INORDER_0   = 12'h034;   // ⑧ inorder       [31:0]/[63:32]/[93:64]
localparam ADDR_ERR_INORDER_1   = 12'h038;
localparam ADDR_ERR_INORDER_2   = 12'h03C;
localparam ADDR_ERR_UNDERFLOW_0 = 12'h040;   // ⑧ underflow
localparam ADDR_ERR_UNDERFLOW_1 = 12'h044;
localparam ADDR_ERR_UNDERFLOW_2 = 12'h048;
localparam ADDR_ERR_INVALID_0   = 12'h04C;   // ⑧ invalid_issue
localparam ADDR_ERR_INVALID_1   = 12'h050;
localparam ADDR_ERR_INVALID_2   = 12'h054;
// ⑦b per-lane commit 计数：word k = {4'b0, cnt(4k+3), cnt(4k+2), cnt(4k+1), cnt(4k)}（各 7b）
//   words 0-9 @0x058-0x07C；words 10-23 @0x084-0x0B8（跳过 0x080）
localparam ADDR_QACNT_W0        = 12'h058;
localparam ADDR_QACNT_W10       = 12'h084;
// F1 (2026-11-15): IQ_KEEP_MASK @ qacnt 窗内未占字（w16-19=0x09C/0A0/0A4/0A8
// 被 qacnt 占，w20-23=0x0B0-0x0BC 被 qacnt 占；空档 = 0x0E0-0x0EC）。
// 位序 = IQ_EN 同序 bit=lane 管 4 sid；cfg_rst 豁免；复位 0 = v16 行为。
localparam ADDR_IQ_KEEP_0       = 12'h0E0;
localparam ADDR_IQ_KEEP_1       = 12'h0E4;
localparam ADDR_IQ_KEEP_2       = 12'h0E8;
localparam ADDR_IQ_KEEP_3       = 12'h0EC;
localparam ADDR_RTL_VERSION  = 12'h080;
// F2 (2026-11-15): 硬件 N 循环 CSR 段。0x0F0 块全空（qacnt 观测窗 0x058-0x0B8
// 与 KEEP_MASK 0x0E0-0x0EC 均已避让），0x100 = 0x10 块字 0 同样全空（反馈 §7.5 定案）。
localparam ADDR_F2_LOOP         = 12'h0F0;   // [15:0] 循环遍数；1=现状；0 视作 1
localparam ADDR_F2_STRIDE_B     = 12'h0F4;   // 32b
localparam ADDR_F2_STRIDE_ZP    = 12'h0F8;   // 32b
localparam ADDR_F2_STRIDE_SCALE = 12'h0FC;   // 32b
localparam ADDR_F2_STRIDE_STORE = 12'h100;   // 32b
localparam ADDR_F2_STATUS       = 12'h104;   // RO：[15:0]=iter [16]=glue_busy [17]=还有后续迭代 [18]=排空等待中
localparam ADDR_F2_CTRL         = 12'h108;   // RW：[0]=相位模式（0=单launch 65拍流 prologue 豁免 / 1=per-stage 4拍流无豁免）
// F2 路线二 (2026-11-20) bank 窗：0x110 步进 / 0x114 模式位
localparam ADDR_F2_BANK_STRIDE = 12'h110;   // RW：[15:0] bank 区步进（字节单位，须 16B 对齐；0=现行为）
localparam ADDR_F2_ACC_MODE    = 12'h114;   // RW：[0] 0=K-split（b6/b7/清拍不步进，累加/终值定律形态）/ 1=N-rows（b6/b7/清拍随迭代步进）

localparam START_Q_DEPTH     = 4;

// Implemented IQs:
//   0..66  : compute/LSU/UR and 39 active RtoVR outputs
//   67      : reserved RtoVR output 39
//   68..70  : VIN0, VIN1, VOUT0
//   71..91  : reserved/unused
//   92..93 : DS and SMI_DS_T
localparam [127:0] IQ_EN_IMPLEMENTED_MASK =
    128'h0000_0000_3000_0077_FFFF_FFFF_FFFF_FFFF;

localparam [127:0] IQ_EN_IQ_MASK = IQ_EN_IMPLEMENTED_MASK & {
    {(128 - PARAM_SMI_IQ_CNT){1'b0}},
    {PARAM_SMI_IQ_CNT{1'b1}}
};

// ============================================================================
// cfg (0x000)
// ============================================================================
reg        cfg_en_r;

assign cfg_en = cfg_en_r;

// ============================================================================
// int (0x004)
// ============================================================================
reg [7:0]  intid_hw_r;
reg [7:0]  intid_sw_r;
reg        int_err_r;

// v11 (2026-11-03 §35 修复④): queen err 逐位粘滞——ir_err 事件入队不等于 err 可见
// （int_err_r 仅在 int_q_full 时置位，与 queen 信用检查无关；§34.3 "err=0" 因此无效）。
// 本位图把 err_stb/stbaxi/ldb/ldbaxi/ds 五路粘滞到 CSR 0x028，int_clr(wdata_l1[7]) 清零。
reg [4:0]  diag_err_queen_r;

reg        ir_err_in_d1;
wire       ir_err_evt;
wire       intr_ro;
wire       int_q_full;

// F1 (2026-11-15): IQ_KEEP_MASK 128b——模型加载期配置，非 case 态。
//   刻意不进 cfg_rst 清除块（host 时序契约：case 首必发 CFG=0x2 软复位，
//   keep 若被清则被击穿）；硬复位清零。位序 = IQ_EN 同序 bit=lane。
reg [127:0] iq_keep_mask_r;
assign iq_keep_bus = iq_keep_mask_r[PARAM_SMI_IQ_CNT-1:0];

// ============================================================================
// F2 (2026-11-15): 硬件 N 循环 —— LOOP/STRIDE CSR + RDI glue 迭代重发
//   模型：batch_done 且 iter+1 < loop_count 且本次 launch 全部 lane keep=1 时，
//   不置 DONE、不出队、不发 INT，而是 iter++、清 done_bitmap、重发 rdi_start
//   （对下游等同 host 背靠背二次 launch，queen start 队列天然节拍）。
//   迭代 i 补丁 = i×stride（gr_base 已含槽内偏移，只配 stride，host §7.5 定案）；
//   iter=0 全零 → loop_count=1 / 未写 CSR 的 launch 位级等价现状。
//   keep 资格门：keep=0 lane 的 rdi_done 清 r_wr_inst_cnt（F1），复放时
//   w_cur_wr_nonzero=0 永不 done（楔死）——不满足时按单遍完成 = loop=1 行为。
//   cfg_rst 清到默认（LOOP=1/STRIDE=0）：case 首软复位还原现状行为，防跨
//   case 残留 loop_count（与 KEEP_MASK 的豁免相反：keep 是模型加载期配置，
//   loop/stride 是 per-launch 配置）。
// ============================================================================
reg [15:0] f2_loop_cnt_r;
reg [31:0] f2_stride_b_r;
reg [31:0] f2_stride_zp_r;
reg [31:0] f2_stride_scale_r;
reg [31:0] f2_stride_store_r;
reg        f2_phase_mode_r;
reg [15:0] f2_iter_r;
reg [39:0] f2_patch_b_r;
reg [39:0] f2_patch_zp_r;
reg [39:0] f2_patch_scale_r;
reg [39:0] f2_patch_store_r;
// F2 路线二 (2026-11-20)：bank 窗步进/模式位/补丁积
reg  [15:0] f2_bank_stride_r;
reg         f2_acc_mode_r;
reg  [15:0] f2_bank_patch_r;

wire [15:0] w_f2_loop_eff = (f2_loop_cnt_r == 16'd0) ? 16'd1 : f2_loop_cnt_r;
wire [16:0] w_f2_iter_p1  = {1'b0, f2_iter_r} + 17'd1;
wire [16:0] w_f2_loop_eff_x = {1'b0, w_f2_loop_eff};
// 迭代边界一次性更新补丁积（17b×32b 乘法，iter/stride 均准静态）
wire [48:0] w_f2_mul_b  = w_f2_iter_p1 * f2_stride_b_r;
wire [48:0] w_f2_mul_zp = w_f2_iter_p1 * f2_stride_zp_r;
wire [48:0] w_f2_mul_sc = w_f2_iter_p1 * f2_stride_scale_r;
wire [48:0] w_f2_mul_st = w_f2_iter_p1 * f2_stride_store_r;
// 路线二 bank 窗补丁积（17b×16b；补丁值须落在 15b 字节地址域内 = host 布局约束）
wire [32:0] w_f2_mul_bank = w_f2_iter_p1 * f2_bank_stride_r;

assign f2_patch_b     = f2_patch_b_r;
assign f2_patch_zp    = f2_patch_zp_r;
assign f2_patch_scale = f2_patch_scale_r;
assign f2_patch_store = f2_patch_store_r;
assign f2_phase_mode  = f2_phase_mode_r;
assign f2_bank_patch  = f2_bank_patch_r;
assign f2_acc_mode    = f2_acc_mode_r;

assign ir_err_evt  = ir_err_in & ~ir_err_in_d1;
assign intr_ro     = (intid_hw_r != intid_sw_r);
assign int_q_full  = ((intid_hw_r + 8'd1) == intid_sw_r);
assign intr_out    = intr_ro;

// ============================================================================
// smi_iq_done visible regs (0x024)
// ============================================================================
reg [1:0]  rdi_iqsid_r;
reg [1:0]  smi_iq_eid_r;
reg        smi_iq_done_r;

assign axi_addr_clr = smi_iq_done_r;

// ============================================================================
// RDI glue — START queue + batch completion
// ============================================================================
reg [127:0] start_q_en  [0:START_Q_DEPTH-1];
reg [1:0]   start_q_sid [0:START_Q_DEPTH-1];
reg [2:0]   start_cnt;
reg [1:0]   start_rd_ptr;
reg [1:0]   start_wr_ptr;

reg         glue_busy;
reg [127:0] active_en_r;
reg [1:0]   active_sid_r;
reg [PARAM_SMI_IQ_CNT-1:0] done_bitmap;

reg         start_q_full_evt;

wire [PARAM_SMI_IQ_CNT-1:0] active_en_iq;
wire [PARAM_SMI_IQ_CNT-1:0] done_match;
wire [PARAM_SMI_IQ_CNT-1:0] done_bitmap_next;
wire                        batch_done;

assign rdi_active_en = active_en_r;
assign active_en_iq  = active_en_r[PARAM_SMI_IQ_CNT-1:0];

genvar gi;
generate
    for (gi = 0; gi < PARAM_SMI_IQ_CNT; gi = gi + 1) begin : gen_done_match
        assign done_match[gi] = rdi_done_bus[gi]
                             && active_en_r[gi]
                             && (rdi_iqeid_bus[gi*2 +: 2] == active_sid_r);
    end
endgenerate

assign done_bitmap_next = done_bitmap | done_match;
// A batch containing only masked/reserved IQ bits is a valid no-op batch.
// Complete it instead of leaving glue_busy asserted forever.
assign batch_done = glue_busy
                 && ((active_en_iq == {PARAM_SMI_IQ_CNT{1'b0}})
                  || (done_bitmap_next == active_en_iq));

// F2 迭代资格/重发（声明序：置于 glue 信号之后）
//   迭代资格：激活 lane 全部 keep=1（host P2 契约；不满则单遍完成防楔死）
//   fix#5（2026-11-18，bit#5 板测终案）：撤销 mode-1 循环抑制门。原 `!f2_phase_mode_r`
//   是 bit#2 时代保险（防"配好整 case 后切 per-stage 忘清 loop"楔死），但 host 实际流
//   = per-stage 逐 launch + 需要 PHASE=1——mode 1 组计数（无豁免，组=bi%4）才是
//   per-stage 4 拍程序的正确位置计数；mode 0 的 beat0 豁免在 4 拍程序上被 A 拍消耗
//   → 组落后 1 → iter1 补丁 B:+0/zp:+SB/scale:+SZ（板测 G=dequant(X·W0,zp1,scale1)，
//   Gate J 1:1 复现）。现两模式均循环：PHASE 0=整 case 流（beat0=清 bank 豁免拍，
//   组=(bi-1)%4）/ 1=per-stage 流（无豁免，组=bi%4）。防楔死职责移交 host 契约：
//   per-stage 流只在意图迭代时写 LOOP>1。
wire w_f2_keep_all = ((active_en_iq & ~iq_keep_mask_r[PARAM_SMI_IQ_CNT-1:0])
                      == {PARAM_SMI_IQ_CNT{1'b0}});
wire w_f2_loop_more = (w_f2_loop_eff > 16'd1) && (w_f2_iter_p1 < w_f2_loop_eff_x);
wire w_f2_loop_again = glue_busy && batch_done && w_f2_loop_more && w_f2_keep_all;

// F2 fix (2026-11-16): 排空安全重发。
//   根因（板上 loop>1 全形态失效，bit #2）：迭代边界 batch_done = 取指完 +
//   已发射词 credit 清零（lsu_complete），但 dly FIFO 可仍留 cond 停顿词、引擎侧
//   亦无收尾余量——立即重发让下一遍首词（清 bank 拍）在引擎还在跑上一遍尾部时
//   进入，两遍互撕（stride=0 iter0 也坏、F/G 双窗同坏、phase=1 惰性门下 iter0
//   干净即反向证明）。F1 板证 relaunch 是 host µs 级（排空+收尾后）。
//   修复：边界先进 WAIT_DRAIN，等全部激活 lane 引擎侧静息（drain_idle）稳定
//   F2_DRAIN_SETTLE 拍后才重发 rdi_start——与 F1 板证协议在构造上等价。
localparam [9:0] F2_DRAIN_SETTLE = 10'd512;   // ~5.1µs@100MHz，盖过 F1 板证 host 轮询余量
reg        f2_drain_wait_r;
reg  [9:0] f2_drain_cnt_r;
wire w_f2_drain_all = ((rdi_drain_bus & active_en_iq) == active_en_iq);

// ============================================================================
// SMC ID Shift Register (0x008)
// ============================================================================
reg [PARAM_SMC_ID_W-1:0]     smc_id_shift_r [0:PARAM_SMC_NUM-1];
reg [$clog2(PARAM_SMC_NUM):0] smc_id_wr_cnt_r;

assign smc_id_out = smc_id_shift_r[0];

// ============================================================================
// CSR write strobes (2026-11-02 §25 修复)
//   旧实现：cfg_we_rise 边沿守卫 —— 连续两拍各来一次写，第二次必丢（§25 背靠背
//   裸写丢中间字的主犯）；dispatcher 侧另有单字 lane mux（多字拍只写 lane0）与
//   wstrb 盲（填充拍幻影写）。现：dispatcher 已按 wstrb 给出 per-lane strobe，
//   每拍每 lane 独立生效（wrapper 每拍只呈现一次，is_fresh 去重，无需边沿守卫）。
//   单 32b 写行为与旧版完全一致：beat 落在哪个 lane，就写哪个寄存器。
// ============================================================================
wire [31:0] wdata_l0 = cfg_wdata[31:0];
wire [31:0] wdata_l1 = cfg_wdata[63:32];
wire [31:0] wdata_l2 = cfg_wdata[95:64];
wire [31:0] wdata_l3 = cfg_wdata[127:96];

wire wr_cfg   = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h00);  // 0x000
wire wr_int   = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h00);  // 0x004
wire wr_smcid = cfg_reg_we[2] && (cfg_reg_addr[11:4] == 8'h00);  // 0x008
wire wr_iqen0 = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h01);  // 0x010
wire wr_iqen1 = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h01);  // 0x014
wire wr_iqen2 = cfg_reg_we[2] && (cfg_reg_addr[11:4] == 8'h01);  // 0x018
wire wr_iqen3 = cfg_reg_we[3] && (cfg_reg_addr[11:4] == 8'h01);  // 0x01c
wire wr_start = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h02);  // 0x020
wire wr_done  = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h02);  // 0x024
// F1: 0x0E0-0x0EC 与 0x010-0x01C 同 lane 序（lane k → keep[k*32 +: 32]）
wire wr_keep0 = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h0E);  // 0x0E0
wire wr_keep1 = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h0E);  // 0x0E4
wire wr_keep2 = cfg_reg_we[2] && (cfg_reg_addr[11:4] == 8'h0E);  // 0x0E8
wire wr_keep3 = cfg_reg_we[3] && (cfg_reg_addr[11:4] == 8'h0E);  // 0x0EC
// F2: 0x0F0 块 word0-3 = LOOP/STRIDE_B/STRIDE_ZP/STRIDE_SCALE；0x10 块 word0 = STRIDE_STORE
wire wr_f2_loop = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h0F);  // 0x0F0
wire wr_f2_strb = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h0F);  // 0x0F4
wire wr_f2_strzp = cfg_reg_we[2] && (cfg_reg_addr[11:4] == 8'h0F); // 0x0F8
wire wr_f2_strsc = cfg_reg_we[3] && (cfg_reg_addr[11:4] == 8'h0F); // 0x0FC
wire wr_f2_strst = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h10); // 0x100
wire wr_f2_ctrl  = cfg_reg_we[2] && (cfg_reg_addr[11:4] == 8'h10); // 0x108
// 字选 lane = addr[3:2]（与既有 F2 段同一硬件约定）：
//   0x110 = 0b0001_0001_0000 → [3:2]=00 → we[0]/wdata_l0
//   0x114 = 0b0001_0001_0100 → [3:2]=01 → we[1]/wdata_l1
// （bit#7 教训：曾误接 we[2]/we[3]，host 自然 lane 写全被丢——单元 TB 同 lane 复刻
//   无法发现，必须走 dispatcher 级真通路验证 = Gate L。）
wire wr_f2_bankstr = cfg_reg_we[0] && (cfg_reg_addr[11:4] == 8'h11); // 0x110（路线二 bank 窗步进）
wire wr_f2_accmode = cfg_reg_we[1] && (cfg_reg_addr[11:4] == 8'h11); // 0x114（路线二累加模式位）

// ============================================================================
// Soft reset — cfg_rst[1] RWC clears all mutable CSR/glue state
// ============================================================================
integer qi;
integer si;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        cfg_en_r         <= 1'b0;
        cfg_rst_pulse    <= 1'b0;
        intid_hw_r       <= 8'd0;
        intid_sw_r       <= 8'd0;
        int_err_r        <= 1'b0;
        ir_err_in_d1     <= 1'b0;
        diag_err_queen_r <= 5'd0;
        iq_en_bus        <= 128'd0;
        rdi_iqsid_r      <= 2'd0;
        rdi_iqsid        <= 2'd0;
        rdi_start        <= 1'b0;
        smi_iq_eid_r     <= 2'd0;
        smi_iq_done_r    <= 1'b0;
        active_en_r      <= 128'd0;
        active_sid_r     <= 2'd0;
        glue_busy        <= 1'b0;
        done_bitmap      <= {PARAM_SMI_IQ_CNT{1'b0}};
        start_q_full_evt <= 1'b0;
        start_cnt        <= 3'd0;
        start_rd_ptr     <= 2'd0;
        start_wr_ptr     <= 2'd0;
        smc_id_valid     <= 1'b0;
        smc_id_wr_cnt_r  <= {($clog2(PARAM_SMC_NUM)+1){1'b0}};
        iq_keep_mask_r   <= 128'd0;
        // F2: 复位默认 = 现状行为（单遍、零补丁）
        f2_loop_cnt_r      <= 16'd1;
        f2_stride_b_r      <= 32'd0;
        f2_stride_zp_r     <= 32'd0;
        f2_stride_scale_r  <= 32'd0;
        f2_stride_store_r  <= 32'd0;
        f2_iter_r          <= 16'd0;
        f2_phase_mode_r    <= 1'b0;
        f2_patch_b_r       <= 40'd0;
        f2_patch_zp_r      <= 40'd0;
        f2_patch_scale_r   <= 40'd0;
        f2_patch_store_r   <= 40'd0;
        f2_bank_stride_r   <= 16'd0;
        f2_acc_mode_r      <= 1'b0;
        f2_bank_patch_r    <= 16'd0;
        f2_drain_wait_r    <= 1'b0;
        f2_drain_cnt_r     <= 10'd0;
        for (qi = 0; qi < START_Q_DEPTH; qi = qi + 1) begin
            start_q_en[qi]  <= 128'd0;
            start_q_sid[qi] <= 2'd0;
        end
        for (si = 0; si < PARAM_SMC_NUM; si = si + 1)
            smc_id_shift_r[si] <= {PARAM_SMC_ID_W{1'b0}};
    end else begin
        cfg_rst_pulse    <= 1'b0;
        rdi_start        <= 1'b0;
        start_q_full_evt <= 1'b0;
        smc_id_valid     <= 1'b0;

        // --- cfg_rst: single-cycle pulse + full mutable-state clear ---
        if (wr_cfg && wdata_l0[1]) begin
            cfg_rst_pulse    <= 1'b1;
            cfg_en_r         <= 1'b0;
            intid_hw_r       <= 8'd0;
            intid_sw_r       <= 8'd0;
            int_err_r        <= 1'b0;
            ir_err_in_d1     <= 1'b0;
            diag_err_queen_r <= 5'd0;
            iq_en_bus        <= 128'd0;
            rdi_iqsid_r      <= 2'd0;
            rdi_iqsid        <= 2'd0;
            smi_iq_eid_r     <= 2'd0;
            smi_iq_done_r    <= 1'b0;
            active_en_r      <= 128'd0;
            active_sid_r     <= 2'd0;
            glue_busy        <= 1'b0;
            done_bitmap      <= {PARAM_SMI_IQ_CNT{1'b0}};
            start_cnt        <= 3'd0;
            start_rd_ptr     <= 2'd0;
            start_wr_ptr     <= 2'd0;
            smc_id_wr_cnt_r  <= {($clog2(PARAM_SMC_NUM)+1){1'b0}};
            // F1: iq_keep_mask_r 刻意不在此清零——模型加载期配置，非 case 态，
            // case 首 cfg_rst 不得击穿 kept 队列（host 时序契约硬约束）。
            // F2: loop/stride 是 per-launch 配置，cfg_rst 清到默认（LOOP=1/STRIDE=0），
            // 防上一 case 的 loop_count 残留击穿本 case（软复位语义 = 回现状行为）。
            f2_loop_cnt_r      <= 16'd1;
            f2_stride_b_r      <= 32'd0;
            f2_stride_zp_r     <= 32'd0;
            f2_stride_scale_r  <= 32'd0;
            f2_stride_store_r  <= 32'd0;
            f2_iter_r          <= 16'd0;
            f2_phase_mode_r    <= 1'b0;
            f2_patch_b_r       <= 40'd0;
            f2_patch_zp_r      <= 40'd0;
            f2_patch_scale_r   <= 40'd0;
            f2_patch_store_r   <= 40'd0;
            f2_bank_stride_r   <= 16'd0;
            f2_acc_mode_r      <= 1'b0;
            f2_bank_patch_r    <= 16'd0;
            f2_drain_wait_r    <= 1'b0;
            f2_drain_cnt_r     <= 10'd0;
            for (qi = 0; qi < START_Q_DEPTH; qi = qi + 1) begin
                start_q_en[qi]  <= 128'd0;
                start_q_sid[qi] <= 2'd0;
            end
            for (si = 0; si < PARAM_SMC_NUM; si = si + 1)
                smc_id_shift_r[si] <= {PARAM_SMC_ID_W{1'b0}};
        end else begin
            ir_err_in_d1 <= ir_err_in;

            // --- DIAG_ERR sticky (v11 修复④)：逐位累积，int_clr(wdata_l1[7]) 优先清零 ---
            if (wr_int && wdata_l1[7])
                diag_err_queen_r <= 5'd0;
            else
                diag_err_queen_r <= diag_err_queen_r | queen_err_in;

            // --- INT register ---
            if (wr_int) begin
                if (wdata_l1[7]) begin
                    int_err_r  <= 1'b0;
                    intid_hw_r <= 8'd0;
                    intid_sw_r <= 8'd0;
                end else if (wdata_l1[1])
                    int_err_r <= 1'b0;
                intid_sw_r <= wdata_l1[23:16];
            end

            if (start_q_full_evt)
                int_err_r <= 1'b1;

            // F2: 迭代中间 batch_done 不入 INT 账——INT/DONE 末遍上报（§7.3，
            //   host DONE/INT/wait_done 契约零变化）；loop_again 拍不算完成。
            if (cfg_en_r && (ir_err_evt || (batch_done && !w_f2_loop_again))) begin
                if (int_q_full)
                    int_err_r <= 1'b1;
                else
                    intid_hw_r <= intid_hw_r + 8'd1;
            end

            // --- RDI glue: done tracking ---
            if (glue_busy && !batch_done)
                done_bitmap <= done_bitmap_next;

            if (batch_done) begin
                if (w_f2_loop_again) begin
                    // F2: 迭代边界——不出队/不置 DONE/不发 INT；先记 iter++/补丁积，
                    //   重发改在 WAIT_DRAIN（排空安全，见声明区注释）——不立即发
                    f2_iter_r          <= f2_iter_r + 16'd1;
                    f2_patch_b_r       <= w_f2_mul_b[39:0];
                    f2_patch_zp_r      <= w_f2_mul_zp[39:0];
                    f2_patch_scale_r   <= w_f2_mul_sc[39:0];
                    f2_patch_store_r   <= w_f2_mul_st[39:0];
                    f2_bank_patch_r    <= w_f2_mul_bank[15:0];
                    done_bitmap        <= {PARAM_SMI_IQ_CNT{1'b0}};
                    f2_drain_wait_r    <= 1'b1;
                    f2_drain_cnt_r     <= 10'd0;
                end else begin
                    smi_iq_done_r <= 1'b1;
                    smi_iq_eid_r  <= active_sid_r;
                    glue_busy     <= 1'b0;
                    active_en_r   <= 128'd0;
                    done_bitmap   <= {PARAM_SMI_IQ_CNT{1'b0}};
                    if (start_cnt != 3'd0) begin
                        start_cnt    <= start_cnt - 3'd1;
                        start_rd_ptr <= start_rd_ptr + 2'd1;
                    end
                end
            end else if (f2_drain_wait_r) begin
                // F2 fix: WAIT_DRAIN——全部激活 lane 引擎侧静息（drain_idle）稳定
                //   F2_DRAIN_SETTLE 拍后才重发（drain 中途掉 0 则 settle 窗重计）。
                //   期间 glue_busy 保持（批未完）、无新 done（lane 皆静息）、
                //   host 下一 launch 在 start 队列正常排队。
                if (w_f2_drain_all) begin
                    if (f2_drain_cnt_r == F2_DRAIN_SETTLE) begin
                        f2_drain_wait_r <= 1'b0;
                        f2_drain_cnt_r  <= 10'd0;
                        rdi_start       <= 1'b1;   // 排空安全重发
                        done_bitmap     <= {PARAM_SMI_IQ_CNT{1'b0}};
                    end else begin
                        f2_drain_cnt_r <= f2_drain_cnt_r + 10'd1;
                    end
                end else begin
                    f2_drain_cnt_r <= 10'd0;
                end
            end

            if (!glue_busy && (start_cnt != 3'd0)) begin
                active_en_r   <= start_q_en[start_rd_ptr] & IQ_EN_IQ_MASK;
                active_sid_r  <= start_q_sid[start_rd_ptr];
                rdi_iqsid     <= start_q_sid[start_rd_ptr];
                glue_busy     <= 1'b1;
                smi_iq_done_r <= 1'b0;
                done_bitmap   <= {PARAM_SMI_IQ_CNT{1'b0}};
                rdi_start     <= 1'b1;
                // F2: 新批从迭代 0 起（补丁全零 = 现状行为）
                f2_iter_r          <= 16'd0;
                f2_patch_b_r       <= 40'd0;
                f2_patch_zp_r      <= 40'd0;
                f2_patch_scale_r   <= 40'd0;
                f2_patch_store_r   <= 40'd0;
                f2_bank_patch_r    <= 16'd0;
            end else if (!glue_busy)
                rdi_iqsid <= rdi_iqsid_r;

            // --- CSR writes (per-lane strobes; 同一拍不同 lane 可并行生效) ---
            if (wr_cfg) begin
                cfg_en_r <= wdata_l0[0];
            end
            if (wr_iqen0) iq_en_bus[31:0]   <= wdata_l0 & IQ_EN_IQ_MASK[31:0];
            if (wr_iqen1) iq_en_bus[63:32]  <= wdata_l1 & IQ_EN_IQ_MASK[63:32];
            if (wr_iqen2) iq_en_bus[95:64]  <= wdata_l2 & IQ_EN_IQ_MASK[95:64];
            if (wr_iqen3) iq_en_bus[127:96] <= wdata_l3 & IQ_EN_IQ_MASK[127:96];
            // F1: keep 位图（与 iq_en 同 lane 序）。不套 IQ_EN_IQ_MASK——
            // 保留 lane 的 keep 位可写无害（其 queen 不存在/不动），由 host 自清。
            if (wr_keep0) iq_keep_mask_r[31:0]   <= wdata_l0;
            if (wr_keep1) iq_keep_mask_r[63:32]  <= wdata_l1;
            if (wr_keep2) iq_keep_mask_r[95:64]  <= wdata_l2;
            if (wr_keep3) iq_keep_mask_r[127:96] <= wdata_l3;
            // F2: loop/stride CSR（写读回 sanity 面 = 0x0F0/0x0F4/0x0F8/0x0FC/0x100）
            if (wr_f2_loop)  f2_loop_cnt_r     <= wdata_l0[15:0];
            if (wr_f2_strb)  f2_stride_b_r     <= wdata_l1;
            if (wr_f2_strzp) f2_stride_zp_r    <= wdata_l2;
            if (wr_f2_strsc) f2_stride_scale_r <= wdata_l3;
            if (wr_f2_strst) f2_stride_store_r <= wdata_l0;
            if (wr_f2_ctrl)  f2_phase_mode_r   <= wdata_l2[0];
            if (wr_f2_bankstr) f2_bank_stride_r <= wdata_l0[15:0];
            if (wr_f2_accmode) f2_acc_mode_r    <= wdata_l1[0];
            if (wr_start) begin
                rdi_iqsid_r <= wdata_l0[9:8];
                if (wdata_l0[0] && cfg_en_r) begin
                    if (start_cnt == 3'd4) begin
                        start_q_full_evt <= 1'b1;
                    end else begin
                        start_q_en[start_wr_ptr]  <= iq_en_bus & IQ_EN_IQ_MASK;
                        start_q_sid[start_wr_ptr] <= wdata_l0[9:8];
                        start_wr_ptr              <= start_wr_ptr + 2'd1;
                        start_cnt                 <= start_cnt + 3'd1;
                    end
                end
            end
            if (wr_done) begin
                smi_iq_eid_r  <= wdata_l1[9:8];
                smi_iq_done_r <= wdata_l1[0];
            end

            // --- SMC ID shift (any write beat) ---
            if (wr_smcid) begin
                for (si = PARAM_SMC_NUM - 1; si > 0; si = si - 1)
                    smc_id_shift_r[si] <= smc_id_shift_r[si-1];
                smc_id_shift_r[0] <= wdata_l2[PARAM_SMC_ID_W-1:0];
                smc_id_wr_cnt_r   <= smc_id_wr_cnt_r + 1'b1;
                if (smc_id_wr_cnt_r == PARAM_SMC_NUM - 1)
                    smc_id_valid <= 1'b1;
            end
        end
    end
end

// ============================================================================
// Combinational read (2026-11-02 §25 修复：返回 16B 容器全 4 字)
//   旧实现：单字放 addr[3:2] 指定 lane、其余补零 —— 16B 读只拿到一个字。
//   现：按 beat 基址 cfg_reg_addr[11:4] 返回容器内 4 个连续字；单字读的目标
//   字仍在原 lane（字节位置不变，host 4B 读行为不变），16B 读全量返回。
// ============================================================================
// v13 ⑦b: word k = {4'b0, cnt(4k+3), cnt(4k+2), cnt(4k+1), cnt(4k)}（各 7b，lane 槽 [b*7 +: 7]）
function automatic [31:0] qacnt_word(input [5:0] k);
    integer b;
    reg [31:0] w;
    begin
        w = 32'd0;
        for (b = 0; b < 4; b = b + 1) begin
            if ((k*4 + b) < PARAM_SMI_IQ_CNT)
                w = w | ({25'd0, q_addr_cnt[(k*4+b)*7 +: 7]} << (b*7));
        end
        qacnt_word = w;
    end
endfunction

function automatic [31:0] csr_word_at(input [11:0] a);
    case (a)
        ADDR_CFG:          csr_word_at = {30'd0, 1'b0, cfg_en_r};
        // v0.4.19 §5.4.2.1: intr[0] int_err[1] int_clr[7] intid_hw[15:8] intid_sw[23:16]
        ADDR_INT:          csr_word_at = {8'd0, intid_sw_r, intid_hw_r, 5'd0, 1'b0, int_err_r, intr_ro};
        ADDR_IQ_EN_0:      csr_word_at = iq_en_bus[31:0];
        ADDR_IQ_EN_1:      csr_word_at = iq_en_bus[63:32];
        ADDR_IQ_EN_2:      csr_word_at = iq_en_bus[95:64];
        ADDR_IQ_EN_3:      csr_word_at = iq_en_bus[127:96];
        ADDR_SMI_IQ_START: csr_word_at = {22'd0, rdi_iqsid_r, 7'd0, 1'b0};
        ADDR_SMI_IQ_DONE:  csr_word_at = {22'd0, smi_iq_eid_r, 6'd0, smi_iq_done_r};
        // v11: [0]=stb [1]=stbaxi [2]=ldb [3]=ldbaxi [4]=ds（各自 queen 三路 err 之或）
        ADDR_DIAG_ERR:     csr_word_at = {27'd0, diag_err_queen_r};
        // F1: keep 位图读回（sanity 用：写读回验证用户逻辑活着）
        ADDR_IQ_KEEP_0:    csr_word_at = iq_keep_mask_r[31:0];
        ADDR_IQ_KEEP_1:    csr_word_at = iq_keep_mask_r[63:32];
        ADDR_IQ_KEEP_2:    csr_word_at = iq_keep_mask_r[95:64];
        ADDR_IQ_KEEP_3:    csr_word_at = iq_keep_mask_r[127:96];
        // F2: loop/stride 写读回 + 状态（iter/glue_busy/loop_more，观测用）
        ADDR_F2_LOOP:         csr_word_at = {16'd0, f2_loop_cnt_r};
        ADDR_F2_STRIDE_B:     csr_word_at = f2_stride_b_r;
        ADDR_F2_STRIDE_ZP:    csr_word_at = f2_stride_zp_r;
        ADDR_F2_STRIDE_SCALE: csr_word_at = f2_stride_scale_r;
        ADDR_F2_STRIDE_STORE: csr_word_at = f2_stride_store_r;
        ADDR_F2_STATUS:       csr_word_at = {13'd0, f2_drain_wait_r, w_f2_loop_more, glue_busy, f2_iter_r};
        ADDR_F2_CTRL:         csr_word_at = {31'd0, f2_phase_mode_r};
        ADDR_F2_BANK_STRIDE:  csr_word_at = {16'd0, f2_bank_stride_r};
        ADDR_F2_ACC_MODE:     csr_word_at = {31'd0, f2_acc_mode_r};
        // v13 ⑦: per-sid IQ beat 计数
        ADDR_SID_BEAT_LO:  csr_word_at = sid_beat_cnt[31:0];
        ADDR_SID_BEAT_HI:  csr_word_at = sid_beat_cnt[63:32];
        // v13 ⑧: 三路 err 位图（94 lane → 3 字，高字 {2'b0, [93:64]}）
        ADDR_ERR_INORDER_0:   csr_word_at = err_inorder_map[31:0];
        ADDR_ERR_INORDER_1:   csr_word_at = err_inorder_map[63:32];
        ADDR_ERR_INORDER_2:   csr_word_at = {{(96-PARAM_SMI_IQ_CNT){1'b0}}, err_inorder_map[PARAM_SMI_IQ_CNT-1:64]};
        ADDR_ERR_UNDERFLOW_0: csr_word_at = err_underflow_map[31:0];
        ADDR_ERR_UNDERFLOW_1: csr_word_at = err_underflow_map[63:32];
        ADDR_ERR_UNDERFLOW_2: csr_word_at = {{(96-PARAM_SMI_IQ_CNT){1'b0}}, err_underflow_map[PARAM_SMI_IQ_CNT-1:64]};
        ADDR_ERR_INVALID_0:   csr_word_at = err_invalid_map[31:0];
        ADDR_ERR_INVALID_1:   csr_word_at = err_invalid_map[63:32];
        ADDR_ERR_INVALID_2:   csr_word_at = {{(96-PARAM_SMI_IQ_CNT){1'b0}}, err_invalid_map[PARAM_SMI_IQ_CNT-1:64]};
        // v13 ⑦b: per-lane commit 计数（0x080 RTL_VERSION 不动，故 10-23 跳基址）
        12'h058: csr_word_at = qacnt_word(6'd0);
        12'h05C: csr_word_at = qacnt_word(6'd1);
        12'h060: csr_word_at = qacnt_word(6'd2);
        12'h064: csr_word_at = qacnt_word(6'd3);
        12'h068: csr_word_at = qacnt_word(6'd4);
        12'h06C: csr_word_at = qacnt_word(6'd5);
        12'h070: csr_word_at = qacnt_word(6'd6);
        12'h074: csr_word_at = qacnt_word(6'd7);
        12'h078: csr_word_at = qacnt_word(6'd8);
        12'h07C: csr_word_at = qacnt_word(6'd9);
        12'h084: csr_word_at = qacnt_word(6'd10);
        12'h088: csr_word_at = qacnt_word(6'd11);
        12'h08C: csr_word_at = qacnt_word(6'd12);
        12'h090: csr_word_at = qacnt_word(6'd13);
        12'h094: csr_word_at = qacnt_word(6'd14);
        12'h098: csr_word_at = qacnt_word(6'd15);
        12'h09C: csr_word_at = qacnt_word(6'd16);
        12'h0A0: csr_word_at = qacnt_word(6'd17);
        12'h0A4: csr_word_at = qacnt_word(6'd18);
        12'h0A8: csr_word_at = qacnt_word(6'd19);
        12'h0AC: csr_word_at = qacnt_word(6'd20);
        12'h0B0: csr_word_at = qacnt_word(6'd21);
        12'h0B4: csr_word_at = qacnt_word(6'd22);
        12'h0B8: csr_word_at = qacnt_word(6'd23);
        ADDR_RTL_VERSION:  csr_word_at = PARAM_RTL_VERSION;
        default:           csr_word_at = 32'd0;
    endcase
endfunction

assign cfg_rdata = {csr_word_at({cfg_reg_addr[11:4], 4'hC}),
                    csr_word_at({cfg_reg_addr[11:4], 4'h8}),
                    csr_word_at({cfg_reg_addr[11:4], 4'h4}),
                    csr_word_at({cfg_reg_addr[11:4], 4'h0})};

// ============================================================================
// v9 (2026-11-02): 批完成尾段可视（§27 R1 定位）
//   done_bitmap[27:24] = STB/STBAXI/LDB/LDBAXI 四 LSU 槽的完成位；
//   glue_busy=1 而 bitmap 不立 = 信用未归；start_cnt = START 队列深度。
// ============================================================================
(* mark_debug = "true", keep = "true" *) wire [3:0] dbg_done_bitmap_27_24;
(* mark_debug = "true", keep = "true" *) wire       dbg_glue_busy;
(* mark_debug = "true", keep = "true" *) wire [2:0] dbg_start_cnt;
assign dbg_done_bitmap_27_24 = done_bitmap[27:24];
assign dbg_glue_busy         = glue_busy;
assign dbg_start_cnt         = start_cnt;

endmodule
