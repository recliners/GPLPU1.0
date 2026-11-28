/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
** File name:  smi_axi_dispatcher.v                                          **
******************************************************************************
** Module Description:                                                       **
** SMI_AXI_DISPATCHER - Compact IQ dispatcher with cross-dataline support   **
** (Rev 4)                                                                   **
**                                                                           **
** Address model:                                                            **
**   CSR  : gif_addr < 0x1000                                                **
**   IQ   : gif_addr >= 0x1000 (16-byte aligned AXI beats)                  **
**     addr_iq  = gif_addr[13:0] - 14'h1000                                 **
**     dec_sid  = addr_iq[13:12]    sub-queue index  (stride 0x1000)        **
**     boff16   = {addr_iq[11:4], 4'b0}  16-byte beat base offset           **
**                                                                           **
** Cross-dataline assembly:                                                   **
**   AXI beats arrive at 16-byte-aligned addresses.                         **
**   An instruction slot may span 1, 2, or 3 consecutive beats.             **
**   Two history registers (prev_data, prev_prev_data) capture the last     **
**   two beats, forming a 384-bit assembly window:                          **
**     concat_data[383:256] = gif_wdata     (current beat)                  **
**     concat_data[255:128] = prev_data     (previous beat)                 **
**     concat_data[127:  0] = prev_prev_data (beat before that)             **
**                                                                           **
**   Per-channel compile-time constants:                                     **
**     BOFF_i  = floor(E_i / 16) * 16  (base of the final beat)            **
**     BS_i    = (S_i - BOFF_i + 32) * 8  (bit offset into concat_data)    **
**   iq_wri_vld[i] fires only when boff16 == BOFF_i (final beat).          **
**   iq_wri_data_all[OFF_i +: W_i] = concat_data[BS_i +: W_i]             **
**                                                                           **
** Hit detection (addr + wstrb combined):                                    **
**   wstrb_lo / wstrb_hi : first / last set byte in gif_wstrb              **
**   eff_lo = boff16 + wstrb_lo                                             **
**   eff_hi = boff16 + wstrb_hi                                             **
**   iq_hit[i] : range overlap of [eff_lo,eff_hi] with [S_i, E_i]         **
**                                                                           **
** Compact slot map (sub-queue plane byte offsets):                         **
**   IQ 0  [0,    7  ] 8B  INTADD                                           **
**   IQ 1  [8,   13  ] 6B  INT8toFP16                                       **
**   IQ 2  [14,  20  ] 7B  FP16MUL        *** spans beats 0-1 ***          **
**   IQ 3  [21,  26  ] 6B  FP16MUL-S0123                                   **
**   IQ 4  [27,  33  ] 7B  FP16MUL-S4567  *** spans beats 1-2 ***         **
**   IQ 5  [34,  39  ] 6B  FP32ADD5to1                                      **
**   IQ 6  [40,  46  ] 7B  FP32ADD8to1                                      **
**   IQ 7  [47,  53  ] 7B  FPMUL          *** spans beats 2-3 ***          **
**   IQ 8  [54,  60  ] 7B  FPADD                                            **
**   IQ 9  [61,  67  ] 7B  FPtoFP         *** spans beats 3-4 ***          **
**   IQ 10 [68,  74  ] 7B  INTtoINT                                         **
**   IQ 11 [75,  81  ] 7B  FPtoINT        *** spans beats 4-5 ***          **
**   IQ 12 [82,  88  ] 7B  INTtoFP                                          **
**   IQ 13 [89,  95  ] 7B  LOGIC                                            **
**   IQ 14 [96,  117 ] 22B SHIFTUP        *** spans beats 6-7 ***          **
**   IQ 15 [118, 123 ] 6B  SHIFTDN                                          **
**   IQ 16 [124, 131 ] 8B  UR-RD0                                           **
**   IQ 17 [132, 139 ] 8B  UR-RD1                                           **
**   IQ 18 [140, 147 ] 8B  UR-RD2                                           **
**   IQ 19 [148, 155 ] 8B  UR-RD3                                           **
**   IQ 20 [156, 165 ] 10B UR-WR0                                           **
**   IQ 21 [166, 175 ] 10B UR-WR1                                           **
**   IQ 22 [176, 185 ] 10B UR-WR2                                           **
**   IQ 23 [186, 195 ] 10B UR-WR3                                           **
**   IQ 24 [196, 208 ] 13B STB                                              **
**   IQ 25 [209, 227 ] 19B STB-AXI                                          **
**   IQ 26 [228, 241 ] 14B LDB                                              **
**   IQ 27 [242, 261 ] 20B LDB-AXI                                          **
**   IQ 28-91 [262+6r, 267+6r] 6B fixed ABI slots (r=0..63)                **
**     28-66 RtoVR, 67 reserved, 68-70 VIN/VOUT, 71-91 reserved            **
**   IQ 92 [646, 655 ] 10B DS                                               **
**   IQ 93 [656, 661 ] 6B  SMI_DS_T                                         **
**                                                                           **
** Revision  Date        By             Reason                              **
**  1.0      2026-03-09  AI-Assisted    Creation                            **
**  4.0      2026-04-16  AI-Assisted    wstrb hit detect + cross-line asm   **
**  4.15     2026-11-09  AI-Assisted    v15: 16B-block address-keyed merge  **
**                                        + completeness-gated commit       **
**                                        (bug#22 in-transit beat tear fix) **
**  4.16     2026-11-09  AI-Assisted    v16: wstrb=0 beats must NOT advance **
**                                        the merge window (board golden   **
**                                        loop_23: upsizer pads EACH tear  **
**                                        fragment with line-completion      **
**                                        zero beats -> 3-blk eviction of    **
**                                        the torn block between fragments) **
******************************************************************************/

`timescale 1ns/1ps
`include "smi_iq_cru_widths.vh"

module smi_axi_dispatcher #(
    parameter DATA_WIDTH = 128,
    parameter integer IQ_WRI_DATA_ALL_W = (
        `SMI_IQ_WIDTH_0+`SMI_IQ_WIDTH_1+`SMI_IQ_WIDTH_2+`SMI_IQ_WIDTH_3+`SMI_IQ_WIDTH_4+`SMI_IQ_WIDTH_5+`SMI_IQ_WIDTH_6+
        `SMI_IQ_WIDTH_7+`SMI_IQ_WIDTH_8+`SMI_IQ_WIDTH_9+`SMI_IQ_WIDTH_10+`SMI_IQ_WIDTH_11+`SMI_IQ_WIDTH_12+`SMI_IQ_WIDTH_13+
        `SMI_IQ_WIDTH_14+`SMI_IQ_WIDTH_15+`SMI_IQ_WIDTH_16+`SMI_IQ_WIDTH_17+`SMI_IQ_WIDTH_18+`SMI_IQ_WIDTH_19+`SMI_IQ_WIDTH_20+
        `SMI_IQ_WIDTH_21+`SMI_IQ_WIDTH_22+`SMI_IQ_WIDTH_23+`SMI_IQ_WIDTH_24+`SMI_IQ_WIDTH_25+`SMI_IQ_WIDTH_26+`SMI_IQ_WIDTH_27+
        (64*`SMI_IQ_WIDTH_RTOVR)+`SMI_IQ_WIDTH_92+`SMI_IQ_WIDTH_93
    ),
    parameter IQ_WRI_ADDR_WIDTH = 9         // 128 depth per queue
) (
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       axi_addr_clr,

    // GIF input – 16-byte-aligned AXI beats
    input  wire                       gif_valid,
    input  wire [31:0]                gif_addr,
    input  wire [DATA_WIDTH-1:0]      gif_wdata,
    input  wire [(DATA_WIDTH/8)-1:0]  gif_wstrb,  // 16 bits, one per byte
    input  wire                       gif_write,
    output wire                       gif_ready,

    // CSR outputs (2026-11-02 §25 fix: per-lane wstrb-qualified strobes + full-beat data)
    output wire [3:0]                 cfg_reg_we,   // lane k writes word @{cfg_reg_addr[11:4],k}
    output wire [11:0]                cfg_reg_addr,
    output wire [DATA_WIDTH-1:0]      cfg_wdata,

    // IQ packed outputs
    //   iq_wri_vld[i]           : write valid for channel i (final beat only)
    //   iq_wri_subq[i*2 +: 2]  : sub-queue index
    //   iq_wri_data_all         : packed bus, channel i at [OFF_i +: W_i]
    output wire [93:0]               iq_wri_vld,
    output wire [94*IQ_WRI_ADDR_WIDTH-1:0] iq_wri_addr,
    output wire [IQ_WRI_DATA_ALL_W-1:0]    iq_wri_data_all,

    // v13 ⑦ 判别口：per-sub-queue IQ beat 计数（4×16b，sid0 在 [15:0]）
    //   is_iq 拍 +1，axi_addr_clr_rise 清零 —— 判别 host 推的拍是否到达 dispatcher
    output wire [63:0]                        dbg_sid_beat_cnt,
    // v13 ⑦b 判别口：per-lane commit 计数直读（94×7b flatten 纯连线，零逻辑）
    //   lane k 在 [k*7 +: 7]；判 M1 同格吞并 / commit 缺口
    output wire [94*(IQ_WRI_ADDR_WIDTH-2)-1:0] dbg_q_addr_cnt
);

localparam integer IQ_SUBQ_WIDTH = 2;
localparam integer IQ_LOCAL_ADDR_WIDTH = IQ_WRI_ADDR_WIDTH - IQ_SUBQ_WIDTH;

// =============================================================================
// Instruction widths (bit) — centralized in smi_iq_cru_widths.vh
// =============================================================================
localparam W0  = `SMI_IQ_WIDTH_0;   // INTADD
localparam W1  = `SMI_IQ_WIDTH_1;   // INT8toFP16
localparam W2  = `SMI_IQ_WIDTH_2;   // FP16MUL
localparam W3  = `SMI_IQ_WIDTH_3;   // FP16MUL-S0123
localparam W4  = `SMI_IQ_WIDTH_4;   // FP16MUL-S4567
localparam W5  = `SMI_IQ_WIDTH_5;   // FP32ADD5to1
localparam W6  = `SMI_IQ_WIDTH_6;   // FP32ADD8to1
localparam W7  = `SMI_IQ_WIDTH_7;   // FPMUL
localparam W8  = `SMI_IQ_WIDTH_8;   // FPADD
localparam W9  = `SMI_IQ_WIDTH_9;   // FPtoFP
localparam W10 = `SMI_IQ_WIDTH_10;  // INTtoINT
localparam W11 = `SMI_IQ_WIDTH_11;  // FPtoINT
localparam W12 = `SMI_IQ_WIDTH_12;  // INTtoFP
localparam W13 = `SMI_IQ_WIDTH_13;  // LOGIC
localparam W14 = `SMI_IQ_WIDTH_14;  // SHIFTUP
localparam W15 = `SMI_IQ_WIDTH_15;  // SHIFTDN
localparam W16 = `SMI_IQ_WIDTH_16;  // UR-RD0
localparam W17 = `SMI_IQ_WIDTH_17;  // UR-RD1
localparam W18 = `SMI_IQ_WIDTH_18;  // UR-RD2
localparam W19 = `SMI_IQ_WIDTH_19;  // UR-RD3
localparam W20 = `SMI_IQ_WIDTH_20;  // UR-WR0
localparam W21 = `SMI_IQ_WIDTH_21;  // UR-WR1
localparam W22 = `SMI_IQ_WIDTH_22;  // UR-WR2
localparam W23 = `SMI_IQ_WIDTH_23;  // UR-WR3
localparam W24 = `SMI_IQ_WIDTH_24;  // STB
localparam W25 = `SMI_IQ_WIDTH_25;  // STB-AXI
localparam W26 = `SMI_IQ_WIDTH_26;  // LDB
localparam W27 = `SMI_IQ_WIDTH_27;  // LDB-AXI
localparam W_RTOVR = `SMI_IQ_WIDTH_RTOVR; // fixed-width IQ slots [28..91]
localparam W92 = `SMI_IQ_WIDTH_92;  // DS
localparam W93 = `SMI_IQ_WIDTH_93;  // SMI_DS_T

// =============================================================================
// Bit-packed offsets into iq_wri_data_all
// =============================================================================
localparam OFF_0   = 0;
localparam OFF_1   = OFF_0  + W0;
localparam OFF_2   = OFF_1  + W1;
localparam OFF_3   = OFF_2  + W2;
localparam OFF_4   = OFF_3  + W3;
localparam OFF_5   = OFF_4  + W4;
localparam OFF_6   = OFF_5  + W5;
localparam OFF_7   = OFF_6  + W6;
localparam OFF_8   = OFF_7  + W7;
localparam OFF_9   = OFF_8  + W8;
localparam OFF_10  = OFF_9  + W9;
localparam OFF_11  = OFF_10 + W10;
localparam OFF_12  = OFF_11 + W11;
localparam OFF_13  = OFF_12 + W12;
localparam OFF_14  = OFF_13 + W13;
localparam OFF_15  = OFF_14 + W14;
localparam OFF_16  = OFF_15 + W15;
localparam OFF_17  = OFF_16 + W16;
localparam OFF_18  = OFF_17 + W17;
localparam OFF_19  = OFF_18 + W18;
localparam OFF_20  = OFF_19 + W19;
localparam OFF_21  = OFF_20 + W20;
localparam OFF_22  = OFF_21 + W21;
localparam OFF_23  = OFF_22 + W22;
localparam OFF_24  = OFF_23 + W23;
localparam OFF_25  = OFF_24 + W24;
localparam OFF_26  = OFF_25 + W25;
localparam OFF_27  = OFF_26 + W26;
localparam OFF_28  = OFF_27 + W27;          // base of RtoVR block
localparam OFF_92  = OFF_28 + 64*W_RTOVR;   // DS
localparam OFF_93  = OFF_92 + W92;          // SMI_DS_T

// =============================================================================
// Per-channel cross-dataline constants (for channels 0-27, 92, 93)
//
//   S_i   = IQ_Q0_START[i]
//   E_i   = IQ_Q0_END[i]
//   BOFF_i = floor(E_i / 16) * 16   (16-byte base of the beat containing E_i)
//   BS_i   = (S_i - BOFF_i + 32) * 8
//            = bit offset into concat_data{gif_wdata,prev_data,prev_prev_data}
//              where the instruction payload begins on the final beat.
//   Derivation:
//     concat_data[127:0]   = prev_prev_data  → covers bytes [BOFF_final-32, BOFF_final-17]
//     concat_data[255:128] = prev_data       → covers bytes [BOFF_final-16, BOFF_final-1]
//     concat_data[383:256] = gif_wdata       → covers bytes [BOFF_final,    BOFF_final+15]
//     IQ starts at byte S_i → offset into concat_data = (S_i-(BOFF_final-32))*8
//                                                       = (S_i - BOFF_final + 32)*8 = BS_i
//
// Verification: 0 <= BS_i <= 383, and BS_i + W_i <= 384 for all channels. ✓
// =============================================================================

// IQ  S    E    BOFF  BS
localparam BOFF_0  = 12'd0;   localparam BS_0  = 256;  // [0,7]    1-beat
localparam BOFF_1  = 12'd0;   localparam BS_1  = 320;  // [8,13]   1-beat
localparam BOFF_2  = 12'd16;  localparam BS_2  = 240;  // [14,20]  2-beat span
localparam BOFF_3  = 12'd16;  localparam BS_3  = 296;  // [21,26]  1-beat (in beat 1)
localparam BOFF_4  = 12'd32;  localparam BS_4  = 216;  // [27,33]  2-beat span
localparam BOFF_5  = 12'd32;  localparam BS_5  = 272;  // [34,39]  1-beat
localparam BOFF_6  = 12'd32;  localparam BS_6  = 320;  // [40,46]  1-beat
localparam BOFF_7  = 12'd48;  localparam BS_7  = 248;  // [47,53]  2-beat span
localparam BOFF_8  = 12'd48;  localparam BS_8  = 304;  // [54,60]  1-beat  (FPADD)
localparam BOFF_9  = 12'd64;  localparam BS_9  = 232;  // [61,67]  2-beat span
localparam BOFF_10 = 12'd64;  localparam BS_10 = 288;  // [68,74]  1-beat
localparam BOFF_11 = 12'd80;  localparam BS_11 = 216;  // [75,81]  2-beat span
localparam BOFF_12 = 12'd80;  localparam BS_12 = 272;  // [82,88]  1-beat
localparam BOFF_13 = 12'd80;  localparam BS_13 = 328;  // [89,95]  1-beat
localparam BOFF_14 = 12'd112; localparam BS_14 = 128;  // [96,117]  2-beat span
localparam BOFF_15 = 12'd112; localparam BS_15 = 304;  // [118,123] 1-beat
localparam BOFF_16 = 12'd128; localparam BS_16 = 224;  // [124,131] 1-beat
localparam BOFF_17 = 12'd128; localparam BS_17 = 288;  // [132,139] 1-beat
localparam BOFF_18 = 12'd144; localparam BS_18 = 224;  // [140,147] 1-beat
localparam BOFF_19 = 12'd144; localparam BS_19 = 288;  // [148,155] 1-beat
localparam BOFF_20 = 12'd160; localparam BS_20 = 224;  // [156,165] 1-beat
localparam BOFF_21 = 12'd160; localparam BS_21 = 304;  // [166,175] 1-beat
localparam BOFF_22 = 12'd176; localparam BS_22 = 256;  // [176,185] 1-beat
localparam BOFF_23 = 12'd192; localparam BS_23 = 208;  // [186,195] 1-beat
localparam BOFF_24 = 12'd208; localparam BS_24 = 160;  // [196,208] 1-beat
localparam BOFF_25 = 12'd224; localparam BS_25 = 136;  // [209,227] 1-beat
localparam BOFF_26 = 12'd240; localparam BS_26 = 160;  // [228,241] 1-beat
localparam BOFF_27 = 12'd256; localparam BS_27 = 144;  // [242,261] 1-beat
localparam BOFF_92 = 12'd640; localparam BS_92 = 304;  // [646,655] 1-beat
localparam BOFF_93 = 12'd656; localparam BS_93 = 256;  // [656,661] 1-beat

// =============================================================================
// v15 completeness masks: REQ_i = byte lanes of the BOFF_i block that belong
// to cell i, i.e. bits [max(S_i-BOFF_i,0), E_i-BOFF_i]. A commit is allowed
// only when the accumulated block mask covers ALL of REQ_i — this is exactly
// "the cell's last byte (and every byte before it in this block) arrived".
// For cross-block cells (S_i < BOFF_i) lo=0: full prefix [0, E_i-BOFF_i].
// =============================================================================
localparam [15:0] REQ_0  = 16'h00FF;  // [0,7]     lo=0  hi=7
localparam [15:0] REQ_1  = 16'h3F00;  // [8,13]    lo=8  hi=13
localparam [15:0] REQ_2  = 16'h001F;  // [14,20]   lo=0  hi=4
localparam [15:0] REQ_3  = 16'h07E0;  // [21,26]   lo=5  hi=10
localparam [15:0] REQ_4  = 16'h0003;  // [27,33]   lo=0  hi=1
localparam [15:0] REQ_5  = 16'h00FC;  // [34,39]   lo=2  hi=7
localparam [15:0] REQ_6  = 16'h7F00;  // [40,46]   lo=8  hi=14
localparam [15:0] REQ_7  = 16'h003F;  // [47,53]   lo=0  hi=5
localparam [15:0] REQ_8  = 16'h1FC0;  // [54,60]   lo=6  hi=12
localparam [15:0] REQ_9  = 16'h000F;  // [61,67]   lo=0  hi=3
localparam [15:0] REQ_10 = 16'h07F0;  // [68,74]   lo=4  hi=10
localparam [15:0] REQ_11 = 16'h0003;  // [75,81]   lo=0  hi=1
localparam [15:0] REQ_12 = 16'h01FC;  // [82,88]   lo=2  hi=8
localparam [15:0] REQ_13 = 16'hFE00;  // [89,95]   lo=9  hi=15
localparam [15:0] REQ_14 = 16'h003F;  // [96,117]  lo=0  hi=5
localparam [15:0] REQ_15 = 16'h0FC0;  // [118,123] lo=6  hi=11
localparam [15:0] REQ_16 = 16'h000F;  // [124,131] lo=0  hi=3
localparam [15:0] REQ_17 = 16'h0FF0;  // [132,139] lo=4  hi=11
localparam [15:0] REQ_18 = 16'h000F;  // [140,147] lo=0  hi=3
localparam [15:0] REQ_19 = 16'h0FF0;  // [148,155] lo=4  hi=11
localparam [15:0] REQ_20 = 16'h003F;  // [156,165] lo=0  hi=5
localparam [15:0] REQ_21 = 16'hFFC0;  // [166,175] lo=6  hi=15
localparam [15:0] REQ_22 = 16'h03FF;  // [176,185] lo=0  hi=9
localparam [15:0] REQ_23 = 16'h000F;  // [186,195] lo=0  hi=3
localparam [15:0] REQ_24 = 16'h0001;  // [196,208] lo=0  hi=0
localparam [15:0] REQ_25 = 16'h000F;  // [209,227] lo=0  hi=3
localparam [15:0] REQ_26 = 16'h0003;  // [228,241] lo=0  hi=1
localparam [15:0] REQ_27 = 16'h003F;  // [242,261] lo=0  hi=5
localparam [15:0] REQ_92 = 16'hFFC0;  // [646,655] lo=6  hi=15
localparam [15:0] REQ_93 = 16'h003F;  // [656,661] lo=0  hi=5

// =============================================================================
// History registers: maintain 3 consecutive IQ beats → 384-bit assembly window
//
//  IMPORTANT: The AXI wrapper introduces a 1-cycle pipeline delay on gif_addr
//  while gif_wdata is more directly available. This causes each logical AXI beat
//  to appear at the GIF interface for 2 clock cycles:
//    Cycle 1: gif_addr = PREVIOUS beat's addr (pipeline artifact), gif_wdata = CURRENT
//    Cycle 2: gif_addr = CURRENT beat's addr (valid), gif_wdata = CURRENT
//
//  Problem: If we update prev_data on every cycle where (gif_addr >= ADDR_IQ_BASE),
//  then on Cycle 1 of beat N, prev_data gets overwritten with beat N's wdata
//  (because beat N-1's addr is still on gif_addr and passes the >= check).
//  When iq_wri_vld fires on Cycle 2, prev_data = beat N's data (WRONG).
//
//  Fix: Track last_gif_addr. Only advance history when gif_addr changes to a
//  new address. Repeated presentations of the same address are skipped.
//  CSR writes do NOT advance the history (no pollution).
// =============================================================================
localparam ADDR_IQ_BASE = 32'h0000_1000;

// =============================================================================
// v15 (bug#22): address-keyed merged byte image replaces order-based window.
//
//  Silicon evidence (B3, 2026-11-08): the 32b crossbar upsizer occasionally
//  tears one 16B write beat in-transit at a 4B boundary into two beats
//  (e.g. 0x10f0/ffff -> [0x10f0/000f]+[0x10f4/fff0]). The old order-based
//  sliding window assembled words from beats by ARRIVAL ORDER, so a torn
//  pair shifted the window and (a) committed a garbage word from empty
//  lanes (rotate signature) and (b) committed the same boff16 block twice
//  (+1 commit, mm_down signature). The "addr[3:0]=0 guaranteed" assumption
//  was falsified by silicon.
//
//  v16 evidence (board golden csv, 2026-11-09): the upsizer also emits
//  line-completion zero-strobe beats, and after a TEAR it pads EACH
//  fragment separately (loop_23: 0x1100/000f, zeros 0x1110-0x1130, then
//  0x1104/0030, zeros again). Those zero beats carry NO bytes; letting
//  them advance the merge window evicts the torn block (3-deep) between
//  its own fragments -> torn-B can never merge -> completeness gate would
//  silently DROP the word. Fix: zero-wstrb beats are accepted (sid/freshness
//  accounting untouched) but do NOT advance/merge the assembly window.
//
//  Fix: accumulate a per-16B-block byte image keyed by boff16. Beats of the
//  same block byte-merge by wstrb (idempotent, order-immune within block);
//  a new block address advances the 3-block window. Commits are gated by
//  block-completeness: the cell bytes residing in the committing block must
//  ALL be present. Immune to arbitrary fragmentation of any beat.
// =============================================================================
reg [DATA_WIDTH-1:0] cur_data;          // merged image of current 16B block
reg [DATA_WIDTH-1:0] prev_data;         // previous block image
reg [DATA_WIDTH-1:0] prev_prev_data;    // block before that
reg [(DATA_WIDTH/8)-1:0] cur_mask;      // which bytes of cur_data are valid
reg [(DATA_WIDTH/8)-1:0] prev_mask;
reg [(DATA_WIDTH/8)-1:0] prev_prev_mask;
reg [11:0]           cur_tag;           // boff16 of cur_data block
reg [31:0]           last_gif_addr;     // last committed beat address (freshness)

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        last_gif_addr  <= 32'hFFFF_FFFF;
    end else if (gif_valid && gif_write) begin
        if (gif_addr != last_gif_addr) begin
            last_gif_addr <= gif_addr;
        end
    end else begin
        // On idle cycles, reset the tracker to ensure the next transaction is considered fresh
        last_gif_addr <= 32'hFFFF_FFFF;
    end
end

// Per-byte wstrb merge: strb bit set -> new byte, else keep old byte
function [DATA_WIDTH-1:0] merge_wstrb;
    input [DATA_WIDTH-1:0] old_data;
    input [DATA_WIDTH-1:0] new_data;
    input [(DATA_WIDTH/8)-1:0] strb;
    integer bi;
    begin
        for (bi = 0; bi < DATA_WIDTH/8; bi = bi + 1)
            merge_wstrb[bi*8 +: 8] = strb[bi] ? new_data[bi*8 +: 8]
                                              : old_data[bi*8 +: 8];
    end
endfunction

// Commit-time combinational view of the assembly window.
//   same_blk: current beat belongs to the block being accumulated
//   win_cur : current block image INCLUDING this beat's bytes
//   win_mask: accumulated byte-validity of win_cur INCLUDING this beat
//   win_prev / win_pprev: the two previous block images
wire                    same_blk;
wire [DATA_WIDTH-1:0]   win_cur;
wire [DATA_WIDTH-1:0]   win_prev;
wire [DATA_WIDTH-1:0]   win_pprev;
wire [(DATA_WIDTH/8)-1:0] win_mask;

// 384-bit concatenation window (block images, NOT raw beats)
//   [383:256] = win_cur   (current  block → bytes [BOFF, BOFF+15])
//   [255:128] = win_prev  (previous block → bytes [BOFF-16, BOFF-1])
//   [127:  0] = win_pprev (block-2   beat → bytes [BOFF-32, BOFF-17])
wire [383:0] concat_data = {win_cur, win_prev, win_pprev};

// =============================================================================
// Address decoding
// =============================================================================
// =============================================================================
// Address decoding & Freshness check
// =============================================================================
// The AXI wrapper has a 1-cycle addr delay. A fresh beat is ready when
// gif_addr has reached the NEW address (Cyc 2). On Cyc 1, gif_addr == last_gif_addr.
wire is_fresh = (gif_addr != last_gif_addr);

wire is_ctrl = gif_valid && (gif_addr <  ADDR_IQ_BASE) && is_fresh;
wire is_iq   = gif_valid && (gif_addr >= ADDR_IQ_BASE) && gif_write && is_fresh;

wire [13:0] addr_iq = gif_addr[13:0] - 14'h1000;
wire [1:0]  dec_sid = addr_iq[13:12];
// 16-byte-aligned beat base in sub-queue plane (addr[3:0] = 0 guaranteed by AXI)
wire [11:0] boff16  = {addr_iq[11:4], 4'b0};

// =============================================================================
// wstrb → effective byte extent (priority encoders)
//
//   wstrb_lo : index of lowest  set bit in gif_wstrb (0..15)
//   wstrb_hi : index of highest set bit in gif_wstrb (0..15)
//   eff_lo   : absolute first valid byte in sub-queue plane
//   eff_hi   : absolute last  valid byte in sub-queue plane
// =============================================================================
wire [3:0] wstrb_lo;
wire [3:0] wstrb_hi;

assign wstrb_lo = gif_wstrb[ 0] ? 4'd0  :
                  gif_wstrb[ 1] ? 4'd1  :
                  gif_wstrb[ 2] ? 4'd2  :
                  gif_wstrb[ 3] ? 4'd3  :
                  gif_wstrb[ 4] ? 4'd4  :
                  gif_wstrb[ 5] ? 4'd5  :
                  gif_wstrb[ 6] ? 4'd6  :
                  gif_wstrb[ 7] ? 4'd7  :
                  gif_wstrb[ 8] ? 4'd8  :
                  gif_wstrb[ 9] ? 4'd9  :
                  gif_wstrb[10] ? 4'd10 :
                  gif_wstrb[11] ? 4'd11 :
                  gif_wstrb[12] ? 4'd12 :
                  gif_wstrb[13] ? 4'd13 :
                  gif_wstrb[14] ? 4'd14 : 4'd15;

assign wstrb_hi = gif_wstrb[15] ? 4'd15 :
                  gif_wstrb[14] ? 4'd14 :
                  gif_wstrb[13] ? 4'd13 :
                  gif_wstrb[12] ? 4'd12 :
                  gif_wstrb[11] ? 4'd11 :
                  gif_wstrb[10] ? 4'd10 :
                  gif_wstrb[ 9] ? 4'd9  :
                  gif_wstrb[ 8] ? 4'd8  :
                  gif_wstrb[ 7] ? 4'd7  :
                  gif_wstrb[ 6] ? 4'd6  :
                  gif_wstrb[ 5] ? 4'd5  :
                  gif_wstrb[ 4] ? 4'd4  :
                  gif_wstrb[ 3] ? 4'd3  :
                  gif_wstrb[ 2] ? 4'd2  :
                  gif_wstrb[ 1] ? 4'd1  : 4'd0;

wire [11:0] eff_lo = boff16 + {8'd0, wstrb_lo};
wire [11:0] eff_hi = boff16 + {8'd0, wstrb_hi};

// =============================================================================
// IQ hit decoder: range overlap of [eff_lo, eff_hi] with [S_i, E_i]
//   Fires on EVERY beat that overlaps the slot, not just the final beat.
//   iq_wri_vld (below) further qualifies with the final-beat check.
// =============================================================================
reg [93:0] iq_hit;

always @(*) begin : p_hit_decode
    iq_hit = 94'd0;
    if (is_iq) begin
        // --- Compute units ---
        if (eff_lo<=12'd7   && eff_hi>=12'd0  ) iq_hit[ 0]=1'b1; // INTADD      [0,7]
        if (eff_lo<=12'd13  && eff_hi>=12'd8  ) iq_hit[ 1]=1'b1; // INT8toFP16  [8,13]
        if (eff_lo<=12'd20  && eff_hi>=12'd14 ) iq_hit[ 2]=1'b1; // FP16MUL     [14,20]
        if (eff_lo<=12'd26  && eff_hi>=12'd21 ) iq_hit[ 3]=1'b1; // FP16MUL-S0  [21,26]
        if (eff_lo<=12'd33  && eff_hi>=12'd27 ) iq_hit[ 4]=1'b1; // FP16MUL-S4  [27,33]
        if (eff_lo<=12'd39  && eff_hi>=12'd34 ) iq_hit[ 5]=1'b1; // FP32ADD5    [34,39]
        if (eff_lo<=12'd46  && eff_hi>=12'd40 ) iq_hit[ 6]=1'b1; // FP32ADD8    [40,46]
        if (eff_lo<=12'd53  && eff_hi>=12'd47 ) iq_hit[ 7]=1'b1; // FPMUL       [47,53]
        if (eff_lo<=12'd60  && eff_hi>=12'd54 ) iq_hit[ 8]=1'b1; // FPADD       [54,60]
        if (eff_lo<=12'd67  && eff_hi>=12'd61 ) iq_hit[ 9]=1'b1; // FPtoFP      [61,67]
        if (eff_lo<=12'd74  && eff_hi>=12'd68 ) iq_hit[10]=1'b1; // INTtoINT    [68,74]
        if (eff_lo<=12'd81  && eff_hi>=12'd75 ) iq_hit[11]=1'b1; // FPtoINT     [75,81]
        if (eff_lo<=12'd88  && eff_hi>=12'd82 ) iq_hit[12]=1'b1; // INTtoFP     [82,88]
        if (eff_lo<=12'd95  && eff_hi>=12'd89 ) iq_hit[13]=1'b1; // LOGIC       [89,95]
        // --- Shifters ---
        if (eff_lo<=12'd117 && eff_hi>=12'd96 ) iq_hit[14]=1'b1; // SHIFTUP  [96,117]
        if (eff_lo<=12'd123 && eff_hi>=12'd118) iq_hit[15]=1'b1; // SHIFTDN [118,123]
        // --- UR-RD ---
        if (eff_lo<=12'd131 && eff_hi>=12'd124) iq_hit[16]=1'b1; // UR-RD0  [124,131]
        if (eff_lo<=12'd139 && eff_hi>=12'd132) iq_hit[17]=1'b1; // UR-RD1  [132,139]
        if (eff_lo<=12'd147 && eff_hi>=12'd140) iq_hit[18]=1'b1; // UR-RD2  [140,147]
        if (eff_lo<=12'd155 && eff_hi>=12'd148) iq_hit[19]=1'b1; // UR-RD3  [148,155]
        // --- UR-WR ---
        if (eff_lo<=12'd165 && eff_hi>=12'd156) iq_hit[20]=1'b1; // UR-WR0  [156,165]
        if (eff_lo<=12'd175 && eff_hi>=12'd166) iq_hit[21]=1'b1; // UR-WR1  [166,175]
        if (eff_lo<=12'd185 && eff_hi>=12'd176) iq_hit[22]=1'b1; // UR-WR2  [176,185]
        if (eff_lo<=12'd195 && eff_hi>=12'd186) iq_hit[23]=1'b1; // UR-WR3  [186,195]
        // --- STB/LDB ---
        if (eff_lo<=12'd208 && eff_hi>=12'd196) iq_hit[24]=1'b1; // STB     [196,208]
        if (eff_lo<=12'd227 && eff_hi>=12'd209) iq_hit[25]=1'b1; // STB-AXI [209,227]
        if (eff_lo<=12'd241 && eff_hi>=12'd228) iq_hit[26]=1'b1; // LDB     [228,241]
        if (eff_lo<=12'd261 && eff_hi>=12'd242) iq_hit[27]=1'b1; // LDB-AXI [242,261]
        // --- fixed ABI slots [28-91]: RtoVR + VIN/VOUT + reserved ---
        if (eff_lo<=12'd267 && eff_hi>=12'd262) iq_hit[28]=1'b1;
        if (eff_lo<=12'd273 && eff_hi>=12'd268) iq_hit[29]=1'b1;
        if (eff_lo<=12'd279 && eff_hi>=12'd274) iq_hit[30]=1'b1;
        if (eff_lo<=12'd285 && eff_hi>=12'd280) iq_hit[31]=1'b1;
        if (eff_lo<=12'd291 && eff_hi>=12'd286) iq_hit[32]=1'b1;
        if (eff_lo<=12'd297 && eff_hi>=12'd292) iq_hit[33]=1'b1;
        if (eff_lo<=12'd303 && eff_hi>=12'd298) iq_hit[34]=1'b1;
        if (eff_lo<=12'd309 && eff_hi>=12'd304) iq_hit[35]=1'b1;
        if (eff_lo<=12'd315 && eff_hi>=12'd310) iq_hit[36]=1'b1;
        if (eff_lo<=12'd321 && eff_hi>=12'd316) iq_hit[37]=1'b1;
        if (eff_lo<=12'd327 && eff_hi>=12'd322) iq_hit[38]=1'b1;
        if (eff_lo<=12'd333 && eff_hi>=12'd328) iq_hit[39]=1'b1;
        if (eff_lo<=12'd339 && eff_hi>=12'd334) iq_hit[40]=1'b1;
        if (eff_lo<=12'd345 && eff_hi>=12'd340) iq_hit[41]=1'b1;
        if (eff_lo<=12'd351 && eff_hi>=12'd346) iq_hit[42]=1'b1;
        if (eff_lo<=12'd357 && eff_hi>=12'd352) iq_hit[43]=1'b1;
        if (eff_lo<=12'd363 && eff_hi>=12'd358) iq_hit[44]=1'b1;
        if (eff_lo<=12'd369 && eff_hi>=12'd364) iq_hit[45]=1'b1;
        if (eff_lo<=12'd375 && eff_hi>=12'd370) iq_hit[46]=1'b1;
        if (eff_lo<=12'd381 && eff_hi>=12'd376) iq_hit[47]=1'b1;
        if (eff_lo<=12'd387 && eff_hi>=12'd382) iq_hit[48]=1'b1;
        if (eff_lo<=12'd393 && eff_hi>=12'd388) iq_hit[49]=1'b1;
        if (eff_lo<=12'd399 && eff_hi>=12'd394) iq_hit[50]=1'b1;
        if (eff_lo<=12'd405 && eff_hi>=12'd400) iq_hit[51]=1'b1;
        if (eff_lo<=12'd411 && eff_hi>=12'd406) iq_hit[52]=1'b1;
        if (eff_lo<=12'd417 && eff_hi>=12'd412) iq_hit[53]=1'b1;
        if (eff_lo<=12'd423 && eff_hi>=12'd418) iq_hit[54]=1'b1;
        if (eff_lo<=12'd429 && eff_hi>=12'd424) iq_hit[55]=1'b1;
        if (eff_lo<=12'd435 && eff_hi>=12'd430) iq_hit[56]=1'b1;
        if (eff_lo<=12'd441 && eff_hi>=12'd436) iq_hit[57]=1'b1;
        if (eff_lo<=12'd447 && eff_hi>=12'd442) iq_hit[58]=1'b1;
        if (eff_lo<=12'd453 && eff_hi>=12'd448) iq_hit[59]=1'b1;
        if (eff_lo<=12'd459 && eff_hi>=12'd454) iq_hit[60]=1'b1;
        if (eff_lo<=12'd465 && eff_hi>=12'd460) iq_hit[61]=1'b1;
        if (eff_lo<=12'd471 && eff_hi>=12'd466) iq_hit[62]=1'b1;
        if (eff_lo<=12'd477 && eff_hi>=12'd472) iq_hit[63]=1'b1;
        if (eff_lo<=12'd483 && eff_hi>=12'd478) iq_hit[64]=1'b1;
        if (eff_lo<=12'd489 && eff_hi>=12'd484) iq_hit[65]=1'b1;
        if (eff_lo<=12'd495 && eff_hi>=12'd490) iq_hit[66]=1'b1;
        if (eff_lo<=12'd501 && eff_hi>=12'd496) iq_hit[67]=1'b1;
        if (eff_lo<=12'd507 && eff_hi>=12'd502) iq_hit[68]=1'b1;
        if (eff_lo<=12'd513 && eff_hi>=12'd508) iq_hit[69]=1'b1;
        if (eff_lo<=12'd519 && eff_hi>=12'd514) iq_hit[70]=1'b1;
        if (eff_lo<=12'd525 && eff_hi>=12'd520) iq_hit[71]=1'b1;
        if (eff_lo<=12'd531 && eff_hi>=12'd526) iq_hit[72]=1'b1;
        if (eff_lo<=12'd537 && eff_hi>=12'd532) iq_hit[73]=1'b1;
        if (eff_lo<=12'd543 && eff_hi>=12'd538) iq_hit[74]=1'b1;
        if (eff_lo<=12'd549 && eff_hi>=12'd544) iq_hit[75]=1'b1;
        if (eff_lo<=12'd555 && eff_hi>=12'd550) iq_hit[76]=1'b1;
        if (eff_lo<=12'd561 && eff_hi>=12'd556) iq_hit[77]=1'b1;
        if (eff_lo<=12'd567 && eff_hi>=12'd562) iq_hit[78]=1'b1;
        if (eff_lo<=12'd573 && eff_hi>=12'd568) iq_hit[79]=1'b1;
        if (eff_lo<=12'd579 && eff_hi>=12'd574) iq_hit[80]=1'b1;
        if (eff_lo<=12'd585 && eff_hi>=12'd580) iq_hit[81]=1'b1;
        if (eff_lo<=12'd591 && eff_hi>=12'd586) iq_hit[82]=1'b1;
        if (eff_lo<=12'd597 && eff_hi>=12'd592) iq_hit[83]=1'b1;
        if (eff_lo<=12'd603 && eff_hi>=12'd598) iq_hit[84]=1'b1;
        if (eff_lo<=12'd609 && eff_hi>=12'd604) iq_hit[85]=1'b1;
        if (eff_lo<=12'd615 && eff_hi>=12'd610) iq_hit[86]=1'b1;
        if (eff_lo<=12'd621 && eff_hi>=12'd616) iq_hit[87]=1'b1;
        if (eff_lo<=12'd627 && eff_hi>=12'd622) iq_hit[88]=1'b1;
        if (eff_lo<=12'd633 && eff_hi>=12'd628) iq_hit[89]=1'b1;
        if (eff_lo<=12'd639 && eff_hi>=12'd634) iq_hit[90]=1'b1;
        if (eff_lo<=12'd645 && eff_hi>=12'd640) iq_hit[91]=1'b1;
        // --- DS / SMI_DS_T ---
        if (eff_lo<=12'd655 && eff_hi>=12'd646) iq_hit[92]=1'b1; // DS        [646,655]
        if (eff_lo<=12'd661 && eff_hi>=12'd656) iq_hit[93]=1'b1; // SMI_DS_T  [656,661]
    end
end

// =============================================================================
// iq_wri_vld: qualified hit — only HIGH on the FINAL beat of each IQ slot
//   Final beat = the 16-byte beat that contains the last byte E_i.
//   boff16 == BOFF_i guarantees we are in that beat.
//   v15: additionally require the committing block's accumulated byte mask
//   to cover every cell byte residing in this block (completeness gate) —
//   a torn/partial fragment of the final beat can no longer commit early,
//   and the completing fragment commits exactly once with the merged image.
// =============================================================================
function automatic complete;
    input [15:0] mask;
    input [15:0] req;
    begin
        complete = ((mask & req) == req);
    end
endfunction

// Channels 0-27, 92, 93: explicit
assign iq_wri_vld[ 0] = iq_hit[ 0] && (boff16 == BOFF_0 ) && complete(win_mask, REQ_0 );
assign iq_wri_vld[ 1] = iq_hit[ 1] && (boff16 == BOFF_1 ) && complete(win_mask, REQ_1 );
assign iq_wri_vld[ 2] = iq_hit[ 2] && (boff16 == BOFF_2 ) && complete(win_mask, REQ_2 );
assign iq_wri_vld[ 3] = iq_hit[ 3] && (boff16 == BOFF_3 ) && complete(win_mask, REQ_3 );
assign iq_wri_vld[ 4] = iq_hit[ 4] && (boff16 == BOFF_4 ) && complete(win_mask, REQ_4 );
assign iq_wri_vld[ 5] = iq_hit[ 5] && (boff16 == BOFF_5 ) && complete(win_mask, REQ_5 );
assign iq_wri_vld[ 6] = iq_hit[ 6] && (boff16 == BOFF_6 ) && complete(win_mask, REQ_6 );
assign iq_wri_vld[ 7] = iq_hit[ 7] && (boff16 == BOFF_7 ) && complete(win_mask, REQ_7 );
assign iq_wri_vld[ 8] = iq_hit[ 8] && (boff16 == BOFF_8 ) && complete(win_mask, REQ_8 );  // FPADD
assign iq_wri_vld[ 9] = iq_hit[ 9] && (boff16 == BOFF_9 ) && complete(win_mask, REQ_9 );
assign iq_wri_vld[10] = iq_hit[10] && (boff16 == BOFF_10) && complete(win_mask, REQ_10);
assign iq_wri_vld[11] = iq_hit[11] && (boff16 == BOFF_11) && complete(win_mask, REQ_11);
assign iq_wri_vld[12] = iq_hit[12] && (boff16 == BOFF_12) && complete(win_mask, REQ_12);
assign iq_wri_vld[13] = iq_hit[13] && (boff16 == BOFF_13) && complete(win_mask, REQ_13);
assign iq_wri_vld[14] = iq_hit[14] && (boff16 == BOFF_14) && complete(win_mask, REQ_14);
assign iq_wri_vld[15] = iq_hit[15] && (boff16 == BOFF_15) && complete(win_mask, REQ_15);
assign iq_wri_vld[16] = iq_hit[16] && (boff16 == BOFF_16) && complete(win_mask, REQ_16);
assign iq_wri_vld[17] = iq_hit[17] && (boff16 == BOFF_17) && complete(win_mask, REQ_17);
assign iq_wri_vld[18] = iq_hit[18] && (boff16 == BOFF_18) && complete(win_mask, REQ_18);
assign iq_wri_vld[19] = iq_hit[19] && (boff16 == BOFF_19) && complete(win_mask, REQ_19);
assign iq_wri_vld[20] = iq_hit[20] && (boff16 == BOFF_20) && complete(win_mask, REQ_20);
assign iq_wri_vld[21] = iq_hit[21] && (boff16 == BOFF_21) && complete(win_mask, REQ_21);
assign iq_wri_vld[22] = iq_hit[22] && (boff16 == BOFF_22) && complete(win_mask, REQ_22);
assign iq_wri_vld[23] = iq_hit[23] && (boff16 == BOFF_23) && complete(win_mask, REQ_23);
assign iq_wri_vld[24] = iq_hit[24] && (boff16 == BOFF_24) && complete(win_mask, REQ_24);
assign iq_wri_vld[25] = iq_hit[25] && (boff16 == BOFF_25) && complete(win_mask, REQ_25);
assign iq_wri_vld[26] = iq_hit[26] && (boff16 == BOFF_26) && complete(win_mask, REQ_26);
assign iq_wri_vld[27] = iq_hit[27] && (boff16 == BOFF_27) && complete(win_mask, REQ_27);
assign iq_wri_vld[92] = iq_hit[92] && (boff16 == BOFF_92) && complete(win_mask, REQ_92);
assign iq_wri_vld[93] = iq_hit[93] && (boff16 == BOFF_93) && complete(win_mask, REQ_93);

// Channels 28-91 (RtoVR): generate loop
// S_r = 262+6r, E_r = 267+6r, EB_r = E_r/16, BOFF_r = EB_r*16
// BS_r = (S_r - EB_r*16 + 32)*8
// REQ_r = block lanes [max(S_r-BOFF_r,0), E_r-BOFF_r]
genvar r;
generate
    for (r = 0; r < 64; r = r + 1) begin : gen_rtovr_vld
        localparam integer S_r    = 262 + 6*r;
        localparam integer E_r    = 267 + 6*r;
        localparam integer EB_r   = E_r / 16;
        localparam integer BOFF_r = EB_r * 16;
        localparam integer BS_r   = (S_r - EB_r*16 + 32) * 8;
        localparam integer LO_r   = (S_r > BOFF_r) ? (S_r - BOFF_r) : 0;
        localparam [15:0] REQ_r   = (((32'h1 << (E_r - BOFF_r + 1)) - 32'h1)
                                     & ~((32'h1 << LO_r) - 32'h1));
        assign iq_wri_vld[28+r]   = iq_hit[28+r] && (boff16 == BOFF_r[11:0])
                                    && complete(win_mask, REQ_r);
    end
endgenerate

// =============================================================================
// iq_wri_data_all: tight-packed per-channel instruction data
//
//  Each channel i: w_data_bus[OFF_i +: W_i] = concat_data[BS_i +: W_i]
//  On the final beat, concat_data contains the full instruction assembled
//  from up to 3 consecutive beats. The static BS_i locates the first payload
//  bit regardless of beat-boundary alignment.
//
//  Protocol assumption: the host writes all bytes of one instruction in
//  consecutive, in-order 16-byte beats without interleaving other IQ beats.
// =============================================================================
wire [IQ_WRI_DATA_ALL_W-1:0] w_data_bus;

// Channels 0-27, 92, 93
assign w_data_bus[OFF_0  +: W0 ] = concat_data[BS_0  +: W0 ];
assign w_data_bus[OFF_1  +: W1 ] = concat_data[BS_1  +: W1 ];
assign w_data_bus[OFF_2  +: W2 ] = concat_data[BS_2  +: W2 ];
assign w_data_bus[OFF_3  +: W3 ] = concat_data[BS_3  +: W3 ];
assign w_data_bus[OFF_4  +: W4 ] = concat_data[BS_4  +: W4 ];
assign w_data_bus[OFF_5  +: W5 ] = concat_data[BS_5  +: W5 ];
assign w_data_bus[OFF_6  +: W6 ] = concat_data[BS_6  +: W6 ];
assign w_data_bus[OFF_7  +: W7 ] = concat_data[BS_7  +: W7 ];
assign w_data_bus[OFF_8  +: W8 ] = concat_data[BS_8  +: W8 ];   // FPADD
assign w_data_bus[OFF_9  +: W9 ] = concat_data[BS_9  +: W9 ];
assign w_data_bus[OFF_10 +: W10] = concat_data[BS_10 +: W10];
assign w_data_bus[OFF_11 +: W11] = concat_data[BS_11 +: W11];
assign w_data_bus[OFF_12 +: W12] = concat_data[BS_12 +: W12];
assign w_data_bus[OFF_13 +: W13] = concat_data[BS_13 +: W13];
assign w_data_bus[OFF_14 +: W14] = concat_data[BS_14 +: W14];
assign w_data_bus[OFF_15 +: W15] = concat_data[BS_15 +: W15];
assign w_data_bus[OFF_16 +: W16] = concat_data[BS_16 +: W16];
assign w_data_bus[OFF_17 +: W17] = concat_data[BS_17 +: W17];
assign w_data_bus[OFF_18 +: W18] = concat_data[BS_18 +: W18];
assign w_data_bus[OFF_19 +: W19] = concat_data[BS_19 +: W19];
assign w_data_bus[OFF_20 +: W20] = concat_data[BS_20 +: W20];
assign w_data_bus[OFF_21 +: W21] = concat_data[BS_21 +: W21];
assign w_data_bus[OFF_22 +: W22] = concat_data[BS_22 +: W22];
assign w_data_bus[OFF_23 +: W23] = concat_data[BS_23 +: W23];
assign w_data_bus[OFF_24 +: W24] = concat_data[BS_24 +: W24];
assign w_data_bus[OFF_25 +: W25] = concat_data[BS_25 +: W25];
assign w_data_bus[OFF_26 +: W26] = concat_data[BS_26 +: W26];
assign w_data_bus[OFF_27 +: W27] = concat_data[BS_27 +: W27];
assign w_data_bus[OFF_92 +: W92] = concat_data[BS_92 +: W92];
assign w_data_bus[OFF_93 +: W93] = concat_data[BS_93 +: W93];

// Channels 28-91: generate loop
generate
    for (r = 0; r < 64; r = r + 1) begin : gen_rtovr_data
        localparam integer S_r2   = 262 + 6*r;
        localparam integer E_r2   = 267 + 6*r;
        localparam integer EB_r2  = E_r2 / 16;
        localparam integer BS_r2  = (S_r2 - EB_r2*16 + 32) * 8;
        assign w_data_bus[OFF_28 + r*W_RTOVR +: W_RTOVR] = concat_data[BS_r2 +: W_RTOVR];
    end
endgenerate

assign iq_wri_data_all = w_data_bus;

// =============================================================================
// Write Address Generation: dec_sid(2b) + local_addr_cnt(parameterized)
// =============================================================================
reg [IQ_LOCAL_ADDR_WIDTH-1:0] q_addr_cnt [93:0];
reg                          axi_addr_clr_d;
wire                         axi_addr_clr_rise;

assign axi_addr_clr_rise = axi_addr_clr & ~axi_addr_clr_d;

integer k;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (k=0; k<94; k=k+1) q_addr_cnt[k] <= 'd0;
    end else begin
        for (k=0; k<94; k=k+1) begin
            if (iq_wri_vld[k]) q_addr_cnt[k] <= q_addr_cnt[k] + 1'b1;
            else if (axi_addr_clr_rise) q_addr_cnt[k] <= 'd0;
        end
    end
end

// =============================================================================
// v15 merged-window registers
//   same block (boff16 == cur_tag): byte-merge into cur image, mask |= wstrb
//   new block: advance {pprev, prev, cur}; cur = wstrb-gated beat, tag = boff16
//   axi_addr_clr_rise: invalidate tags/masks with q_addr_cnt (stage boundary)
// =============================================================================
assign same_blk = (boff16 == cur_tag);
assign win_cur  = same_blk ? merge_wstrb(cur_data, gif_wdata, gif_wstrb)
                           : merge_wstrb({DATA_WIDTH{1'b0}}, gif_wdata, gif_wstrb);
assign win_mask = same_blk ? (cur_mask | gif_wstrb) : gif_wstrb;
assign win_prev = same_blk ? prev_data      : cur_data;
assign win_pprev= same_blk ? prev_prev_data : prev_data;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        cur_data       <= {DATA_WIDTH{1'b0}};
        prev_data      <= {DATA_WIDTH{1'b0}};
        prev_prev_data <= {DATA_WIDTH{1'b0}};
        cur_mask       <= {(DATA_WIDTH/8){1'b0}};
        prev_mask      <= {(DATA_WIDTH/8){1'b0}};
        prev_prev_mask <= {(DATA_WIDTH/8){1'b0}};
        cur_tag        <= 12'hFFF;      // impossible boff16 -> first beat is a new block
    end else if (axi_addr_clr_rise) begin
        cur_mask       <= {(DATA_WIDTH/8){1'b0}};
        prev_mask      <= {(DATA_WIDTH/8){1'b0}};
        prev_prev_mask <= {(DATA_WIDTH/8){1'b0}};
        cur_tag        <= 12'hFFF;
    end else if (is_iq && (|gif_wstrb)) begin  // v16: zero-wstrb beats never merge/advance window
        if (boff16 == cur_tag) begin
            cur_data <= merge_wstrb(cur_data, gif_wdata, gif_wstrb);
            cur_mask <= cur_mask | gif_wstrb;
        end else begin
            prev_prev_data <= prev_data;
            prev_prev_mask <= prev_mask;
            prev_data      <= cur_data;
            prev_mask      <= cur_mask;
            cur_data       <= merge_wstrb({DATA_WIDTH{1'b0}}, gif_wdata, gif_wstrb);
            cur_mask       <= gif_wstrb;
            cur_tag        <= boff16;
        end
    end
end

always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
        axi_addr_clr_d <= 1'b0;
    else
        axi_addr_clr_d <= axi_addr_clr;
end

genvar qi;
generate
    for (qi = 0; qi < 94; qi = qi + 1) begin : gen_addr
        // Post-increment logic: the sampled q_addr_cnt is assigned to wire,
        // ensuring the first wri_vld corresponds to addr 0.
        assign iq_wri_addr[qi*IQ_WRI_ADDR_WIDTH +: IQ_WRI_ADDR_WIDTH] = {dec_sid, q_addr_cnt[qi]};
    end
endgenerate

// =============================================================================
// v13 ⑦ per-sub-queue IQ beat 计数（判别 H-A：beat 是否到达 dispatcher）
//   语义与 q_addr_cnt 对齐：axi_addr_clr_rise 清零（= stage 起点），此后
//   每个新鲜 IQ 拍（is_iq）按 dec_sid 分桶 +1。host 侧期望值 = 下载 beat 数。
// =============================================================================
reg [15:0] r_sid_beat_cnt [3:0];
integer sk;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (sk=0; sk<4; sk=sk+1) r_sid_beat_cnt[sk] <= 16'd0;
    end else if (axi_addr_clr_rise) begin
        for (sk=0; sk<4; sk=sk+1) r_sid_beat_cnt[sk] <= 16'd0;
    end else if (is_iq) begin
        r_sid_beat_cnt[dec_sid] <= r_sid_beat_cnt[dec_sid] + 1'b1;
    end
end

assign dbg_sid_beat_cnt = {r_sid_beat_cnt[3], r_sid_beat_cnt[2],
                           r_sid_beat_cnt[1], r_sid_beat_cnt[0]};

// =============================================================================
// v13 ⑦b q_addr_cnt 直读 flatten（纯连线，零逻辑；判 M1 同格吞并）
// =============================================================================
genvar qf;
generate
    for (qf = 0; qf < 94; qf = qf + 1) begin : gen_dbg_qacnt
        assign dbg_q_addr_cnt[qf*IQ_LOCAL_ADDR_WIDTH +: IQ_LOCAL_ADDR_WIDTH] = q_addr_cnt[qf];
    end
endgenerate

// =============================================================================
// CSR path
// =============================================================================
// 2026-11-02 §25 修复：wstrb 限定的 per-lane 并行写。
// 旧实现两病：(a) 一拍只写 addr[3:2] 单字 —— XDMA 合并背靠背写为多字拍时 lane1-3 静默丢；
//            (b) 不看 wstrb —— 降宽填充拍（wstrb=0）在 CSR 区构成幻影写（@0x20=START/@0x24=DONE）。
// 现：lane k 的写选通 = 该拍 wstrb 对应 4 字节任一位有效；填充拍自然无写；多字拍全部落地。
wire csr_beat = is_ctrl && gif_write;
assign cfg_reg_we[0] = csr_beat && (|gif_wstrb[3:0]);
assign cfg_reg_we[1] = csr_beat && (|gif_wstrb[7:4]);
assign cfg_reg_we[2] = csr_beat && (|gif_wstrb[11:8]);
assign cfg_reg_we[3] = csr_beat && (|gif_wstrb[15:12]);
assign cfg_reg_addr  = gif_addr[11:0];
assign cfg_wdata     = gif_wdata;

// gif_ready: always accept (smi_iq FIFO absorbs; backpressure handled externally)
assign gif_ready = 1'b1;

// =============================================================================
// Simulation diagnostics
// =============================================================================
`ifndef SYNTHESIS
always @(posedge clk) begin : p_diag
    if (gif_valid && gif_write) begin
        if (is_ctrl) begin
            $display("[DISP] @%0t | CSR  addr=0x%08X we=%04b data=0x%032X",
                     $time, gif_addr, cfg_reg_we, cfg_wdata);
        end else if (is_iq) begin
            $display("[DISP] @%0t | IQ   addr=0x%08X boff16=0x%03X sid=%0d eff=[%0d,%0d] wstrb=%016b hit=%094b vld=%094b",
                     $time, gif_addr, boff16, dec_sid, eff_lo, eff_hi,
                     gif_wstrb, iq_hit, iq_wri_vld);
            // CP1: FPADD final-beat commit (slot [54,60], BOFF=48)
            if (iq_wri_vld[8])
                $display("[CP1_DISP] @%0t | FPADD VLD | data[50:0]=%051b | concat[304+:51]=%051b",
                         $time, w_data_bus[OFF_8 +: 51], concat_data[BS_8 +: 51]);
            
            // Explicit 12-instruction check
            begin : disp_loop
                integer m;
                for (m=0; m<94; m=m+1) begin
                    if (iq_wri_vld[m])
                        $display("[IQ_WRI_CHECK] @%0t | IQ[%02d] GRADUATED | Data(RAW): %h", $time, m, iq_wri_data_all[m*256 +: 128]);
                end
            end
        end
    end
    // Warn: IQ write beat hits no slot
    if (is_iq && (iq_hit == 94'd0))
        $display("[DISP_WARN] @%0t | No IQ slot hit! boff16=0x%03X eff=[%0d,%0d] wstrb=%016b",
                 $time, boff16, eff_lo, eff_hi, gif_wstrb);
    // Warn: empty wstrb on IQ write
    if (is_iq && (gif_wstrb == 16'h0))
        $display("[DISP_WARN] @%0t | All-zero wstrb on IQ write! addr=0x%08X",
                 $time, gif_addr);
end
`endif

endmodule
// smi_axi_dispatcher – Rev4 (cross-dataline 384-bit window, wstrb-combined hit)
