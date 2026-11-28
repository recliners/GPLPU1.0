//=========================================================================
// Project:     AIACC
// File:        smi_iq_iic.v
// Module:      smi_iq_iic
// Author:      zhuzhenglong
// Email:       zhuzhenglong@inchitech.com
// Created:     2026-1-7
// Modified:    2025-1-7
// Version:     v0.1
//=========================================================================

// Description:
// 

// Parameters:
// 

//=========================================================================
// Revision History:
// v0.1 - 2026-1-7  - Initial version
//
//=========================================================================
`timescale 1ns/1ps

module smi_iq_iic #(
    parameter  PARA_IQ_ID                = 1,
    parameter  EN_EMBED                  = 1,
    parameter  BIT_EMBED                 = 3,
    parameter  EMBED_MSB_BIT             = 10,
    parameter  EN_EMBED_END              = 1,
    parameter  BITS_EMBED_END            = 6,
    parameter  EMBED_END_MSB_BIT         = 10,
    parameter  EN_LOOPS                  = 1,
    parameter  BITS_LOOPS                = 10,
    parameter  LOOPS_MSB_BIT             = 10,
    parameter  EN_COND                   = 1,
    parameter  BITS_COND                 = 7,
    parameter  COND_MSB_BIT              = 10,
    parameter  EN_DLY                    = 1,
    parameter  BITS_DLY                  = 3,
    parameter  DLY_MSB_BIT               = 10,
    parameter  EN_INC                    = 1,
    parameter  BITS_INC                  = 4,
    parameter  INC_MSB_BIT               = 10,
    parameter  EN_INC_EMBED              = 1,
    parameter  BITS_INC_EMBED            = 6,
    parameter  INC_EMBED_MSB_BIT         = 10,
    parameter  MIN_HIGH                  = 10,
    parameter  MIN_LOW                   = 10,
    parameter  BIT_CODE                  = 10,
    // EXTRA has no separate addr: default 0 (consistent with smi_iq / smi_top; IQ14 shiftup is EXTRA_DATA only)
    parameter  EXTRA_ADDR                = 0,
    parameter  EXTRA_DATA                = 1,
    parameter  WR_INST_WIDTH             = 32,
    parameter  WR_ADDR_WIDTH             = 32,  
    parameter  WR_DATA_WIDTH             = 32,
    parameter  SMI_IQ_AMOUNT             = 32,
    parameter  RD_ADDR_WIDTH             = 5,    //$clog2(INSTQ_DEPTH)
    parameter  INSTQ_DEPTH               = 32,
    parameter  RD_DATA_WIDTH             = WR_INST_WIDTH + WR_ADDR_WIDTH + WR_DATA_WIDTH,
    parameter  DLY_DATA_WIDTH            = (EXTRA_ADDR && EXTRA_DATA) ? (1+2+1+BITS_COND + BITS_DLY + WR_ADDR_WIDTH + WR_DATA_WIDTH + BIT_CODE) : 
                                            EXTRA_ADDR                ? (1+2+1+BITS_COND + BITS_DLY + WR_ADDR_WIDTH + BIT_CODE)                 : 
                                            EXTRA_DATA                ? (1+2+1+BITS_COND + BITS_DLY + WR_DATA_WIDTH + BIT_CODE)                 : (1+2+1+BITS_COND + BITS_DLY + BIT_CODE),
    parameter  DLY_BIT_CODE              = (EXTRA_ADDR && EXTRA_DATA) ? (WR_ADDR_WIDTH + BIT_CODE) :
                                            EXTRA_ADDR                ? (WR_ADDR_WIDTH + BIT_CODE) :
                                            EXTRA_DATA                ? (BIT_CODE)                 : BIT_CODE,
    parameter  MICRO_ADDR_WIDTH          = 2
)(
    input                                clk,
    input                                rst_n,

    //instruction
    input        [SMI_IQ_AMOUNT-1:0]     inst_rdy_in,
    input        [31:0]                  inst_jump_in,

    //data from iq memory
    input                                rdi_start,
    input        [1:0]                   rdi_iqsid,
    output reg                           rdi_addr_valid,
    output reg   [RD_ADDR_WIDTH-1:0]     rdi_addr,
    input                                rdi_data_valid,
    input        [RD_DATA_WIDTH-1:0]     rdi_data,
    input                                rdi_done,   // program done (from inst_queen): used to return the FSM to IDLE

    //write instruction amount every iqsid
    input        [7:0]                   inst_amount_siq0,
    input        [7:0]                   inst_amount_siq1,
    input        [7:0]                   inst_amount_siq2,
    input        [7:0]                   inst_amount_siq3,    
    input        [RD_ADDR_WIDTH-1:0]     inst_siq0_base_addr,
    input        [RD_ADDR_WIDTH-1:0]     inst_siq1_base_addr,
    input        [RD_ADDR_WIDTH-1:0]     inst_siq2_base_addr,
    input        [RD_ADDR_WIDTH-1:0]     inst_siq3_base_addr,

    //to dly module
    output reg                           dly_data_valid,
    output reg   [DLY_DATA_WIDTH-1:0]    dly_data,
    input                                dly_queen_afull,

    // F2 (2026-11-15): AGU iter×stride 补丁积（ctrl_regs loop FSM 产；
    // 仅 PARA_IQ_ID 25/27 有消费路径，其余实例恒接 0，generate 关断）
    input        [39:0]                  f2_patch_b,
    input        [39:0]                  f2_patch_zp,
    input        [39:0]                  f2_patch_scale,
    input        [39:0]                  f2_patch_store,
    // F2 相位模式（CSR 0x108[0]，host 需求 §7.3/§7.4 两协议自选）：
    //   0 = 单 launch 整段取指（65/173 拍连续流）：首拍清 bank prologue 落组 0 不补，
    //       其后 (k-1) mod 4 = A/B/zp/scale 组循环；
    //   1 = per-stage 取指（每 load stage 4 拍 + stage_0 单拍）：无 prologue 豁免，
    //       每段内 0/1/2/3 = A/B/zp/scale 严格对齐（§7.1 修正案字面语义）。
    input                                f2_phase_mode,
    // F2 路线二 (2026-11-20) bank 窗：补丁积（字节单位 = iter×F2_BANK_STRIDE，ctrl_regs
    //   loop FSM 产）+ 累加模式位（0=K-split：b6/b7/清拍不步进 / 1=N-rows：一并步进）。
    //   消费面 = lane 16-23（UR 读/写口词地址域）与 lane 24/26（STB-U 排干源 / LDB-U 写
    //   目地，含清 bank 拍）——bank 命中 {1,4,5}∪(N-rows){6,7} 时施加；stride=0 全零位级
    //   等价现状。lane 25/27 的 HBM 侧步进仍走既有 f2_patch_* 通道不变。
    input        [15:0]                  f2_bank_patch,
    input                                f2_acc_mode,

    output       [7:0]                   error_iic,
    output                               jump_last,
    output                               jump_flag,
    output       [7:0]                   jump_len
);

parameter  INST_JUMP_MSB_BIT       = 7;
parameter  INST_JUMP_WIDTH         = 8;

localparam  IDLE                   = 8'b00000001;
localparam  FETCH_DECODE           = 8'b00000010;
localparam  LOOP_PARA_SET          = 8'b00000100;
localparam  EMBED_LOOP_CYCLE       = 8'b00001000;
localparam  JUMP_ADDR              = 8'b00010000;
localparam  LOOP_CYCLE             = 8'b00100000;
localparam  EXE_EMBED0_INST        = 8'b01000000;
localparam  EXE_ARRAY_INST         = 8'b10000000;

reg  [7:0]                          r_current_state;
reg  [7:0]                          r_next_state;
reg  [7:0]                          r_state;
reg  [BITS_LOOPS-1:0]               r_embed_lev0_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev1_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev2_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev3_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev4_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev5_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev6_loop;
reg  [BITS_LOOPS-1:0]               r_embed_lev0_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev1_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev2_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev3_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev4_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev5_cnt;
reg  [BITS_LOOPS-1:0]               r_embed_lev6_cnt;
reg  [BITS_INC-1:0]                 r_inc;
reg  [BITS_COND-1:0]                r_cond;
reg  [BITS_DLY-1:0]                 r_dly;
reg  [BITS_INC_EMBED-1:0]           r_inc_embed;
reg  [BITS_EMBED_END-1:0]           r_embed_end;
reg  [BITS_EMBED_END-1:0]           r_embed_end_prev;
reg  [7:0]                          r_jump_code;
reg  [7:0]                          r_inst_siq_cnt;
reg  [BITS_LOOPS-1:0]               r_loops_cnt;
reg  [BITS_INC-1:0]                 r_inc_lev1;
reg  [BITS_INC-1:0]                 r_inc_lev2;
reg  [BITS_INC-1:0]                 r_inc_lev3;
reg  [BITS_INC-1:0]                 r_inc_lev4;
reg  [BITS_INC-1:0]                 r_inc_lev5;
reg  [BITS_INC-1:0]                 r_inc_lev6;
// ipset fix: several arms drop a next-instruction fetch when dly_queen_afull
// is 1 at the arming cycle, but never retry it, so the stream hangs once the
// lost fetch was the last request sent to inst_queen (inst_queen only ships
// data for requests it has registered).  r_fetch_pending remembers such a
// lost fetch and re-issues it in FETCH_DECODE as soon as the delay queue has
// room again.  Drop sites patched: FETCH_DECODE normal-instruction arm (the
// one hit by fpadd-class streams: embed==7 NOP/first instructions), the
// FETCH_DECODE embed0 arms, the EXE_EMBED0_INST loop-exit arms
// (embed_end==0 and all-levels-done), and the LOOP_PARA_SET tail arm.
reg                                   r_fetch_pending;

// ---------------- v12 (2026-11-04 §37) F5 ----------------
// The inst_queen start queue can pop a start before this stage's SGDMA writes have landed
// (doorbell/write race): inst_amount==0 at pop. The old IDLE fired the first fetch
// immediately at base=all-ones and dropped the start when dly_queen_afull; both outcomes
// were unrecoverable (virgin-slot fetch / lost start). Latch the start here and hold the
// first fetch until the lane reports a nonzero amount; inst_queen's F1 range gate + request
// hold then throttle the rest of the stream to the write landing rate. In the normal
// protocol (writes complete before doorbell) amount!=0 already at pop -> zero behavior change.
reg                                   r_start_pending;
wire                                  w_cur_amount_nonzero;
assign w_cur_amount_nonzero            = ((rdi_iqsid == 2'b00) && (inst_amount_siq0 != 8'd0)) ||
                                         ((rdi_iqsid == 2'b01) && (inst_amount_siq1 != 8'd0)) ||
                                         ((rdi_iqsid == 2'b10) && (inst_amount_siq2 != 8'd0)) ||
                                         ((rdi_iqsid == 2'b11) && (inst_amount_siq3 != 8'd0));

always @(posedge clk) begin
    if(!rst_n) begin
        r_start_pending                           <= 1'b0;
    end else if((r_current_state == IDLE) && (rdi_start || r_start_pending) && ~dly_queen_afull && w_cur_amount_nonzero) begin
        r_start_pending                           <= 1'b0;    // first fetch fires this cycle -> consume
    end else if((r_current_state == IDLE) && rdi_start) begin
        r_start_pending                           <= 1'b1;    // lane not armed yet (or queue full): hold the start
    end
end

wire                                w_siq0_jump_overflow;
wire                                w_siq1_jump_overflow;
wire                                w_siq2_jump_overflow;
wire                                w_siq3_jump_overflow;
wire                                w_siq0_jump_underflow;
wire                                w_siq1_jump_underflow;
wire                                w_siq2_jump_underflow;
wire                                w_siq3_jump_underflow;
wire [BIT_CODE-1:0]                 w_code;
wire [INST_JUMP_WIDTH-1:0]          w_jump_comp;              //Two's Complement
wire [INST_JUMP_WIDTH-2:0]          w_jump_minus_comp;
wire [BITS_INC-1:0]                 w_inc_comp;               //Two's Complement
wire [BITS_INC-1:0]                 w_inc_minus_comp;
wire [MIN_HIGH-MIN_LOW:0]           w_min_base_addr;
wire [BITS_INC-1:0]                 w_inc;
wire [BIT_EMBED-1:0]                w_embed;
wire                                w_jump;
wire [7:0]                          w_jump_code;
wire                                w_valid;
wire [BITS_LOOPS-1:0]               w_loops;
wire [BITS_COND-1:0]                w_cond;
wire [BITS_DLY-1:0]                 w_dly;
wire [BITS_LOOPS-1:0]               w_embed_lev_loop;
wire                                w_jump_symbol;            //jump compare symbol
wire [1:0]                          w_jump_judge;
wire [31:0]                         w_jump_compare_val;
wire                                w_jump_last;
wire [BITS_INC_EMBED-1:0]           w_inc_embed;
wire [DLY_BIT_CODE-1:0]             w_new_code_tmp;
wire [DLY_BIT_CODE-1:0]             w_new_code_tmp_iq_normal;
wire [DLY_BIT_CODE-1:0]             w_new_code_tmp_iq_eq_2;
wire [DLY_BIT_CODE-1:0]             w_new_code;
wire [DLY_BIT_CODE-1:0]             w_specical_new_code;
wire                                w_siq_is_empty;
wire                                w_relate_cond_smc;
wire [MICRO_ADDR_WIDTH-1:0]         w_operate_micro_addr;    //SMC operate's micro instruction address
wire [MICRO_ADDR_WIDTH-1:0]         w_operate_micro_addr_base; //F2 前原值（lev 偏移全 0 时 = gr_base 直通）
wire [BIT_CODE-1:0]                 w_operate_micro;         //SMC operate's micro instruction
wire [BITS_EMBED_END-1:0]           w_embed_end;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev0_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev1_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev2_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev3_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev4_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev5_addr_offset;
wire [MICRO_ADDR_WIDTH-1:0]         w_lev6_addr_offset;
wire [RD_ADDR_WIDTH-1:0]            w_siq_base_addr;

wire [RD_DATA_WIDTH-1:0]            w_rdi_data_sel;
reg                                 r_exe_array_inst_flag;
reg  [RD_DATA_WIDTH-1:0]            r_array_embed0_data;
reg  [RD_ADDR_WIDTH-1:0]            r_wr_embed0_inst_cnt;
reg  [RD_ADDR_WIDTH-1:0]            r_rd_embed0_inst_cnt;

// The level-0 replay cache is written synchronously and sampled into
// r_array_embed0_data on a clock edge, but the original array was embedded in
// the large control always block.  Vivado therefore expanded all 128 words
// into FFs in every IQ.  Isolate the single write/asynchronous read memory so
// it infers distributed RAM while preserving the existing sampled-read cycle.
wire                                w_embed0_mem_we;
wire [RD_ADDR_WIDTH-1:0]            w_embed0_mem_raddr;
wire [RD_DATA_WIDTH-1:0]            w_embed0_mem_rdata;
wire                                w_embed0_mem_read_next;

assign w_embed0_mem_we = rdi_data_valid && (w_embed == 3'd0) &&
                         (((r_current_state == FETCH_DECODE) && EN_EMBED) ||
                          (r_current_state == LOOP_PARA_SET));
assign w_embed0_mem_read_next =
    (r_current_state == EXE_ARRAY_INST) && !dly_queen_afull &&
    (r_embed_lev0_cnt == w_embed_lev_loop) &&
    !(((r_rd_embed0_inst_cnt + 1'b1) == r_wr_embed0_inst_cnt) ||
      (r_wr_embed0_inst_cnt == {{(RD_ADDR_WIDTH-1){1'b0}}, 1'b1}));
assign w_embed0_mem_raddr = w_embed0_mem_read_next ?
                            (r_rd_embed0_inst_cnt + 1'b1) :
                            {RD_ADDR_WIDTH{1'b0}};

smi_iq_embed0_dist_ram #(
    .DATA_WIDTH (RD_DATA_WIDTH),
    .ADDR_WIDTH (RD_ADDR_WIDTH),
    .DEPTH      (INSTQ_DEPTH)
) u_embed0_mem (
    .clk   (clk),
    .we    (w_embed0_mem_we),
    .waddr (r_wr_embed0_inst_cnt),
    .wdata (w_rdi_data_sel),
    .raddr (w_embed0_mem_raddr),
    .rdata (w_embed0_mem_rdata)
);

assign w_rdi_data_sel                     = r_exe_array_inst_flag ? r_array_embed0_data : rdi_data;

assign w_code                             = w_rdi_data_sel[(BIT_CODE-1):0];
assign w_jump_minus_comp                  = ~w_rdi_data_sel[INST_JUMP_MSB_BIT-1 : 0] + 7'd1;
assign w_jump_comp                        = w_rdi_data_sel[INST_JUMP_MSB_BIT] ? {1'b1, w_jump_minus_comp} :
                                                                           w_jump_code;
assign w_inc_minus_comp                   = ~w_rdi_data_sel[INC_MSB_BIT-1 -: BITS_INC-1] + 'd1;
assign w_inc_comp                         = w_rdi_data_sel[INC_MSB_BIT] ? {1'b1, w_inc_minus_comp[BITS_INC-2:0]} :
                                                                     w_inc;
assign w_min_base_addr                    = w_rdi_data_sel[MIN_HIGH:MIN_LOW];
assign w_inc                              = w_rdi_data_sel[INC_MSB_BIT -: BITS_INC];
assign w_embed                            = w_rdi_data_sel[EMBED_MSB_BIT -: BIT_EMBED];
assign w_jump                             = w_rdi_data_sel[WR_INST_WIDTH - 2];
assign w_valid                            = w_rdi_data_sel[WR_INST_WIDTH - 1];
assign w_loops                            = w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
assign w_cond                             = w_rdi_data_sel[COND_MSB_BIT -: BITS_COND];
assign w_dly                              = w_rdi_data_sel[DLY_MSB_BIT -: BITS_DLY] & {BITS_DLY{(EN_DLY==1)}} & {BITS_DLY{w_valid}};
assign w_jump_code                        = w_rdi_data_sel[7:0];
assign w_embed_end                        = w_rdi_data_sel[EMBED_END_MSB_BIT -: BITS_EMBED_END];
assign w_inc_embed                        = w_rdi_data_sel[INC_EMBED_MSB_BIT -: BITS_INC_EMBED];
assign w_jump_symbol                      = w_rdi_data_sel[42];
assign w_jump_judge                       = w_rdi_data_sel[41:40];
assign w_jump_compare_val                 = w_rdi_data_sel[39:8];
assign w_embed_lev_loop                   = w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
assign w_jump_last                        = (w_jump_judge == 2'b11);
assign w_lev0_addr_offset                 = EN_INC ? w_inc * r_embed_lev0_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev1_addr_offset                 = (w_inc_embed[0] && EN_INC) ? r_inc_lev1 * r_embed_lev1_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev2_addr_offset                 = (w_inc_embed[1] && EN_INC) ? r_inc_lev2 * r_embed_lev2_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev3_addr_offset                 = (w_inc_embed[2] && EN_INC) ? r_inc_lev3 * r_embed_lev3_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev4_addr_offset                 = (w_inc_embed[3] && EN_INC) ? r_inc_lev4 * r_embed_lev4_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev5_addr_offset                 = (w_inc_embed[4] && EN_INC) ? r_inc_lev5 * r_embed_lev5_cnt : {MICRO_ADDR_WIDTH{1'b0}};
assign w_lev6_addr_offset                 = (w_inc_embed[5] && EN_INC) ? r_inc_lev6 * r_embed_lev6_cnt : {MICRO_ADDR_WIDTH{1'b0}};

assign w_operate_micro_addr_base          = w_min_base_addr +  w_lev0_addr_offset +
                                                              (w_lev1_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[0]}}) +
                                                              (w_lev2_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[1]}}) +
                                                              (w_lev3_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[2]}}) +
                                                              (w_lev4_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[3]}}) +
                                                              (w_lev5_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[4]}}) +
                                                              (w_lev6_addr_offset & {MICRO_ADDR_WIDTH{~EN_EMBED_END[0] | ~r_embed_end_prev[5]}});

// ---------------- F2 (2026-11-15): AGU iter×stride 补丁 ----------------
// 仅 AXI 变体补 HBM 地址（补丁落在 w_operate_micro 的条目 bits[52:13] = gr_base，
// 在 dly_queen/CRU/LSU 之前，下游零改动）；其余 IQ 补丁恒 0，位级等价现状。
//   IQ27 位置白名单（host 需求 §7.1 修正版等效机制）：每 launch 的 ldb_axi 取指流
//   = 1 拍清 bank prologue + n×(A,B,zp,scale) 4-beat 组（实测 65/65/173 = 1+4×nkb）。
//   rdi_start（= queen rdi_start_new，launch/迭代级，每迭代重发）归零；首拍
//   prologue 落组 0 不补；其后 4-beat 组循环 0=A 不补 / 1=B / 2=zp / 3=scale。
//   stage_0 单拍天然隔离；跨 launch/迭代相位无漂移。
//   IQ25 store：每拍全补 iter×STRIDE_STORE（每 launch 恰 1 条 STBAXI，三形状实测一致）。
//   B 拍双发保持（2026-11-15 Gate A 发现）：实测 B 拍 LOOPS=1+INC=0x100 —— FETCH_DECODE
//   发一次 gr_base+0×INC，EXE_EMBED0_INST 再发一次 gr_base+1×INC（AGU 自增变体，F1 位流
//   已在板上跑通的现状语义）。两次发射之间 r_f2_grp 已 +1，若用当前组号，第二次发射
//   会拿到下一组（zp）的补丁。补丁随拍锁存（rdi_data_valid 拍取实时值，其后发射沿用），
//   保证同一拍的全部发射共用同一补丁 = 恒等于 t1=t0+stride 的字面语义。
wire [39:0] w_f2_patch;

generate
    if (PARA_IQ_ID == 27) begin : g_f2_ldbaxi
        reg                                   r_f2_seen_prologue;
        reg  [1:0]                            r_f2_grp;
        reg  [39:0]                           r_f2_patch_hold;
        wire [1:0]                            w_f2_sel;

        always @(posedge clk) begin
            if(!rst_n) begin
                r_f2_seen_prologue                     <= 1'b0;
                r_f2_grp                                <= 2'd0;
                r_f2_patch_hold                         <= 40'd0;
            end else if(rdi_start) begin
                r_f2_seen_prologue                     <= 1'b0;
                r_f2_grp                                <= 2'd0;
                r_f2_patch_hold                         <= 40'd0;
            end else if(rdi_data_valid) begin
                r_f2_seen_prologue                     <= 1'b1;
                r_f2_patch_hold                         <= w_f2_patch;
                // mode=1（per-stage）：无 prologue 豁免，每拍组号 +1，段内 0-3 对齐；
                // mode=0（单 launch）：首拍 prologue 只置位不进组，其后每拍 +1。
                if(f2_phase_mode || r_f2_seen_prologue)
                    r_f2_grp                            <= r_f2_grp + 2'd1;
            end
        end

        // mode=0：首拍 prologue（清 bank）固定 sel=0 = 不补（与组 0=A 同为 0 补丁，
        //   prologue/A 无需区分）；其后组循环 0=A 不补 / 1=B / 2=zp / 3=scale。
        //   注意 2'b11=3 是 scale 组，不可作 prologue 特殊值。
        // mode=1：每段从组 0 起 0=A/1=B/2=zp/3=scale（§7.1 修正案字面语义）。
        assign w_f2_sel                       = (f2_phase_mode || r_f2_seen_prologue) ? r_f2_grp : 2'd0;
        assign w_f2_patch                      = rdi_data_valid ? (((w_f2_sel == 2'd1) ? f2_patch_b     :
                                                                     (w_f2_sel == 2'd2) ? f2_patch_zp    :
                                                                     (w_f2_sel == 2'd3) ? f2_patch_scale : 40'd0)) :
                                                                    r_f2_patch_hold;
    end else if (PARA_IQ_ID == 25) begin : g_f2_stbaxi
        assign w_f2_patch                      = f2_patch_store;
    end else begin : g_f2_off
        assign w_f2_patch                      = 40'd0;
    end
endgenerate

generate
    if ((PARA_IQ_ID == 25) || (PARA_IQ_ID == 27)) begin : g_f2_agu_add
        assign w_operate_micro_addr            = w_operate_micro_addr_base + w_f2_patch;
    end else begin : g_f2_agu_bypass
        assign w_operate_micro_addr            = w_operate_micro_addr_base;
    end
endgenerate

// assign w_operate_micro                    = ((PARA_IQ_ID >= 16) && (PARA_IQ_ID <= 23)) ? {w_rdi_data_sel[(BIT_CODE-1) : 12], w_operate_micro_addr[7:0], w_rdi_data_sel[3:0]}  :     //ur read write bank 
//                                             ((PARA_IQ_ID == 24) || (PARA_IQ_ID == 26)) ? {w_rdi_data_sel[(BIT_CODE-1) : 16], w_operate_micro_addr[14:0], w_rdi_data_sel[0]}    :     //STB LDB
//                                             ((PARA_IQ_ID == 25) || (PARA_IQ_ID == 27)) ? {w_rdi_data_sel[(BIT_CODE-1) : 53], w_operate_micro_addr[39:0], w_rdi_data_sel[12:0]} :     //STB-AXI LDB-AXI
//                                             ((PARA_IQ_ID == 4 ))                       ? {w_rdi_data_sel[(BIT_CODE-1) : 4] , w_operate_micro_addr[1:0],  w_rdi_data_sel[1:0]}  :     //FP16MUL-S4567
//                                                                                           w_rdi_data_sel[(BIT_CODE-1) : 0];

generate
    if ((PARA_IQ_ID >= 16) && (PARA_IQ_ID <= 23)) begin : g_w_operate_micro_ur
        // F2 路线二 bank 窗：bank=sel[3:1]，命中 {1,4,5}(恒)∪{6,7}(N-rows) 时
        //   词地址域 micro_addr[7:0] += it×(BANK_STRIDE>>4)（字单位，同 bank 内步进；
        //   补丁值须容纳于 8b 词域 = host L0 布局约束 w(32i)≤255）
        wire        w_f2_ur_hit  = (w_rdi_data_sel[3:1] == 3'd1) || (w_rdi_data_sel[3:1] == 3'd4) || (w_rdi_data_sel[3:1] == 3'd5)
                                || (f2_acc_mode && ((w_rdi_data_sel[3:1] == 3'd6) || (w_rdi_data_sel[3:1] == 3'd7)));
        wire  [7:0] w_f2_ur_addr = w_operate_micro_addr[7:0] + f2_bank_patch[11:4];
        assign w_operate_micro = {w_rdi_data_sel[(BIT_CODE-1):12],
                                  w_f2_ur_hit ? w_f2_ur_addr : w_operate_micro_addr[7:0],
                                  w_rdi_data_sel[3:0]};   // ur read / write bank
    end else if ((PARA_IQ_ID == 24) || (PARA_IQ_ID == 26)) begin : g_w_operate_micro_stb_ldb
        // F2 路线二 bank 窗：24=STB-U 排干源 / 26=LDB-U 写目的地（清 bank 拍同走此处，
        //   按区清随迭代自动获得）；bank=micro_addr[14:12]，同条件命中时
        //   ur 字节地址域 micro_addr[14:0] += it×BANK_STRIDE（字节单位；跨 bank 进位
        //   由 host 布局约束排除：各槽须落 bank 内）
        wire        w_f2_su_hit  = (w_operate_micro_addr[14:12] == 3'd1) || (w_operate_micro_addr[14:12] == 3'd4) || (w_operate_micro_addr[14:12] == 3'd5)
                                || (f2_acc_mode && ((w_operate_micro_addr[14:12] == 3'd6) || (w_operate_micro_addr[14:12] == 3'd7)));
        wire [14:0] w_f2_su_addr = w_operate_micro_addr[14:0] + f2_bank_patch[14:0];
        assign w_operate_micro = {w_rdi_data_sel[(BIT_CODE-1):16],
                                  w_f2_su_hit ? w_f2_su_addr : w_operate_micro_addr[14:0],
                                  w_rdi_data_sel[0]};   // STB LDB
    end else if ((PARA_IQ_ID == 25) || (PARA_IQ_ID == 27)) begin : g_w_operate_micro_stb_ldb_axi
        assign w_operate_micro = {w_rdi_data_sel[(BIT_CODE-1):53], w_operate_micro_addr[39:0], w_rdi_data_sel[12:0]}; // STB-AXI LDB-AXI
    end else if (PARA_IQ_ID == 4) begin : g_w_operate_micro_fp16mul_s4567
        assign w_operate_micro = {w_rdi_data_sel[(BIT_CODE-1):4], w_operate_micro_addr[1:0], w_rdi_data_sel[1:0]};  // FP16MUL-S4567
    end else begin : g_w_operate_micro_default
        assign w_operate_micro = w_rdi_data_sel[(BIT_CODE-1):0];
    end
endgenerate

assign w_siq_is_empty                     = (((r_inst_siq_cnt+1) >= inst_amount_siq0) && (rdi_iqsid == 2'b00)) ||
                                            (((r_inst_siq_cnt+1) >= inst_amount_siq1) && (rdi_iqsid == 2'b01)) ||
                                            (((r_inst_siq_cnt+1) >= inst_amount_siq2) && (rdi_iqsid == 2'b10)) ||
                                            (((r_inst_siq_cnt+1) >= inst_amount_siq3) && (rdi_iqsid == 2'b11));         //maybe overflow

assign w_siq0_jump_overflow               = (rdi_iqsid == 2'b00) && ((r_inst_siq_cnt+1) >= inst_amount_siq0) && (~r_inst_siq_cnt[7]);
assign w_siq1_jump_overflow               = (rdi_iqsid == 2'b01) && ((r_inst_siq_cnt+1) >= inst_amount_siq1) && (~r_inst_siq_cnt[7]);
assign w_siq2_jump_overflow               = (rdi_iqsid == 2'b10) && ((r_inst_siq_cnt+1) >= inst_amount_siq2) && (~r_inst_siq_cnt[7]);
assign w_siq3_jump_overflow               = (rdi_iqsid == 2'b11) && ((r_inst_siq_cnt+1) >= inst_amount_siq3) && (~r_inst_siq_cnt[7]);
assign w_siq0_jump_underflow              = (rdi_iqsid == 2'b00) && ((r_inst_siq_cnt+1) >= inst_amount_siq0) && (r_inst_siq_cnt[7]);
assign w_siq1_jump_underflow              = (rdi_iqsid == 2'b01) && ((r_inst_siq_cnt+1) >= inst_amount_siq1) && (r_inst_siq_cnt[7]);
assign w_siq2_jump_underflow              = (rdi_iqsid == 2'b10) && ((r_inst_siq_cnt+1) >= inst_amount_siq2) && (r_inst_siq_cnt[7]);
assign w_siq3_jump_underflow              = (rdi_iqsid == 2'b11) && ((r_inst_siq_cnt+1) >= inst_amount_siq3) && (r_inst_siq_cnt[7]);
assign w_relate_cond_smc                  = inst_rdy_in[w_cond];
assign error_iic                          = {w_siq3_jump_underflow, w_siq2_jump_underflow, w_siq1_jump_underflow, w_siq0_jump_underflow,
                                             w_siq3_jump_overflow,  w_siq2_jump_overflow,  w_siq1_jump_overflow,  w_siq0_jump_overflow};
assign jump_last                          = w_jump_last & rdi_data_valid;                                                   //jump to last flag
assign jump_flag                          = (r_current_state == FETCH_DECODE) && rdi_data_valid && w_jump && w_valid;       //willing jump flag
assign jump_len                           = r_jump_code;

assign w_siq_base_addr                    = (rdi_iqsid == 2'b00) ? inst_siq0_base_addr :
                                            (rdi_iqsid == 2'b01) ? inst_siq1_base_addr :
                                            (rdi_iqsid == 2'b10) ? inst_siq2_base_addr : inst_siq3_base_addr;

//SMC micro instruction valid is LSB
generate
    if(EXTRA_DATA && EXTRA_ADDR) begin
        assign w_new_code_tmp             = {w_operate_micro, w_rdi_data_sel[RD_DATA_WIDTH-1 -: (WR_DATA_WIDTH+WR_ADDR_WIDTH)]};
        assign w_new_code_tmp_iq_normal   = {w_new_code_tmp[(DLY_BIT_CODE-1)-:(BIT_CODE-1)], w_new_code_tmp[DLY_BIT_CODE-BIT_CODE] & w_valid, w_new_code_tmp[DLY_BIT_CODE-BIT_CODE-1:0]};
        assign w_specical_new_code        = w_code & {{(BIT_CODE-1){1'b1}}, w_valid, {(WR_DATA_WIDTH+WR_ADDR_WIDTH){1'b1}}};
    end else if(EXTRA_DATA) begin
        assign w_new_code_tmp             = w_operate_micro;
        assign w_new_code_tmp_iq_normal   = {w_new_code_tmp[DLY_BIT_CODE-1:1], w_new_code_tmp[0] & w_valid};
        assign w_specical_new_code        = w_code & {{(BIT_CODE-1){1'b1}}, w_valid, {WR_DATA_WIDTH{1'b1}}};
    end else if(EXTRA_ADDR) begin
        assign w_new_code_tmp             = {w_operate_micro, w_rdi_data_sel[RD_DATA_WIDTH-1 -: WR_ADDR_WIDTH]};
        assign w_new_code_tmp_iq_normal   = {w_new_code_tmp[(DLY_BIT_CODE-1)-:(BIT_CODE-1)], w_new_code_tmp[DLY_BIT_CODE-BIT_CODE] & w_valid, w_new_code_tmp[DLY_BIT_CODE-BIT_CODE-1:0]};
        assign w_specical_new_code        = w_code & {{(BIT_CODE-1){1'b1}}, w_valid, {WR_ADDR_WIDTH{1'b1}}};
    end else begin
        assign w_new_code_tmp             = w_operate_micro;
        assign w_new_code_tmp_iq_normal   = {w_new_code_tmp[DLY_BIT_CODE-1:1], w_new_code_tmp[0] & w_valid};
        assign w_specical_new_code        = w_code & {{(BIT_CODE-1){1'b1}}, w_valid};
    end
    
    assign w_new_code                     = w_new_code_tmp_iq_normal;
endgenerate

//get jump value
always @(*) begin
    r_jump_code                                      = 8'd0;

    if(w_jump_symbol) begin    //signed number
        case(w_jump_judge)
            2'b00: begin
                if($signed(inst_jump_in) > $signed(w_jump_compare_val)) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            2'b01: begin
                if($signed(inst_jump_in) == $signed(w_jump_compare_val)) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            2'b10: begin
                if($signed(inst_jump_in) < $signed(w_jump_compare_val)) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            default: begin
                r_jump_code                          = 8'd0;
            end
        endcase
    end else begin    //unsigned number
        case(w_jump_judge)
            2'b00: begin
                if(inst_jump_in > w_jump_compare_val) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            2'b01: begin
                if(inst_jump_in == w_jump_compare_val) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            2'b10: begin
                if(inst_jump_in < w_jump_compare_val) begin
                    r_jump_code                      = w_jump_comp;
                end else begin
                    r_jump_code                      = 8'd1;
                end
            end

            default: begin
                r_jump_code                          = 8'd0;
            end
        endcase
    end
end

// After the program completes, force the iic FSM back to IDLE (EXTRA_DATA queues only).
// After the EXTRA_DATA protocol fix, inst_queen's rdi_done means "instructions paired with
// their EXTRA_DATA are fully dispatched and the data FIFO is empty", so it is safe to return to IDLE on the rdi_done cycle. Gated with EXTRA_DATA (ipset fix) so IQ14-class independent resets do not disturb other queues.
always @(posedge clk) begin
    if(!rst_n) begin
        r_current_state                              <= IDLE;
    end else if(EXTRA_DATA && rdi_done && (r_current_state != IDLE)) begin
        r_current_state                              <= IDLE;
    end else begin
        r_current_state                              <= r_next_state;
    end
end

always @(*) begin
    r_next_state                                     = r_current_state;

    case(r_current_state)
        IDLE: begin
            // v12 F5: fire only when the lane is armed (amount nonzero) — a start popped ahead
            // of the write stream is held in r_start_pending instead of fetching a virgin slot.
            if((rdi_start || r_start_pending) && ~dly_queen_afull && w_cur_amount_nonzero) begin
                r_next_state                         = FETCH_DECODE;
            end
        end

        FETCH_DECODE: begin
            if(rdi_data_valid) begin
                //check whether it is nested in a loop
                // if(EN_EMBED && (w_embed <= 6)) begin
                if(EN_EMBED && ~(&w_embed)) begin
                    if(~(|w_embed)) begin
                        if(~(|w_embed_lev_loop) && EN_LOOPS) begin    //w_embed_lev_loop=0
                            if(|w_embed_end) begin
                                if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                                  ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                                  ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                                  ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                                  ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                                  ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin                 //loop
                                    if(w_siq_is_empty) begin
                                        r_next_state         = IDLE;
                                    end else begin
                                        r_next_state         = FETCH_DECODE;
                                    end
                                end else begin                 //loop1 2 3 4 5 6 != 0
                                    r_next_state             = EXE_ARRAY_INST;
                                end
                            end else if(w_siq_is_empty) begin
                                r_next_state                 = IDLE;
                            end else begin
                                r_next_state                 = FETCH_DECODE;
                            end
                        end else begin    //w_embed_lev_loop!=0
                            r_next_state                     = EXE_EMBED0_INST;
                        end
                    end else begin
                        r_next_state                         = LOOP_PARA_SET;
                    end
                //check whether it is jump
                end else if(w_jump && w_valid) begin                   //JUMP && VALID
                    if(EN_COND) begin
                        if(w_relate_cond_smc) begin                     //other SMC-IQ is ready
                            if(w_jump_last || w_siq_is_empty) begin    //memory tail || w_siq_is_empty==1
                                r_next_state                 = IDLE;
                            end
                        end else begin
                            r_next_state                     = JUMP_ADDR;
                        end
                    end else begin
                        if(w_jump_last || w_siq_is_empty) begin        //memory tail || w_siq_is_empty==1
                            r_next_state                     = IDLE;
                        end
                    end

                //check whether it is loop
                end else if(EN_LOOPS && w_loops >= 'd1) begin
                    if(~dly_queen_afull) begin
                        r_next_state                         = LOOP_CYCLE;
                    end
                //normal instruction
                end else begin
                    if(w_siq_is_empty) begin
                        r_next_state                         = IDLE;
                    end
                end
            end
        end

        EXE_EMBED0_INST: begin    //execute continue embed=0 instruction
            // if((r_embed_lev0_cnt == w_embed_lev_loop) && EN_LOOPS && ~dly_queen_full) begin
            if((r_embed_lev0_cnt == w_embed_lev_loop) && EN_LOOPS) begin
                if(|w_embed_end) begin
                    if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                      ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                      ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                      ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                      ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                      ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                        if(w_siq_is_empty) begin
                            r_next_state                     = IDLE;
                        end else begin
                            r_next_state                     = FETCH_DECODE;
                        end
                    end else begin
                        r_next_state                         = EXE_ARRAY_INST;
                    end
                end else begin
                    if(w_siq_is_empty) begin
                        r_next_state                         = IDLE;
                    end else begin
                        r_next_state                         = FETCH_DECODE;
                    end
                end
            end
        end

        LOOP_PARA_SET: begin
            if(rdi_data_valid && ~(|w_embed)) begin        //w_embed == 0
                if(~(|w_embed_lev_loop)) begin    //w_embed_lev_loop=0
                    if(|w_embed_end) begin
                        if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                          ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                          ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                          ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                          ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                          ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                            if(w_siq_is_empty) begin
                                r_next_state                 = IDLE;
                            end else begin
                                r_next_state                 = FETCH_DECODE;
                            end
                        end else begin
                            r_next_state                     = EXE_ARRAY_INST;
                        end
                    end else if(w_siq_is_empty) begin
                        r_next_state                         = IDLE;
                    end else begin
                        r_next_state                         = FETCH_DECODE;
                    end
                end else begin    //w_embed_lev_loop!=0
                    r_next_state                             = EXE_EMBED0_INST;
                end
            end
        end

        EXE_ARRAY_INST: begin
            if(~dly_queen_afull) begin
                if((r_embed_lev0_cnt == w_embed_lev_loop) && ((r_rd_embed0_inst_cnt+1) == r_wr_embed0_inst_cnt)) begin
                    if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                      ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                      ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                      ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                      ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                      ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                        //check whether is the last data
                        if(w_siq_is_empty) begin    
                            r_next_state                     = IDLE;
                        end else begin
                            r_next_state                     = FETCH_DECODE;
                        end
                    end
                end
            end
        end

        JUMP_ADDR: begin
            if(w_relate_cond_smc) begin                                //other SMC-IQ is ready
                if(w_jump_last || w_siq_is_empty) begin
                    r_next_state                             = IDLE;
                end else begin
                    r_next_state                             = FETCH_DECODE;
                end
            end
        end

        LOOP_CYCLE: begin
            if(~dly_queen_afull) begin
                if(r_loops_cnt == w_loops) begin
                    r_next_state                             = FETCH_DECODE;
    
                    if(w_siq_is_empty) begin
                        r_next_state                         = IDLE;
                    end else begin
                        r_next_state                         = FETCH_DECODE;
                    end
                end
            end
        end

        default: begin
            r_next_state                                     = IDLE;
        end
    endcase
end

always @(posedge clk) begin
    if (!rst_n) begin
        rdi_addr_valid                               <= 1'b0;
        r_fetch_pending                              <= 1'b0;
        rdi_addr                                     <= {RD_ADDR_WIDTH{1'b0}};
        r_inst_siq_cnt                               <= 8'd0;
        r_embed_lev0_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev1_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev2_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev3_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev4_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev5_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev6_loop                            <= {BITS_LOOPS{1'b0}};
        r_embed_lev0_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev1_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev2_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev3_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev4_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev5_cnt                             <= {BITS_LOOPS{1'b0}};
        r_embed_lev6_cnt                             <= {BITS_LOOPS{1'b0}};
        r_inc                                        <= {BITS_INC{1'b0}};
        r_inc_lev1                                   <= {BITS_INC{1'b0}};
        r_inc_lev2                                   <= {BITS_INC{1'b0}};
        r_inc_lev3                                   <= {BITS_INC{1'b0}};
        r_inc_lev4                                   <= {BITS_INC{1'b0}};
        r_inc_lev5                                   <= {BITS_INC{1'b0}};
        r_inc_lev6                                   <= {BITS_INC{1'b0}};
        dly_data_valid                               <= 1'b0;
        r_loops_cnt                                  <= {BITS_LOOPS{1'b0}};
        r_embed_end                                  <= {BITS_EMBED_END{1'b0}};
        r_embed_end_prev                             <= {BITS_EMBED_END{1'b0}};
        // r_current_state                              <= IDLE;
        r_wr_embed0_inst_cnt                         <= {RD_ADDR_WIDTH{1'b0}};
        r_rd_embed0_inst_cnt                         <= {RD_ADDR_WIDTH{1'b0}};
        r_exe_array_inst_flag                        <= 1'b0;
    end else begin
        case (r_current_state)
            IDLE: begin
                dly_data_valid                       <= 1'b0;
                rdi_addr_valid                       <= 1'b0;
                r_fetch_pending                      <= 1'b0;

                // v12 F5: same arming gate as the next-state logic (amount nonzero)
                if((rdi_start || r_start_pending) && ~dly_queen_afull && w_cur_amount_nonzero) begin
                    rdi_addr_valid                   <= 1'b1;
                    rdi_addr                         <= w_siq_base_addr;
                    r_inst_siq_cnt                   <= 8'd0;
                end
            end
    
            FETCH_DECODE: begin
                r_dly                                <= w_dly;
                rdi_addr_valid                       <= 1'b0;
                dly_data_valid                       <= 1'b0;

                // ipset fix: re-issue a fetch dropped on dly_queen_afull.
                if(r_fetch_pending && ~dly_queen_afull) begin
                    r_fetch_pending                  <= 1'b0;
                    rdi_addr_valid                   <= 1'b1;
                    rdi_addr                         <= rdi_addr + 'd1;
                    r_inst_siq_cnt                   <= r_inst_siq_cnt + 8'd1;
                end

                
                if(rdi_data_valid) begin
                    //check whether it is nested in a loop
                    // if(EN_EMBED && (w_embed <= 6)) begin
                    if(EN_EMBED && ~(&w_embed)) begin
                        dly_data_valid                                        <= 1'b0;
                        rdi_addr_valid                                        <= 1'b1;
                        rdi_addr                                              <= rdi_addr + 'd1;
                        r_inst_siq_cnt                                        <= r_inst_siq_cnt + 8'd1;

                        r_wr_embed0_inst_cnt                                  <= {RD_ADDR_WIDTH{1'b0}};
                        //detect the level of the nested loop
                        case(w_embed)
                            3'd0: begin                                    //level 0
                                r_embed_lev0_loop                             <= w_embed_lev_loop;
                                r_inc                                         <= w_inc_comp;
                                r_cond                                        <= w_cond;
                                rdi_addr_valid                                <= 1'b0;
                                rdi_addr                                      <= rdi_addr;
                                r_inst_siq_cnt                                <= r_inst_siq_cnt;

                                r_embed_lev1_cnt                              <= {BITS_LOOPS{1'b0}};
                                r_embed_lev2_cnt                              <= {BITS_LOOPS{1'b0}};
                                r_embed_lev3_cnt                              <= {BITS_LOOPS{1'b0}};
                                r_embed_lev4_cnt                              <= {BITS_LOOPS{1'b0}};
                                r_embed_lev5_cnt                              <= {BITS_LOOPS{1'b0}};
                                r_embed_lev6_cnt                              <= {BITS_LOOPS{1'b0}};
                                
                                if(|w_embed_end) begin
                                    r_embed_end                               <= w_embed_end;
                                    r_embed_end_prev                          <= r_embed_end;
                                end

                                r_inc_embed                                   <= w_inc_embed;

                                dly_data_valid                                <= 1'b1;
    
                                if((r_wr_embed0_inst_cnt == 'd0) && (r_embed_lev0_cnt == 'd0)) begin
                                    dly_data                                  <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, w_dly, w_new_code};
                                end else begin
                                    dly_data                                  <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, {BITS_DLY{1'b0}}, w_new_code};
                                end
    
                                if(~(|w_embed_lev_loop)) begin      //w_embed_lev_loop=0
                                    if(|w_embed_end) begin
                                        if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                                          ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                                          ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                                          ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                                          ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                                          ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                                            r_rd_embed0_inst_cnt              <= 'd0;
                                            r_wr_embed0_inst_cnt              <= 'd0;
                                            r_exe_array_inst_flag             <= 1'b0;

                                            if(~dly_queen_afull && ~w_siq_is_empty) begin
                                                rdi_addr_valid                <= 1'b1;
                                                rdi_addr                      <= rdi_addr + 'd1;
                                                r_inst_siq_cnt                <= r_inst_siq_cnt + 8'd1;
                                            end else if(~w_siq_is_empty) begin
                                                // ipset fix: fetch dropped on afull -> retry later
                                                r_fetch_pending               <= 1'b1;
                                            end
                                        end else begin
                                            if(|r_wr_embed0_inst_cnt) begin
                                                r_array_embed0_data           <= w_embed0_mem_rdata;
                                            end else begin
                                                r_array_embed0_data           <= w_rdi_data_sel;
                                            end
                                                
                                            r_rd_embed0_inst_cnt              <= 'd0;

                                            if(~(|w_embed_lev_loop)) begin
                                                if((r_embed_lev1_loop == 'd0) || (r_embed_end_prev[0] && EN_EMBED_END)) begin
                                                    if((r_embed_lev2_loop == 'd0) || (r_embed_end_prev[1] && EN_EMBED_END)) begin
                                                        if((r_embed_lev3_loop == 'd0) || (r_embed_end_prev[2] && EN_EMBED_END)) begin
                                                            if((r_embed_lev4_loop == 'd0) || (r_embed_end_prev[3] && EN_EMBED_END)) begin
                                                                if((r_embed_lev5_loop == 'd0) || (r_embed_end_prev[4] && EN_EMBED_END)) begin
                                                                    if((r_embed_lev6_loop == 'd0) || (r_embed_end_prev[5] && EN_EMBED_END)) begin
                                                                        r_embed_lev6_cnt        <= r_embed_lev6_cnt;
                                                                    end else begin
                                                                        r_embed_lev6_cnt        <= r_embed_lev6_cnt + 'd1;
                                                                    end
                                                                end else begin
                                                                    r_embed_lev5_cnt            <= r_embed_lev5_cnt + 'd1;
                                                                end
                                                            end else begin
                                                                r_embed_lev4_cnt                <= r_embed_lev4_cnt + 'd1;
                                                            end
                                                        end else begin
                                                            r_embed_lev3_cnt                    <= r_embed_lev3_cnt + 'd1;
                                                        end
                                                    end else begin
                                                        r_embed_lev2_cnt                        <= r_embed_lev2_cnt + 'd1;
                                                    end
                                                end else begin
                                                    r_embed_lev1_cnt                            <= r_embed_lev1_cnt + 'd1;
                                                end
                                            end

                                            r_exe_array_inst_flag                               <= 1'b1;
                                        end
                                    end else begin
                                        if(~dly_queen_afull) begin
                                            rdi_addr_valid               <= 1'b1;
                                            rdi_addr                     <= rdi_addr + 'd1;
                                            r_inst_siq_cnt               <= r_inst_siq_cnt + 8'd1;
                                        end else begin
                                            // ipset fix: fetch dropped on afull -> retry later
                                            r_fetch_pending            <= 1'b1;
                                        end
                                    end

                                    r_embed_lev0_cnt                     <= {BITS_LOOPS{1'b0}};
                                end else begin
                                    r_embed_lev0_cnt                     <= r_embed_lev0_cnt + 'd1;
                                end
    
                                r_wr_embed0_inst_cnt                     <= r_wr_embed0_inst_cnt + 'd1;
                            end
                            3'd1: begin                                    //level 1
                                r_inc_lev1                               <= w_inc_comp;
                                r_embed_lev1_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {r_embed_end[(BITS_EMBED_END-1)-:5], 1'b0};
                            end
                            3'd2: begin                                    //level 2
                                r_inc_lev2                               <= w_inc_comp;
                                r_embed_lev2_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {r_embed_end[(BITS_EMBED_END-1)-:4], 1'b0, r_embed_end[0]};
                            end
                            3'd3: begin                                    //level 3
                                r_inc_lev3                               <= w_inc_comp;
                                r_embed_lev3_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {r_embed_end[(BITS_EMBED_END-1)-:3], 1'b0, r_embed_end[1:0]};
                            end
                            3'd4: begin                                    //level 4
                                r_inc_lev4                               <= w_inc_comp;
                                r_embed_lev4_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {r_embed_end[(BITS_EMBED_END-1)-:2], 1'b0, r_embed_end[2:0]};
                            end
                            3'd5: begin                                    //level 5
                                r_inc_lev5                               <= w_inc_comp;
                                r_embed_lev5_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {r_embed_end[BITS_EMBED_END-1], 1'b0, r_embed_end[3:0]};
                            end
                            3'd6: begin                                    //level 6
                                r_inc_lev6                               <= w_inc_comp;
                                r_embed_lev6_loop                        <= w_embed_lev_loop;
                                r_embed_end                              <= {1'b0, r_embed_end[4:0]};
                            end
                        endcase

                    //check whether it is jump
                    end else if(w_jump && w_valid) begin                   //JUMP && VALID
                        dly_data_valid               <= 1'b0;

                        if(EN_COND) begin
                            if(w_relate_cond_smc) begin                    //other SMC-IQ is ready
                                if(w_jump_last || w_siq_is_empty) begin    //memory tail || w_siq_is_empty==1
                                    rdi_addr_valid   <= 1'b0;
                                end else begin
                                    rdi_addr_valid   <= 1'b1;
                                    rdi_addr         <= rdi_addr + r_jump_code;
                                    r_inst_siq_cnt   <= r_inst_siq_cnt + r_jump_code;
                                end
                            end
                        end else begin
                            if(w_jump_last || w_siq_is_empty) begin        //memory tail || w_siq_is_empty==1
                                rdi_addr_valid       <= 1'b0;
                            end else begin
                                rdi_addr_valid       <= 1'b1;
                                rdi_addr             <= rdi_addr + r_jump_code;
                                r_inst_siq_cnt       <= r_inst_siq_cnt + r_jump_code;
                            end
                        end
                    //check whether it is loop
                    end else if(EN_LOOPS && w_loops >= 'd1) begin
                        if(dly_queen_afull) begin
                            rdi_addr_valid           <= 1'b0;
                            dly_data_valid           <= 1'b0;
                        end else begin
                            r_loops_cnt              <= r_loops_cnt + 'd1;
                            r_inst_siq_cnt           <= r_inst_siq_cnt + 'd1;
                            rdi_addr_valid           <= 1'b0;
                            dly_data_valid           <= 1'b1;
                            dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, w_dly, w_new_code};
                        end
                    //normal instruction
                    end else begin      
                        if(~w_siq_is_empty) begin
                            dly_data_valid           <= 1'b1;
                            //when MIC-IQ vld = 0, then set SMC operater vld =0
                            //when MIC-IQ vld = 1, then keep SMC operater vld state
                            dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, w_dly, w_new_code};

                            if(dly_queen_afull) begin
                                rdi_addr_valid       <= 1'b0;
                                // ipset fix: fetch dropped on afull -> retry later
                                r_fetch_pending      <= 1'b1;
                            end else begin
                                rdi_addr_valid       <= 1'b1;
                                rdi_addr             <= rdi_addr + 'd1;
                                r_inst_siq_cnt       <= r_inst_siq_cnt + 8'd1;
                            end
                        end else begin
                            rdi_addr_valid           <= 1'b0;
                            dly_data_valid           <= 1'b1;
                            dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, w_dly, w_new_code};
                        end
                    end
                // end else begin
                //     dly_data_valid                   <= 1'b0;

                //     if(~dly_queen_afull && ~w_siq_is_empty) begin
                //         rdi_addr_valid               <= 1'b1;
                //         rdi_addr                     <= rdi_addr + 'd1;
                //         r_inst_siq_cnt               <= r_inst_siq_cnt + 8'd1;
                //     end else begin
                //         rdi_addr_valid               <= 1'b0;
                //     end
                end
            end

            EXE_EMBED0_INST: begin    //execute continue embed=0 instruction
                rdi_addr_valid                             <= 1'b0;
                dly_data_valid                             <= 1'b0;

                if((r_embed_lev0_cnt == w_embed_lev_loop) && EN_LOOPS) begin
                    r_embed_lev0_cnt                       <= 'd0;
                    dly_data_valid                         <= 1'b1;
                    dly_data                               <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, r_cond, {BITS_DLY{1'b0}}, w_new_code};

                    if(w_embed_end == 6'd0) begin
                        if(~dly_queen_afull) begin
                            rdi_addr_valid                 <= 1'b1;
                            rdi_addr                       <= rdi_addr + 'd1;
                            r_inst_siq_cnt                 <= r_inst_siq_cnt + 8'd1;
                        end else begin
                            rdi_addr_valid                 <= 1'b0;
                            // ipset fix: fetch dropped on afull -> retry later (in FETCH_DECODE)
                            r_fetch_pending                <= ~w_siq_is_empty;
                        end
                    end else begin
                        //r_wr_embed0_inst_cnt=0
                        if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                          ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                          ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                          ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                          ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                          ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                            r_rd_embed0_inst_cnt           <= 'd0;
                            r_wr_embed0_inst_cnt           <= 'd0;
                            r_exe_array_inst_flag          <= 1'b0;

                            if(~dly_queen_afull && ~w_siq_is_empty) begin
                                rdi_addr_valid             <= 1'b1;
                                rdi_addr                   <= rdi_addr + 'd1;
                                r_inst_siq_cnt             <= r_inst_siq_cnt + 8'd1;
                            end else begin
                                rdi_addr_valid             <= 1'b0;
                                // ipset fix: fetch dropped on afull -> retry later (in FETCH_DECODE)
                                r_fetch_pending            <= ~w_siq_is_empty;
                            end
                        end else begin
                            r_rd_embed0_inst_cnt           <= 'd0;
                            r_array_embed0_data            <= w_embed0_mem_rdata;

                            if((r_embed_lev1_loop == 'd0) || (r_embed_end_prev[0] && EN_EMBED_END)) begin
                                if((r_embed_lev2_loop == 'd0) || (r_embed_end_prev[1] && EN_EMBED_END)) begin
                                    if((r_embed_lev3_loop == 'd0) || (r_embed_end_prev[2] && EN_EMBED_END)) begin
                                        if((r_embed_lev4_loop == 'd0) || (r_embed_end_prev[3] && EN_EMBED_END)) begin
                                            if((r_embed_lev5_loop == 'd0) || (r_embed_end_prev[4] && EN_EMBED_END)) begin
                                                if((r_embed_lev6_loop == 'd0) || (r_embed_end_prev[5] && EN_EMBED_END)) begin
                                                    r_embed_lev6_cnt        <= r_embed_lev6_cnt;
                                                end else begin
                                                    r_embed_lev6_cnt        <= r_embed_lev6_cnt + 'd1;
                                                end
                                            end else begin
                                                r_embed_lev5_cnt            <= r_embed_lev5_cnt + 'd1;
                                            end
                                        end else begin
                                            r_embed_lev4_cnt                <= r_embed_lev4_cnt + 'd1;
                                        end
                                    end else begin
                                        r_embed_lev3_cnt                    <= r_embed_lev3_cnt + 'd1;
                                    end
                                end else begin
                                    r_embed_lev2_cnt                        <= r_embed_lev2_cnt + 'd1;
                                end
                            end else begin
                                r_embed_lev1_cnt                            <= r_embed_lev1_cnt + 'd1;
                            end
                            r_exe_array_inst_flag                           <= 1'b1;
                        end
                    end
                    // end
                end else if(EN_LOOPS)begin
                    if(~dly_queen_afull) begin
                        r_embed_lev0_cnt                <= r_embed_lev0_cnt + 'd1;
                        dly_data_valid                  <= 1'b1;
                        dly_data                        <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, r_cond, {BITS_DLY{1'b0}}, w_new_code};
                    end else begin
                        dly_data_valid                  <= 1'b0;
                    end
                end
            end

            LOOP_PARA_SET: begin
                dly_data_valid                          <= 1'b0;
                rdi_addr_valid                          <= 1'b0;

                if(rdi_data_valid) begin
                    if(|w_embed) begin
                        rdi_addr_valid                  <= 1'b1;
                        rdi_addr                        <= rdi_addr + 'd1;
                        r_inst_siq_cnt                  <= r_inst_siq_cnt + 8'd1;
                    end else begin
                        rdi_addr_valid                  <= 1'b0;
                    end

                    r_wr_embed0_inst_cnt                <= {RD_ADDR_WIDTH{1'b0}};

                    //detect the level of the nested loop
                    case(w_embed)
                        3'd0: begin                                        //level 0
                            r_embed_lev0_loop            <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_inc                        <= w_inc_comp;
                            r_cond                       <= w_cond;
                            r_dly                        <= w_dly;
                            r_embed_lev1_cnt             <= {BITS_LOOPS{1'b0}};
                            r_embed_lev2_cnt             <= {BITS_LOOPS{1'b0}};
                            r_embed_lev3_cnt             <= {BITS_LOOPS{1'b0}};
                            r_embed_lev4_cnt             <= {BITS_LOOPS{1'b0}};
                            r_embed_lev5_cnt             <= {BITS_LOOPS{1'b0}};
                            r_embed_lev6_cnt             <= {BITS_LOOPS{1'b0}};
                            
                            if(|w_embed_end) begin
                                r_embed_end              <= w_embed_end;
                                r_embed_end_prev         <= r_embed_end;
                            end
                            r_inc_embed                  <= w_inc_embed;
                            rdi_addr_valid               <= 1'b0;

                            dly_data_valid               <= 1'b1;

                            if((r_wr_embed0_inst_cnt == 'd0) && (r_embed_lev0_cnt == 'd0)) begin
                                dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, r_cond, w_dly, w_new_code};
                            end else begin
                                dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, r_cond, {BITS_DLY{1'b0}}, w_new_code};
                            end

                            if(~(|w_embed_lev_loop)) begin      //w_embed_lev_loop=0
                                if(|w_embed_end) begin
                                    if(((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) &&
                                      ((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) &&
                                      ((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) &&
                                      ((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) &&
                                      ((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) &&
                                      ((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END))) begin
                                        r_rd_embed0_inst_cnt              <= 'd0;
                                        r_wr_embed0_inst_cnt              <= 'd0;
                                        r_exe_array_inst_flag             <= 1'b0;

                                        if(~dly_queen_afull && ~w_siq_is_empty) begin
                                            rdi_addr_valid                <= 1'b1;
                                            rdi_addr                      <= rdi_addr + 'd1;
                                            r_inst_siq_cnt                <= r_inst_siq_cnt + 8'd1;
                                        end
                                    end else begin
                                        if(|r_wr_embed0_inst_cnt) begin
                                            r_array_embed0_data           <= w_embed0_mem_rdata;
                                        end else begin
                                            r_array_embed0_data           <= w_rdi_data_sel;
                                        end
                                            
                                        r_rd_embed0_inst_cnt              <= 'd0;

                                        if(~(|w_embed_lev_loop)) begin
                                            if((r_embed_lev1_loop == 'd0) || (r_embed_end_prev[0] && EN_EMBED_END)) begin
                                                if((r_embed_lev2_loop == 'd0) || (r_embed_end_prev[1] && EN_EMBED_END)) begin
                                                    if((r_embed_lev3_loop == 'd0) || (r_embed_end_prev[2] && EN_EMBED_END)) begin
                                                        if((r_embed_lev4_loop == 'd0) || (r_embed_end_prev[3] && EN_EMBED_END)) begin
                                                            if((r_embed_lev5_loop == 'd0) || (r_embed_end_prev[4] && EN_EMBED_END)) begin
                                                                if((r_embed_lev6_loop == 'd0) || (r_embed_end_prev[5] && EN_EMBED_END)) begin
                                                                    r_embed_lev6_cnt        <= r_embed_lev6_cnt;
                                                                end else begin
                                                                    r_embed_lev6_cnt        <= r_embed_lev6_cnt + 'd1;
                                                                end
                                                            end else begin
                                                                r_embed_lev5_cnt            <= r_embed_lev5_cnt + 'd1;
                                                            end
                                                        end else begin
                                                            r_embed_lev4_cnt                <= r_embed_lev4_cnt + 'd1;
                                                        end
                                                    end else begin
                                                        r_embed_lev3_cnt                    <= r_embed_lev3_cnt + 'd1;
                                                    end
                                                end else begin
                                                    r_embed_lev2_cnt                        <= r_embed_lev2_cnt + 'd1;
                                                end
                                            end else begin
                                                r_embed_lev1_cnt                            <= r_embed_lev1_cnt + 'd1;
                                            end
                                        end

                                        r_exe_array_inst_flag                               <= 1'b1;
                                    end
                                end else begin
                                    if(~dly_queen_afull) begin
                                        rdi_addr_valid                                      <= 1'b1;
                                        rdi_addr                                            <= rdi_addr + 'd1;
                                        r_inst_siq_cnt                                      <= r_inst_siq_cnt + 8'd1;
                                    end
                                end

                                r_embed_lev0_cnt                                            <= {BITS_LOOPS{1'b0}};
                            end else begin
                                r_embed_lev0_cnt                                            <= r_embed_lev0_cnt + 'd1;
                            end

                            r_wr_embed0_inst_cnt                                            <= r_wr_embed0_inst_cnt + 'd1;

                        end
                        3'd1: begin                                        //level 1
                            r_inc_lev1               <= w_inc_comp;
                            r_embed_lev1_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {r_embed_end[(BITS_EMBED_END-1)-:5], 1'b0};    //when set loop, then disable the correspond embed_end
                        end
                        3'd2: begin                                       //level 2
                            r_inc_lev2               <= w_inc_comp;
                            r_embed_lev2_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {r_embed_end[(BITS_EMBED_END-1)-:4], 1'b0, r_embed_end[0]};
                        end
                        3'd3: begin                                       //level 3
                            r_inc_lev3               <= w_inc_comp;
                            r_embed_lev3_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {r_embed_end[(BITS_EMBED_END-1)-:3], 1'b0, r_embed_end[1:0]};
                        end
                        3'd4: begin                                        //level 4
                            r_inc_lev4               <= w_inc_comp;
                            r_embed_lev4_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {r_embed_end[(BITS_EMBED_END-1)-:2], 1'b0, r_embed_end[2:0]};
                        end
                        3'd5: begin                                        //level 5
                            r_inc_lev5               <= w_inc_comp;
                            r_embed_lev5_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {r_embed_end[(BITS_EMBED_END-1)-1], 1'b0, r_embed_end[3:0]};
                        end
                        3'd6: begin                                        //level 6
                            r_inc_lev6               <= w_inc_comp;
                            r_embed_lev6_loop        <= w_rdi_data_sel[LOOPS_MSB_BIT -: BITS_LOOPS];
                            r_embed_end              <= {1'b0, r_embed_end[4:0]};
                        end
                    endcase
                end else begin
                    dly_data_valid                   <=1'b0;

                    if(~dly_queen_afull && ~w_siq_is_empty) begin
                        rdi_addr_valid               <= 1'b1;
                        rdi_addr                     <= rdi_addr + 'd1;
                        r_inst_siq_cnt               <= r_inst_siq_cnt + 8'd1;
                    end else begin
                        rdi_addr_valid               <= 1'b0;
                        // ipset fix: fetch dropped on afull -> retry later (in FETCH_DECODE)
                        r_fetch_pending              <= ~w_siq_is_empty;
                    end
                end
            end

            EXE_ARRAY_INST: begin
                rdi_addr_valid                                               <= 1'b0;
                dly_data_valid                                               <= 1'b0;

                if(~dly_queen_afull) begin
                    dly_data_valid                                           <= 1'b1;
                    dly_data                                                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, r_cond, {BITS_DLY{1'b0}}, w_new_code};
                    r_embed_lev0_cnt                                         <= r_embed_lev0_cnt + 'd1;
                    
                    if(r_embed_lev0_cnt == w_embed_lev_loop) begin
                        r_embed_lev0_cnt                                     <= 'd0;

                        if(((r_rd_embed0_inst_cnt+1) == r_wr_embed0_inst_cnt) || (r_wr_embed0_inst_cnt == 'd1)) begin
                            r_rd_embed0_inst_cnt                             <= 'd0;
                            r_array_embed0_data                              <= w_embed0_mem_rdata;

                            r_embed_lev1_cnt                                 <= r_embed_lev1_cnt + 'd1;

                            if((r_embed_lev1_cnt == r_embed_lev1_loop) || (r_embed_end_prev[0] && EN_EMBED_END)) begin
                                r_embed_lev1_cnt                             <= 'd0;
                                r_embed_lev2_cnt                             <= r_embed_lev2_cnt + 'd1;
        
                                if((r_embed_lev2_cnt == r_embed_lev2_loop) || (r_embed_end_prev[1] && EN_EMBED_END)) begin
                                    r_embed_lev2_cnt                         <= 'd0;
                                    r_embed_lev3_cnt                         <= r_embed_lev3_cnt + 'd1;
        
                                    if((r_embed_lev3_cnt == r_embed_lev3_loop) || (r_embed_end_prev[2] && EN_EMBED_END)) begin
                                        r_embed_lev3_cnt                     <= 'd0;
                                        r_embed_lev4_cnt                     <= r_embed_lev4_cnt + 'd1;
        
                                        if((r_embed_lev4_cnt == r_embed_lev4_loop) || (r_embed_end_prev[3] && EN_EMBED_END)) begin
                                            r_embed_lev4_cnt                 <= 'd0;
                                            r_embed_lev5_cnt                 <= r_embed_lev5_cnt + 'd1;
        
                                            if((r_embed_lev5_cnt == r_embed_lev5_loop) || (r_embed_end_prev[4] && EN_EMBED_END)) begin
                                                r_embed_lev5_cnt             <= 'd0;
                                                r_embed_lev6_cnt             <= r_embed_lev6_cnt + 'd1;
        
                                                if((r_embed_lev6_cnt == r_embed_lev6_loop) || (r_embed_end_prev[5] && EN_EMBED_END)) begin
                                                    r_embed_lev6_cnt         <= 'd0;
                                                    
                                                    r_exe_array_inst_flag    <= 1'b0;
                                                    r_rd_embed0_inst_cnt     <= 6'd0;
                                                    r_wr_embed0_inst_cnt     <= 6'd0;
        
                                                    //check whether is the last data
                                                    if(w_siq_is_empty) begin    
                                                        rdi_addr_valid       <= 1'b0;
                                                    end else begin
                                                        rdi_addr_valid       <= 1'b1;
                                                        rdi_addr             <= rdi_addr + 'd1;
                                                        r_inst_siq_cnt       <= r_inst_siq_cnt + 8'd1;
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                        end else begin
                            r_rd_embed0_inst_cnt                             <= r_rd_embed0_inst_cnt + 'd1;
                            r_array_embed0_data                              <= w_embed0_mem_rdata;
                        end
                    end
                end
            end

            JUMP_ADDR: begin                                               //do not send jump data to SMC
                rdi_addr_valid                   <= 1'b0;

                if(w_relate_cond_smc) begin                                //other SMC-IQ is ready
                    if(w_jump_last || w_siq_is_empty) begin
                        rdi_addr_valid           <= 1'b0;
                    end else begin
                        rdi_addr_valid           <= 1'b1;
                        rdi_addr                 <= rdi_addr + r_jump_code;
                        r_inst_siq_cnt           <= r_inst_siq_cnt + r_jump_code;
                    end
                end
            end

            LOOP_CYCLE: begin
                rdi_addr_valid                   <= 1'b0;
                dly_data_valid                   <= 1'b0;

                if(dly_queen_afull) begin
                    dly_data_valid               <= 1'b0;
                    rdi_addr_valid               <= 1'b0;
                end else begin
                    if(r_loops_cnt == w_loops) begin
                        r_loops_cnt              <= {BITS_LOOPS{1'b0}};
                        dly_data_valid           <= 1'b1;
                        dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, {BITS_DLY{1'b0}}, w_new_code};
    
                        if(w_siq_is_empty) begin
                            rdi_addr_valid       <= 1'b0;
                        end else begin
                            rdi_addr_valid       <= 1'b1;
                            rdi_addr             <= rdi_addr + 'd1;
                        end
                    end else begin
                        r_loops_cnt              <= r_loops_cnt + 'd1;
                        dly_data_valid           <= 1'b1;
                        dly_data                 <= {~w_siq_is_empty, rdi_iqsid, {EN_COND==1}, w_cond, {BITS_DLY{1'b0}}, w_new_code};
                    end
                end
            end
    
            default: begin
                rdi_addr_valid                   <= 1'b0;
                dly_data_valid                   <= 1'b0;
                rdi_addr                         <= w_siq_base_addr;
                r_inst_siq_cnt                   <= 8'd0;
            end
        endcase
    end
end

// ---------------- v12 (2026-11-04 §37) ILA probe mirror ----------------
// Fetch-side discriminator: with F5, a start held in r_start_pending while
// w_cur_amount_nonzero==0 is the write-race (C2) smoking gun; the request/response ledger
// (rdi_addr_valid/rdi_addr/r_inst_siq_cnt) pairs with the inst_queen hold to show the
// stream self-throttling to the write landing rate.
generate
    if(PARA_IQ_ID == 27) begin : g_dbg_v12
        (* mark_debug = "true", keep = "true" *) wire [26:0] dbg_iic_fetch;
        assign dbg_iic_fetch = {r_current_state, r_inst_siq_cnt, rdi_addr, rdi_addr_valid,
                                r_fetch_pending, r_start_pending, w_cur_amount_nonzero};
    end
endgenerate

endmodule

module smi_iq_embed0_dist_ram #(
    parameter integer DATA_WIDTH = 32,
    parameter integer ADDR_WIDTH = 7,
    parameter integer DEPTH = 128
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] waddr,
    input  wire [DATA_WIDTH-1:0] wdata,
    input  wire [ADDR_WIDTH-1:0] raddr,
    output wire [DATA_WIDTH-1:0] rdata
);
    (* ram_style = "distributed" *) reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
    end

    assign rdata = mem[raddr];
endmodule
