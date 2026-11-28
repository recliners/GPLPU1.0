//=========================================================================
// Project:     AIACC
// File:        smi_iq_inst_queen.v
// Module:      smi_iq_inst_queen
// Author:      zhuzhenglong
// Email:       zhuzhenglong@inchitech.com
// Created:     2026-1-5
// Modified:    2025-1-5
// Version:     v0.1
//=========================================================================

// Description:
// 

// Parameters:
// - 

//=========================================================================
// Revision History:
// v0.1 - 2026-1-5  - Initial version
//
//=========================================================================
`timescale 1ns/1ps

module  smi_iq_inst_queen#(
    parameter  PARA_IQ_ID                = 1,
    parameter  SUB_IQ_NUM                = 4,
    parameter  WR_INST_WIDTH             = 32,
    parameter  WR_ADDR_WIDTH             = 32,  
    parameter  WR_DATA_WIDTH             = 32,  
    parameter  RD_DATA_WIDTH             = WR_INST_WIDTH + WR_ADDR_WIDTH + WR_DATA_WIDTH,
    parameter  EN_COND                   = 1,
    parameter  COND_MSB_BIT              = 10,
    // EXTRA has no separate addr: default 0; for EXTRA_DATA only, address readiness is not checked (covered by smi_top/smi_iq)
    parameter  EXTRA_ADDR                = 0,
    parameter  EXTRA_DATA                = 1,
    parameter  INSTQ_DEPTH               = 32,
    parameter  RD_ADDR_WIDTH             = 5,    //$clog2(INSTQ_DEPTH)
    parameter  ADDRQ_DEPTH               = 8,
    parameter  DATAQ_DEPTH               = 8,
    parameter  RD_DATA_MEM_DEPTH         = 3,
    parameter  EXTRA_DATA_WIDTH          =128
)(
    input                                clk,
    input                                rst_n,

    //write instruction
    input        [WR_INST_WIDTH-1:0]     wri_data,
    input                                wri_vld,
    input        [RD_ADDR_WIDTH+1:0]     wri_addr,
    // input                                wri_start,
    // input                                wri_end,
    // input        [1:0]                   wri_iqsid,
    

    //wrire addr
    input        [WR_ADDR_WIDTH-1:0]     wra_data,
    input                                wra_vld,
    input                                wra_start,
    input                                wra_end,
    input        [1:0]                   wra_iqsid,
    output                               wra_full,
    //write data
    input        [WR_DATA_WIDTH-1:0]     wrd_data,
    input                                wrd_vld,
    // input                                wrd_start,
    // input                                wrd_end,
    // input        [1:0]                   wrd_iqsid,
    output                               wrd_full,

    // F1 (2026-11-15) IQ_KEEP_MASK：本 lane 全部 4 个 sid 子队列共用一位 keep。
    //   keep=1: rdi_done 不清 r_wr_inst_cnt/r_siq_base_addr（队列内容跨 launch
    //   存活，host 免重推）；下一次 push 由 session 首写重启 r_wr_inst_cnt（
    //   覆盖写，防长度翻倍）。keep=0: 与 v16 逐位等价。
    input                                keep_i,

    //write instruction amount every iqsid
    output       [7:0]                   inst_amount_siq0,
    output       [7:0]                   inst_amount_siq1,
    output       [7:0]                   inst_amount_siq2,
    output       [7:0]                   inst_amount_siq3,
    output       [RD_ADDR_WIDTH-1:0]     inst_siq0_base_addr,
    output       [RD_ADDR_WIDTH-1:0]     inst_siq1_base_addr,
    output       [RD_ADDR_WIDTH-1:0]     inst_siq2_base_addr,
    output       [RD_ADDR_WIDTH-1:0]     inst_siq3_base_addr,

    //start and done signal
    input                                rdi_start,
    input        [1:0]                   rdi_iqsid,
    output reg                           rdi_start_new,    //start may be continuous, so generate a interval start
    output reg   [1:0]                   rdi_iqsid_new,
    output reg                           rdi_done,
    output reg   [1:0]                   rdi_iqeid,

    //read data from inst/data/address memory
    input                                rdi_addr_valid,
    input        [RD_ADDR_WIDTH-1:0]     rdi_addr,
    output                               rdi_data_valid,
    output       [RD_DATA_WIDTH-1:0]     rdi_data,

    input                                jump_last,
    input                                jump_flag,
    input        [7:0]                   jump_len,
    output reg   [SUB_IQ_NUM-1:0]        extra_addr_exist_data,          //extra address memory already have data
    output                               extra_data_exist_data,          //extra data memory already have data

    //v12 (2026-11-04 §37) debug observability port: C2 refill-race discriminator set.
    //Routed OUT to a mark_debug wire at the parent (smi_iq) — a port driver cone has a
    //functional load at the boundary and cannot be swept (in-module wire/reg mirrors
    //tapping the unpacked arrays vanished in both 3666 and 3670; see verdict doc K.0).
    output       [70:0]                  dbg_iq_refill_o,
    //v13 ⑨: F1 hold 直读（r_req_hold 单比特 port 导出，同 dbg_iq_refill_o 生存级）
    output                               dbg_req_hold_o
);
localparam WAIT_START               = 2'b01;
localparam WAIT_DONE                = 2'b10;
localparam WAIT_RD_REQ              = 3'b001;
localparam WAIT_SEND                = 3'b010;

reg [1:0]                      rdi_state;
reg [WR_INST_WIDTH-1:0]        r_inst [0:SUB_IQ_NUM-1][0:INSTQ_DEPTH-1];
reg [7:0]                      r_wr_inst_cnt [0:SUB_IQ_NUM-1];
// F1 session 首写标志：rdi_done 置位；keep=1 且标志在位时首个 wri_vld
// 把 r_wr_inst_cnt 重启为 1（覆盖写语义：新 push 从 0 覆盖，非追加）。
// 标志随首写清除。keep=0 时 rdi_done 已把计数清零，标志虽置位但
// 首个 wri_vld 走 +1 同样得 1——行为逐位等价，标志只是冗余。
reg                            r_new_push [0:SUB_IQ_NUM-1];
reg [RD_ADDR_WIDTH-1:0]        r_siq_base_addr [0:SUB_IQ_NUM-1];
reg [7:0]                      r_rd_inst_cnt  [0:SUB_IQ_NUM-1];
reg [7:0]                      r_rd_addr_cnt  [0:SUB_IQ_NUM-1]; // EXTRA_DATA: tracks rdi_addr_valid (incl. jump-end)
reg [RD_DATA_WIDTH-1:0]        r_rdi_data_tmp [0:SUB_IQ_NUM-1];
reg [SUB_IQ_NUM-1:0]           r_rdi_data_valid_tmp;
reg [SUB_IQ_NUM-1:0]           r_mem_addr_writable;
reg [7:0]                      r_wr_addr_cnt [0:SUB_IQ_NUM-1];
reg [WR_ADDR_WIDTH-1:0]        r_addr [0:SUB_IQ_NUM-1][0:ADDRQ_DEPTH-1];
// reg [SUB_IQ_NUM-1:0]           r_mem_data_writable;
reg [7:0]                      r_wr_data_cnt [0:SUB_IQ_NUM-1];
// reg [WR_DATA_WIDTH-1:0]        r_data [0:SUB_IQ_NUM-1][0:DATAQ_DEPTH-1];
reg [EXTRA_DATA_WIDTH-1:0]     r_data [0:DATAQ_DEPTH-1];
// reg [0:0]                   r_rdi_start_array [3:0];
reg [1:0]                      r_rdi_iqsid_array [3:0];
reg [2:0]                      r_rdi_start_wr_cnt;             //when r_rdi_start_wr_cnt[1:0]==r_rdi_start_rd_cnt[1:0]     
                                                               //r_rdi_start_wr_cnt[2]==r_rdi_start_rd_cnt[2]==>empty    
                                                               //r_rdi_start_wr_cnt[2]!=r_rdi_start_rd_cnt[2]==>full
reg [2:0]                      r_rdi_start_rd_cnt;
reg                            r_rdi_iqsid_can_send;           //iqsid can send data(already receive start)
reg  [2:0]                     r_current_state [SUB_IQ_NUM-1:0];
reg  [2:0]                     r_next_state [SUB_IQ_NUM-1:0];
// EXTRA_DATA done semantics:
//   - r_rd_inst_cnt: number of paired dispatches (follows rdi_data_valid)
//   - r_rd_addr_cnt: number of addresses issued (follows rdi_addr_valid, incl. jump-end which consumes no data)
//   done = (addr_cnt>=wr) & FIFO empty & (data aligned | jump-end in WAIT_SEND with no more data)
wire                           w_extra_data_fifo_empty;
wire                           w_extra_wait_send_busy;
wire                           w_siq_addr_done;
wire                           w_siq_data_aligned;
wire                           w_siq_jump_end_drain;
wire                           w_prog_done;

// ---------------- v12 (2026-11-04 §37) F1/F2/F3 ----------------
// F1 content gate. The count gate (rd<wr) only knows HOW MANY writes landed; it cannot prove
// the FETCHED slot was written this stage. A start that pops ahead of the SGDMA write stream
// (doorbell/write race) used to read a virgin slot -> all-zero first beat (on-silicon FF
// power-up) -> queen issues 0x20001 (v11b r_err_invalid_issue signature).
//   in_range = slot inside [base, base+wr_cnt) of its lane: contiguous-program assumption is
//   already hard-coded in the iic fetch sequence (base, +1, +2, ...), so the range check is
//   exactly as strong as the existing protocol; it self-throttles to the write landing rate
//   because r_wr_inst_cnt only counts LANDED writes.
//   A gate-blocked request is HELD, not dropped: the iic pulses rdi_addr_valid for exactly
//   one cycle and r_rd_inst_cnt already counted it, so dropping it would deadlock. The hold
//   re-serves the request the cycle the write lands. iic request/response is lockstep
//   (<=1 outstanding request per queue), so ONE hold register suffices.
reg                            r_req_hold;
reg  [1:0]                     r_req_hold_lane;
reg  [RD_ADDR_WIDTH-1:0]       r_req_hold_addr;
wire                           w_req_accept;
wire                           w_req_served;
wire                           w_hold_serve;
// F2: a popped start with zero landed writes (virgin lane / write race) must NOT judge done
// (0>=0 phantom done consumed the start and silently skipped the stage).
wire                           w_cur_wr_nonzero;
// done must also wait for a held request: rd_inst_cnt counts REQUESTS (incl. held ones), so
// without this guard a held last request lets done fire before its response ever left.
wire                           w_cur_hold_pending;

assign w_req_accept      = rdi_addr_valid && r_rdi_iqsid_can_send;
// "served" must mirror the FULL branch gate incl. the EXTRA_DATA fifo readiness — otherwise a
// fifo-empty request would count as served, never be held, and be lost (q14 deadlock).
// (EXTRA_ADDR flows are unelaborated in this chip; if ever enabled, fold extra_addr_exist_data
//  in here the same way.)
// v14 FIX (bug#22): the last-slot jump-end consumes NO WRD data; when it is requested the
// FIFO is legitimately empty. Without the exemption the request is held forever (no further
// WRD write will ever arrive) and w_cur_hold_pending seals w_prog_done -> permanent hang.
assign w_req_served      = w_req_accept &&
                           (r_rd_inst_cnt[rdi_iqsid_new] < r_wr_inst_cnt[rdi_iqsid_new]) &&
                           ((rdi_addr - r_siq_base_addr[rdi_iqsid_new]) < r_wr_inst_cnt[rdi_iqsid_new]) &&
                           (!EXTRA_DATA || extra_data_exist_data ||
                            ((rdi_addr - r_siq_base_addr[rdi_iqsid_new] + 1) == r_wr_inst_cnt[rdi_iqsid_new]));
// NOTE: no count gate on the held request — r_rd_inst_cnt already counted it at request
// time (rd==wr afterwards); only the range gate decides (i.e. "has this slot's write landed").
assign w_hold_serve      = r_req_hold &&
                           ((r_req_hold_addr - r_siq_base_addr[r_req_hold_lane]) < r_wr_inst_cnt[r_req_hold_lane]) &&
                           (!EXTRA_DATA || extra_data_exist_data ||
                            ((r_req_hold_addr - r_siq_base_addr[r_req_hold_lane] + 1) == r_wr_inst_cnt[r_req_hold_lane]));
assign w_cur_wr_nonzero  = (r_wr_inst_cnt[rdi_iqsid_new] != 8'd0);
assign w_cur_hold_pending = r_req_hold && (r_req_hold_lane == rdi_iqsid_new);

always @(posedge clk) begin
    if(!rst_n) begin
        r_req_hold                              <= 1'b0;
        r_req_hold_lane                         <= 2'b00;
        r_req_hold_addr                         <= {RD_ADDR_WIDTH{1'b0}};
    end else begin
        if(rdi_done) begin
            // program end must not carry a stale hold (done itself is hold-guarded; belt & braces)
            r_req_hold                          <= 1'b0;
        end else if(w_req_accept && !w_req_served && !r_req_hold) begin
            r_req_hold                          <= 1'b1;
            r_req_hold_lane                     <= rdi_iqsid_new;
            r_req_hold_addr                     <= rdi_addr;
        end else if(w_hold_serve) begin
            r_req_hold                          <= 1'b0;
        end
    end
end

//the quantity of memory stored
assign inst_amount_siq0        = r_wr_inst_cnt[0];
assign inst_amount_siq1        = r_wr_inst_cnt[1];
assign inst_amount_siq2        = r_wr_inst_cnt[2];
assign inst_amount_siq3        = r_wr_inst_cnt[3];
assign inst_siq0_base_addr     = r_siq_base_addr[0];
assign inst_siq1_base_addr     = r_siq_base_addr[1];
assign inst_siq2_base_addr     = r_siq_base_addr[2];
assign inst_siq3_base_addr     = r_siq_base_addr[3];
// v12 F3: serve only the ACTIVE lane. The 4-way OR let a lane waiting in WAIT_SEND
// (EXTRA_DATA flow) raise valid while rdi_data muxed the ACTIVE lane's (stale) tmp =
// cross-lane crosstalk. For the plain branch tmp[z] already implies iqsid_new==z, so the
// demux is behavior-identical there and strictly safer for EXTRA_DATA.
assign rdi_data_valid          = r_rdi_data_valid_tmp[rdi_iqsid_new];
assign rdi_data                = (rdi_iqsid_new == 2'b00) ? r_rdi_data_tmp[0] : 
                                 (rdi_iqsid_new == 2'b01) ? r_rdi_data_tmp[1] : 
                                 (rdi_iqsid_new == 2'b10) ? r_rdi_data_tmp[2] : 
                                 (rdi_iqsid_new == 2'b11) ? r_rdi_data_tmp[3] : {RD_DATA_WIDTH{1'b0}};

//write instruction memory
genvar i;
generate
    for(i = 0; i < SUB_IQ_NUM; i = i + 1) begin : get_inst_memory_addr
        //write data to siq
        always @(posedge clk) begin
            if(wri_vld && (wri_addr[RD_ADDR_WIDTH+1:RD_ADDR_WIDTH] == i)) begin
                r_inst[i][wri_addr[RD_ADDR_WIDTH-1:0]]              <= wri_data;
            end
        end
        
        //write count
        always @(posedge clk) begin
            if(!rst_n) begin
                r_wr_inst_cnt[i]                                    <= 8'd0;
            end else begin
                if(wri_vld && (wri_addr[RD_ADDR_WIDTH+1:RD_ADDR_WIDTH] == i)) begin
                    // F1 session 首写：r_new_push 在位 → 无条件重启为 1
                    // （覆盖写）。不判 keep_i：keep 在会话间 1→0 翻转时，
                    // keep=0 路径 rdi_done 已把计数清零，重启为 1 与清零后
                    // +1 逐位等价；keep=1 路径防追加（不清零时 +1 会变 8）。
                    if(r_new_push[i]) begin
                        r_wr_inst_cnt[i]                            <= 8'd1;
                    end else begin
                        r_wr_inst_cnt[i]                            <= r_wr_inst_cnt[i] + 8'd1;
                    end
                end

                // F1 keep 门：keep=0 时原样清零（v16 行为逐位等价）；
                // keep=1 时计数跨 launch 存活，host 免重推即可再 launch。
                if(rdi_done && (rdi_iqeid == i) && !keep_i) begin
                    r_wr_inst_cnt[i]                                <= 8'd0;
                end
            end
        end

        // F1 session 首写标志：rdi_done 置位（标志"队列刚跑完一遍"），
        // 下一个写本队列的 wri_vld 消费之。keep=0 路径冗余但无害。
        always @(posedge clk) begin
            if(!rst_n) begin
                r_new_push[i]                                       <= 1'b0;
            end else begin
                if(wri_vld && (wri_addr[RD_ADDR_WIDTH+1:RD_ADDR_WIDTH] == i)) begin
                    r_new_push[i]                                   <= 1'b0;
                end else if(rdi_done && (rdi_iqeid == i)) begin
                    r_new_push[i]                                   <= 1'b1;
                end
            end
        end

        //get siq base address
        always @(posedge clk) begin
            if(!rst_n) begin
                r_siq_base_addr[i]                                  <= {RD_ADDR_WIDTH{1'b1}};
            end else begin
                if(wri_vld && (wri_addr[RD_ADDR_WIDTH+1:RD_ADDR_WIDTH] == i)) begin
                    if(wri_addr[RD_ADDR_WIDTH-1:0] < r_siq_base_addr[i]) begin
                        r_siq_base_addr[i]                          <= wri_addr[RD_ADDR_WIDTH-1:0];
                    end
                end

                // F1 keep 门：keep=1 时 base 也留住（范围闸 (rdi_addr-base)<wr_cnt
                // 依赖 base 不变；重 push 覆盖写时 min 更新照旧工作）。
                if(rdi_done && (rdi_iqeid == i) && !keep_i) begin
                    r_siq_base_addr[i]                              <= {RD_ADDR_WIDTH{1'b1}};
                end
            end
        end
    end
endgenerate

//write addrress memory
genvar m;
generate
    if(EXTRA_ADDR) begin
        assign wra_full     = (wra_iqsid == 2'b00) && (r_wr_addr_cnt[0] == ADDRQ_DEPTH-1) ? 1'b1 :
                              (wra_iqsid == 2'b01) && (r_wr_addr_cnt[1] == ADDRQ_DEPTH-1) ? 1'b1 :
                              (wra_iqsid == 2'b10) && (r_wr_addr_cnt[2] == ADDRQ_DEPTH-1) ? 1'b1 :
                              (wra_iqsid == 2'b11) && (r_wr_addr_cnt[3] == ADDRQ_DEPTH-1) ? 1'b1 : 1'b0;

        for(m = 0; m < SUB_IQ_NUM; m = m + 1) begin : get_addr_memory_addr
            //only between wra_start and wra_end can write address to address memory
            always @(posedge clk) begin
                if(!rst_n) begin
                    r_mem_addr_writable[m]                <= 1'b0;
                end else if(wra_vld) begin
                    if(wra_start & wra_end) begin
                        r_mem_addr_writable[m]            <= 1'b0;
                    end else if(wra_start) begin
                        r_mem_addr_writable[m]            <= 1'b1;
                    end else if(wra_end) begin
                        r_mem_addr_writable[m]            <= 1'b0;
                    end
                end
            end
    
            //write address count
            always @(posedge clk) begin
                if(!rst_n) begin
                    r_wr_addr_cnt[m]                      <= 8'd0;
                end else begin
                    if(wra_vld && (wra_iqsid == m)) begin
                        if(wra_start) begin
                            r_wr_addr_cnt[m]              <= 8'd0;
                        end else if(r_mem_addr_writable[m]) begin
                            r_wr_addr_cnt[m]              <= r_wr_addr_cnt[m] + 8'd1;
                        end
                    end
                end
            end
    
            //write address memory
            always @(posedge clk) begin
                if(wra_vld && (wra_iqsid == m)) begin
                    if(wra_start) begin
                        r_addr[m][0]                      <= wra_data;
                    end else begin
                        r_addr[m][r_wr_addr_cnt[m]+1]     <= wra_data;
                    end
                end
            end
        end
    end else begin
        assign wra_full                                   = 1'b0;
    end
endgenerate



reg [RD_DATA_MEM_DEPTH:0]           r_data_mem_rd_cnt;
reg [RD_DATA_MEM_DEPTH:0]           r_data_mem_wr_cnt;
//write data memory
genvar p;
generate
    if(EXTRA_DATA) begin
        // reg [EXTRA_DATA_WIDTH-1:0]          r_data [0:RD_DATA_MEM_DEPTH-1];
        wire                                w_data_mem_full;
        wire                                w_data_mem_empty;

        assign w_data_mem_empty                 = (r_data_mem_wr_cnt == r_data_mem_rd_cnt);
        assign w_extra_data_fifo_empty          = w_data_mem_empty;
        assign w_extra_wait_send_busy           =
            ((rdi_iqsid_new == 2'b00) && (r_current_state[0] == WAIT_SEND)) ||
            ((rdi_iqsid_new == 2'b01) && (r_current_state[1] == WAIT_SEND)) ||
            ((rdi_iqsid_new == 2'b10) && (r_current_state[2] == WAIT_SEND)) ||
            ((rdi_iqsid_new == 2'b11) && (r_current_state[3] == WAIT_SEND));
        assign w_data_mem_full                  = (r_data_mem_wr_cnt[RD_DATA_MEM_DEPTH-1:0] == r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]) && (r_data_mem_wr_cnt[RD_DATA_MEM_DEPTH] ^ r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH]);
        assign wrd_full                         = w_data_mem_full;

        assign extra_data_exist_data            = ~w_data_mem_empty;

        // ---------------- F2 fix #2 (2026-11-17): keep lane 数据队列跨迭代存活 ----------------
        // 病灶（bit#3 板测二遍挂点之二）：两指针在每次 rdi_done 无条件清零（keep_i 不门控）。
        //   F2 迭代 1 重发取指时 extra_data FIFO 恒空（wr==rd==0），成对分发服务门
        //   (!EXTRA_DATA || extra_data_exist_data || 尾词) 恒假 → iic 卡 FETCH_DECODE，
        //   rdi_done #2 永不置位 → lane14（唯一 EXTRA_DATA lane）二遍停摆。
        // 修复（与指令侧 keep 语义逐条镜像）：
        //   ① wr/rd 指针 rdi_done 清零改门控 !keep_i（keep=1 跨 launch 存活）；
        //   ② rdi_start（launch/迭代重发脉冲）rd 指针回卷 0——keep=1 重发时数据 RAM
        //      内容原位重新配对（数据免重推 = W 常驻语义；keep=0 时 rdi_done 已清零，冗余无害）；
        //   ③ r_data_new_push：rdi_done 置位、其后首个 wrd_vld 重启 wr=1 且写槽 0
        //      （覆盖写语义，防 keep=1 + host 重推时 65+65 溢出 128 深 RAM；keep=0 时
        //      与"清零后 +1"逐位等价，v16 行为不变）。
        reg                                 r_data_new_push;
        always @(posedge clk) begin
            if(!rst_n) begin
                    r_data_new_push                  <= 1'b0;
            end else if(wrd_vld) begin
                    r_data_new_push                  <= 1'b0;
            end else if(rdi_done) begin
                    r_data_new_push                  <= 1'b1;
            end
        end

        always @(posedge clk) begin
            if(!rst_n) begin
                    r_data_mem_wr_cnt                   <= 'd0;
            // Clear the extra-data FIFO write pointer on every program end (rdi_done): symmetric with r_wr_inst_cnt (line 160).
            // Otherwise, when the same EXTRA_DATA program (IQ14 shiftup only) is re-triggered (multi K-block
            // alternating compute), the pointer keeps a stale phase from the previous run: the second trigger misaligns dispatch with data, rd_inst stalls, and rdi_done never asserts.
            // F2 fix #2: keep=1 时不清（W 常驻：迭代重发原位重配，host 重推走覆盖写）。
            end else if(rdi_done && !keep_i) begin
                    r_data_mem_wr_cnt                   <= 'd0;
            // F2 fix #3 (2026-11-18): wr 指针也在 rdi_start 回卷 0——launch 级双指针垃圾回收。
            // 病灶（bit#4 板测 lane14 跨 launch 挂死，Gate I VCS 复现）：fix#2 只回卷 rd 不回卷 wr，
            //   keep=1 时驻留数据跨 launch 存活。重发取指重消费驻留词的同时，ds_t 的并发健康重供
            //   触发 r_data_new_push（rdi_done 置位过）→ wr 由驻留值跳到 1，驻留词被"孤儿化"在
            //   wr/rd 交叉区 → w_data_mem_empty=(wr==rd) 永假 → 尾词被误弹（rd 过冲）→
            //   w_siq_jump_end_drain 永不满足 → rdi_done 永不置位（板测 0x00010001/0x00030000 两签名）。
            //   供数相位（LAT）决定落点：快供=首个重发即交叉挂死（union 形态）；慢供+批间残留词
            //   =下次发射尾词窗口竞态挂死（K14 形态）；慢供无残留=自愈循环（板上偶发通过）。
            // 修复：每次 launch/重发脉冲把 wr/rd 一并归零——取指与重供都从槽 0 干净起步，指针无
            //   交叉可能，批间/迭代间残留词按 launch 粒度回收（恢复 v16 每 done 清零的容差语义，
            //   但粒度放宽到 launch，不破坏 keep 跨迭代 W 常驻）。keep=0 路径 wr 本已在 rdi_done
            //   清零，此分支冗余无害，逐位不变。r_data_new_push 因此完全冗余（保留仅作护栏）。
            end else if(rdi_start) begin
                    r_data_mem_wr_cnt                   <= 'd0;
            end else begin
                if(wrd_vld && !w_data_mem_full) begin
                    if(r_data_new_push) begin
                        r_data_mem_wr_cnt                   <= 'd1;
                        r_data['d0]                       <= wrd_data;
                    end else begin
                        r_data_mem_wr_cnt                   <= r_data_mem_wr_cnt + 'd1;
                        r_data[r_data_mem_wr_cnt]           <= wrd_data;
                    end
                end
            end
        end

        always @(posedge clk) begin
            if(!rst_n) begin
                    r_data_mem_rd_cnt                   <= 'd0;
            // Same as above: clear the read pointer on program end so the next trigger starts cleanly from an empty FIFO (wr==rd==0).
            // F2 fix #2: keep=1 时不清，改在 rdi_start（launch/重发）回卷 0。
            end else if(rdi_done && !keep_i) begin
                    r_data_mem_rd_cnt                   <= 'd0;
            end else if(rdi_start) begin
                    r_data_mem_rd_cnt                   <= 'd0;
            end else begin
                if(rdi_data_valid && !w_data_mem_empty) begin
                    r_data_mem_rd_cnt                   <= r_data_mem_rd_cnt + 'd1;
                end
            end
        end


        

        // assign wrd_full     = (wrd_iqsid == 2'b00) && (r_wr_data_cnt[0] == DATAQ_DEPTH-1) ? 1'b1 :
        //                       (wrd_iqsid == 2'b01) && (r_wr_data_cnt[1] == DATAQ_DEPTH-1) ? 1'b1 :
        //                       (wrd_iqsid == 2'b10) && (r_wr_data_cnt[2] == DATAQ_DEPTH-1) ? 1'b1 :
        //                       (wrd_iqsid == 2'b11) && (r_wr_data_cnt[3] == DATAQ_DEPTH-1) ? 1'b1 : 1'b0;

        // for(p = 0; p < SUB_IQ_NUM; p = p + 1) begin : get_data_memory_addr
        //     //only between wrd_start and wrd_end can write address to address memory
        //     always @(posedge clk) begin
        //         if(!rst_n) begin
        //             r_mem_data_writable[p]                <= 1'b0;
        //         end else if(wrd_vld) begin
        //             if(wrd_start & wrd_end) begin
        //                 r_mem_data_writable[p]            <= 1'b0;
        //             end else if(wrd_start) begin
        //                 r_mem_data_writable[p]            <= 1'b1;
        //             end else if(wrd_end) begin
        //                 r_mem_data_writable[p]            <= 1'b0;
        //             end
        //         end
        //     end
    
        //     //write data count
        //     always @(posedge clk) begin
        //         if(!rst_n) begin
        //             r_wr_data_cnt[p]                      <= 8'd0;
        //         end else begin
        //             if(wrd_vld && (wrd_iqsid == p)) begin
        //                 if(wrd_start) begin
        //                     r_wr_data_cnt[p]              <= 8'd0;
        //                 end else if(r_mem_data_writable[p]) begin
        //                     r_wr_data_cnt[p]              <= r_wr_data_cnt[p] + 8'd1;
        //                 end
        //             end
        //         end
        //     end
    
        //     //write data memory
        //     always @(posedge clk) begin
        //         if(wrd_vld && (wrd_iqsid == p)) begin
        //             if(wrd_start) begin
        //                 r_data[p][0]                      <= wrd_data;
        //             end else begin
        //                 r_data[p][r_wr_data_cnt[p]+1]     <= wrd_data;
        //             end
        //         end
        //     end
        // end
    end else begin
        assign wrd_full                                  = 1'b0;
        assign extra_data_exist_data                     = 1'b0;
        assign w_extra_data_fifo_empty                   = 1'b1;
        assign w_extra_wait_send_busy                    = 1'b0;
    end
endgenerate

//store the received rdi_start in an array
//rdi_start may be continous
always @(posedge clk) begin
    if(~rst_n) begin
        r_rdi_start_wr_cnt                                <= 3'd0;
    end else begin
        if(rdi_start) begin
            r_rdi_start_wr_cnt                            <= r_rdi_start_wr_cnt + 3'd1;
        end
    end
end

//store rdi_iqsid
always @(posedge clk) begin    //write memory
    if(rdi_start) begin
        // r_rdi_start_array[r_rdi_start_wr_cnt]     <= 1'b1;    //
        r_rdi_iqsid_array[r_rdi_start_wr_cnt[1:0]]        <= rdi_iqsid;
    // end else if(rdi_done) begin
        // r_rdi_start_array[r_rdi_start_rd_cnt]     <= 1'b0;
        // r_rdi_iqsid_array[r_rdi_start_rd_cnt]     <= 2'b00;
    end
end

//generate new   rdi_start_new and rdi_iqsid_new to replace rdi_start and rdi_iqsid
// EXTRA_DATA: rdi_done asserts when "all addresses issued" and "EXTRA_DATA fully consumed".
//   IQ14 shiftup = N WRD entries with data + 1 jump-end (consumes no data); therefore ending
//   is allowed while the jump-end is stuck in WAIT_SEND and the FIFO is empty (w_siq_jump_end_drain).
// Non-EXTRA_DATA: still only checks rd_inst>=wr_inst (rd_inst follows rdi_addr_valid).
assign w_siq_addr_done =
    ((rdi_iqsid_new == 2'b00) && (r_rd_addr_cnt[0] >= r_wr_inst_cnt[0])) ||
    ((rdi_iqsid_new == 2'b01) && (r_rd_addr_cnt[1] >= r_wr_inst_cnt[1])) ||
    ((rdi_iqsid_new == 2'b10) && (r_rd_addr_cnt[2] >= r_wr_inst_cnt[2])) ||
    ((rdi_iqsid_new == 2'b11) && (r_rd_addr_cnt[3] >= r_wr_inst_cnt[3]));
assign w_siq_data_aligned =
    ((rdi_iqsid_new == 2'b00) && (r_rd_inst_cnt[0] >= r_wr_inst_cnt[0])) ||
    ((rdi_iqsid_new == 2'b01) && (r_rd_inst_cnt[1] >= r_wr_inst_cnt[1])) ||
    ((rdi_iqsid_new == 2'b10) && (r_rd_inst_cnt[2] >= r_wr_inst_cnt[2])) ||
    ((rdi_iqsid_new == 2'b11) && (r_rd_inst_cnt[3] >= r_wr_inst_cnt[3]));
// jump-end: addresses exhausted, FIFO empty, stuck waiting for data, and paired count == wr-1 (only the jump-end is left)
assign w_siq_jump_end_drain =
    w_extra_wait_send_busy && w_extra_data_fifo_empty && (
    ((rdi_iqsid_new == 2'b00) && (r_rd_inst_cnt[0] + 8'd1 == r_wr_inst_cnt[0])) ||
    ((rdi_iqsid_new == 2'b01) && (r_rd_inst_cnt[1] + 8'd1 == r_wr_inst_cnt[1])) ||
    ((rdi_iqsid_new == 2'b10) && (r_rd_inst_cnt[2] + 8'd1 == r_wr_inst_cnt[2])) ||
    ((rdi_iqsid_new == 2'b11) && (r_rd_inst_cnt[3] + 8'd1 == r_wr_inst_cnt[3])));
// v12 F2: w_cur_wr_nonzero bans the 0>=0 phantom done of a start popped before its writes
// landed; w_cur_hold_pending keeps done from firing while the last request sits in the F1
// hold (its response has not left yet). Healthy protocol (writes complete before doorbell,
// started lanes always have programs) is unaffected: both guards are already satisfied.
assign w_prog_done = w_cur_wr_nonzero && !w_cur_hold_pending && (EXTRA_DATA
    ? (w_siq_addr_done && w_extra_data_fifo_empty && (w_siq_data_aligned || w_siq_jump_end_drain))
    : w_siq_data_aligned);

always @(posedge clk) begin    //generate new start
    if(~rst_n) begin
        rdi_start_new                    <= 1'b0;
        rdi_iqsid_new                    <= 2'b00;
        rdi_done                         <= 1'b0;
        r_rdi_start_rd_cnt               <= 3'd0;
        r_rdi_iqsid_can_send             <= 1'b0;
        rdi_state                        <= WAIT_START;
    end else begin
        case (rdi_state)
            WAIT_START : begin
                rdi_done                 <= 1'b0;

                if(r_rdi_start_wr_cnt != r_rdi_start_rd_cnt) begin
                    rdi_start_new        <= 1'b1;
                    r_rdi_iqsid_can_send <= 1'b1;
                    rdi_iqsid_new        <= r_rdi_iqsid_array[r_rdi_start_rd_cnt[1:0]];
                    rdi_state            <= WAIT_DONE;
                end
            end

            WAIT_DONE: begin
                rdi_start_new            <= 1'b0;

                if(w_prog_done) begin
                    rdi_done             <= 1'b1;
                    r_rdi_iqsid_can_send <= 1'b0;
                    r_rdi_start_rd_cnt   <= r_rdi_start_rd_cnt + 3'd1;
                    rdi_iqeid            <= r_rdi_iqsid_array[r_rdi_start_rd_cnt[1:0]];
                    rdi_state            <= WAIT_START;
                end
            end
        endcase
    end
end

//receive data count
// EXTRA_DATA：
//   r_rd_inst_cnt <- rdi_data_valid (paired dispatch, never ahead)
//   r_rd_addr_cnt <- rdi_addr_valid (incl. jump-end)
// Non-EXTRA_DATA: r_rd_inst_cnt <- rdi_addr_valid (original semantics); r_rd_addr_cnt unused
genvar y;
generate
    if(EXTRA_DATA) begin
        for(y = 0; y < SUB_IQ_NUM; y = y + 1) begin : read_memory_data_cnt_extra
            always @(posedge clk) begin
                if(~rst_n) begin
                    r_rd_inst_cnt[y]                           <= 8'd0;
                    r_rd_addr_cnt[y]                           <= 8'd0;
                end else begin
                    if((rdi_start_new && (rdi_iqsid_new == y)) || (rdi_done && (rdi_iqeid == y))) begin
                        r_rd_inst_cnt[y]                       <= 8'd0;
                        r_rd_addr_cnt[y]                       <= 8'd0;
                    end else begin
                        if(jump_last && jump_flag && (rdi_iqsid_new == y)) begin
                            r_rd_inst_cnt[y]                   <= r_wr_inst_cnt[y];
                            r_rd_addr_cnt[y]                   <= r_wr_inst_cnt[y];
                        end else begin
                            if((rdi_iqsid_new == y) && r_rdi_data_valid_tmp[y]) begin
                                r_rd_inst_cnt[y]               <= r_rd_inst_cnt[y] + 8'd1;
                            end
                            if((rdi_iqsid_new == y) && rdi_addr_valid) begin
                                if(jump_flag)
                                    r_rd_addr_cnt[y]           <= r_rd_addr_cnt[y] + jump_len;
                                else
                                    r_rd_addr_cnt[y]           <= r_rd_addr_cnt[y] + 8'd1;
                            end
                        end
                    end
                end
            end
        end
    end else begin
        for(y = 0; y < SUB_IQ_NUM; y = y + 1) begin : read_memory_data_cnt
            always @(posedge clk) begin
                if(~rst_n) begin
                    r_rd_inst_cnt[y]                           <= 8'd0;
                    r_rd_addr_cnt[y]                           <= 8'd0;
                end else begin
                    if((rdi_start_new && (rdi_iqsid_new == y)) || (rdi_done && (rdi_iqeid == y))) begin
                        r_rd_inst_cnt[y]                       <= 8'd0;
                        r_rd_addr_cnt[y]                       <= 8'd0;
                    end else if(jump_last && jump_flag && (rdi_iqsid_new == y)) begin
                        r_rd_inst_cnt[y]                       <= r_wr_inst_cnt[y];
                    end else if((rdi_iqsid_new == y) && rdi_addr_valid && jump_flag) begin
                        r_rd_inst_cnt[y]                       <= r_rd_inst_cnt[y] + jump_len;
                    end else if((rdi_iqsid_new == y) && rdi_addr_valid) begin
                        r_rd_inst_cnt[y]                       <= r_rd_inst_cnt[y] + 8'd1;
                    end
                end
            end
        end
    end
endgenerate

// (r_current_state / WAIT_RD_REQ / WAIT_SEND moved up to the module header)

// generate
//     if(EXTRA_DATA && (!EXTRA_DATA)) begin
//         assign extra_data_exist_data                  = ~w_data_mem_empty;
//     end else begin
//         assign extra_data_exist_data                  = 1'b0;
//     end
// endgenerate

//read data from instruction memory
genvar z;
generate
    for(z = 0; z < SUB_IQ_NUM; z = z + 1) begin : read_memory_data
        if(EXTRA_ADDR && EXTRA_DATA) begin    //need wait extra address and extra data
            //confirm whether extra data and address is empty
            always @(posedge clk) begin
                if(~rst_n) begin
                    // extra_data_exist_data[z]              <= 1'b0;
                    extra_addr_exist_data[z]              <= 1'b0;
                end else begin
                    if(wra_start && (wra_iqsid == z)) begin
                        extra_addr_exist_data[z]          <= 1'b1;
                    //when last extra data read out, then extra_addr_exist_data[z]=0
                    end else if(((r_rd_inst_cnt[z] >= r_wr_inst_cnt[z]) && r_rdi_data_valid_tmp[z]) && ((r_rd_inst_cnt[z] >= (r_wr_data_cnt[z]+1)) && r_rdi_data_valid_tmp[z]) && ((r_rd_inst_cnt[z] >= (r_wr_addr_cnt[z]+1)) && r_rdi_data_valid_tmp[z])) begin
                        extra_addr_exist_data[z]          <= 1'b0;
                    end

                    // if(wrd_start && (wrd_iqsid == z)) begin
                    //     extra_data_exist_data[z]          <= 1'b1;
                    // end else if(((r_rd_inst_cnt[z] >= r_wr_inst_cnt[z]) && r_rdi_data_valid_tmp[z]) && ((r_rd_inst_cnt[z] >= (r_wr_data_cnt[z]+1)) && r_rdi_data_valid_tmp[z]) && ((r_rd_inst_cnt[z] >= (r_wr_addr_cnt[z]+1)) && r_rdi_data_valid_tmp[z])) begin
                    //     extra_data_exist_data[z]          <= 1'b0;
                    // end
                end
            end

            always @(posedge clk) begin
                if(~rst_n) begin
                    r_current_state[z]                    <= WAIT_RD_REQ;
                end else begin
                    r_current_state[z]                    <= r_next_state[z];
                end
            end

            always @(*) begin
                r_rdi_data_valid_tmp[z]                   = 1'b0;
                r_rdi_data_tmp[z]                         = {r_addr[z][rdi_addr], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                r_next_state[z]                           = r_current_state[z];

                case(r_current_state[z])
                    WAIT_RD_REQ: begin
                        if((rdi_iqsid_new == z) && r_rdi_iqsid_can_send && rdi_addr_valid) begin
                            if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && extra_data_exist_data && ((r_rd_inst_cnt[z] <= r_wr_addr_cnt[z])  && extra_addr_exist_data[z])) begin    //instruction/data/address memory all have data
                                r_rdi_data_valid_tmp[z]   = 1'b1;
                                r_rdi_data_tmp[z]         = {r_addr[z][rdi_addr], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                            end else begin
                                r_rdi_data_valid_tmp[z]   = 1'b0;
                                //when rdi_addr_valid=1, but memory is not ready, need wait
                                r_next_state[z]           = WAIT_SEND;
                            end
                        end
                    end
    
                    WAIT_SEND: begin
                        //when extra data/addr data is ready
                        if((r_rd_inst_cnt[z] <= r_wr_inst_cnt[z]) && extra_data_exist_data && ((r_rd_inst_cnt[z] <= r_wr_addr_cnt[z]+1)  && extra_addr_exist_data[z])) begin    //instruction/data/address memory all have data
                            r_rdi_data_valid_tmp[z]       = 1'b1;
                            r_rdi_data_tmp[z]             = {r_addr[z][rdi_addr], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                            r_next_state[z]               = WAIT_RD_REQ;
                        end
                    end
    
                    default: begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;
                        r_rdi_data_tmp[z]                 = {r_addr[z][rdi_addr], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                        r_next_state[z]                   = WAIT_SEND;
                    end
                endcase
            end




        end else if(EXTRA_DATA) begin    //need wait extra data only (no EXTRA_ADDR: do not wait for address readiness)
            //confirm whether extra data is empty
            always @(posedge clk) begin
                if(~rst_n) begin
                    extra_addr_exist_data[z]              <= 1'b0;
                end else begin
                    extra_addr_exist_data[z]              <= 1'b0;  // EXTRA_ADDR=0: address side always empty
                end
            end

            always @(posedge clk) begin
                if(~rst_n) begin
                    r_current_state[z]                    <= WAIT_RD_REQ;
                // After done is judged in WAIT_SEND for jump-end, the FSM stays waiting for data; rdi_done must
                // pull it back to WAIT_RD_REQ, otherwise the first beat of the next smi_ds_t round phantom-dispatches and EXTRA_DATA deadlocks misaligned.
                end else if(rdi_done && (rdi_iqeid == z)) begin
                    r_current_state[z]                    <= WAIT_RD_REQ;
                end else begin
                    r_current_state[z]                    <= r_next_state[z];
                end
            end

            always @(*) begin
                r_rdi_data_valid_tmp[z]                   = 1'b0;
                // r_rdi_data_tmp[z]                         = {r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                r_rdi_data_tmp[z]                         = {r_inst[z][rdi_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr][0]};
                r_next_state[z]                           = r_current_state[z];

                case(r_current_state[z])
                    WAIT_RD_REQ: begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;

                        if((rdi_iqsid_new == z) && r_rdi_iqsid_can_send && rdi_addr_valid)  begin
                            // v12 F1: + landed-write range gate; blocked requests are held module-level
                            if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && extra_data_exist_data && ((rdi_addr - r_siq_base_addr[z]) < r_wr_inst_cnt[z])) begin    //instruction/data memory all have data
                                r_rdi_data_valid_tmp[z]   = 1'b1;
                                // r_rdi_data_tmp[z]         = {r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                                r_rdi_data_tmp[z]         = {r_inst[z][rdi_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr][0]};
                            end else if(w_hold_serve && (r_req_hold_lane == z) && extra_data_exist_data) begin
                                r_rdi_data_valid_tmp[z]   = 1'b1;
                                r_rdi_data_tmp[z]         = {r_inst[z][r_req_hold_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][r_req_hold_addr][0]};
                                r_next_state[z]           = WAIT_RD_REQ;
                            end else begin
                                r_rdi_data_valid_tmp[z]   = 1'b0;
                                //when rdi_addr_valid=1, but memory is not ready, need wait
                                r_next_state[z]           = WAIT_SEND;
                            end
                        end else if(w_hold_serve && (r_req_hold_lane == z) && extra_data_exist_data) begin
                            r_rdi_data_valid_tmp[z]       = 1'b1;
                            r_rdi_data_tmp[z]             = {r_inst[z][r_req_hold_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][r_req_hold_addr][0]};
                        end
                    end

                    WAIT_SEND: begin
                        // v12 F1: + landed-write range gate (same self-throttle as the plain branch)
                        if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && extra_data_exist_data && ((rdi_addr - r_siq_base_addr[z]) < r_wr_inst_cnt[z])) begin    //instruction/data memory all have data
                            r_rdi_data_valid_tmp[z]       = 1'b1;
                            // r_rdi_data_tmp[z]             = {r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                            r_rdi_data_tmp[z]             = {r_inst[z][rdi_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr][0]};
                            r_next_state[z]               = WAIT_RD_REQ;
                        end else if(w_hold_serve && (r_req_hold_lane == z) && extra_data_exist_data) begin
                            r_rdi_data_valid_tmp[z]       = 1'b1;
                            r_rdi_data_tmp[z]             = {r_inst[z][r_req_hold_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][r_req_hold_addr][0]};
                            r_next_state[z]               = WAIT_RD_REQ;
                        end
                    end
    
                    default: begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;
                        // r_rdi_data_tmp[z]                 = {r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr]};
                        r_rdi_data_tmp[z]                 = {r_inst[z][rdi_addr][(WR_INST_WIDTH-1) -: 47], r_data[r_data_mem_rd_cnt[RD_DATA_MEM_DEPTH-1:0]], r_inst[z][rdi_addr][0]};
                        r_next_state[z]                   = WAIT_SEND;
                    end
                endcase
            end
        end else if(EXTRA_ADDR) begin    //need wait extra address
            //confirm whether extra address is empty
            always @(posedge clk) begin
                if(~rst_n) begin
                    extra_addr_exist_data[z]              <= 1'b0;
                    // extra_data_exist_data[z]              <= 1'b0;
                end else begin
                    if(wra_start && (wra_iqsid == z)) begin
                        extra_addr_exist_data[z]          <= 1'b1;
                    end else if((r_rd_inst_cnt[z] >= r_wr_inst_cnt[z]) && (r_rd_inst_cnt[z] >= (r_wr_addr_cnt[z]+1))) begin
                        extra_addr_exist_data[z]          <= 1'b0;
                    end
                end
            end

            always @(posedge clk) begin
                if(~rst_n) begin
                    r_current_state[z]                    <= WAIT_RD_REQ;
                end else begin
                    r_current_state[z]                    <= r_next_state[z];
                end
            end

            always @(*) begin
                r_rdi_data_valid_tmp[z]                   = 1'b0;
                r_rdi_data_tmp[z]                         = {r_addr[z][rdi_addr], r_inst[z][rdi_addr]};
                r_next_state[z]                           = r_current_state[z];

                case(r_current_state[z])
                    WAIT_RD_REQ: begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;

                        if((rdi_iqsid_new == z) && r_rdi_iqsid_can_send && rdi_addr_valid) begin
                            if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && ((r_rd_inst_cnt[z] <= r_wr_addr_cnt[z]) && extra_addr_exist_data[z])) begin    //instruction/address memory all have data
                                r_rdi_data_valid_tmp[z]   = 1'b1;
                                r_rdi_data_tmp[z]         = {r_addr[z][rdi_addr], r_inst[z][rdi_addr]};
                            end else begin
                                r_rdi_data_valid_tmp[z]   = 1'b0;
                                //when rdi_addr_valid=1, but memory is not ready, need wait
                                r_next_state[z]           = WAIT_SEND;
                            end
                        end
                    end
    
                    WAIT_SEND: begin
                            if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && ((r_rd_inst_cnt[z] <= r_wr_addr_cnt[z]) && extra_addr_exist_data[z])) begin    //instruction/address memory all have data
                            r_rdi_data_valid_tmp[z]       = 1'b1;
                            r_rdi_data_tmp[z]             = {r_addr[z][rdi_addr], r_inst[z][rdi_addr]};
                            r_next_state[z]               = WAIT_RD_REQ;
                        end
                    end
    
                    default: begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;
                        r_rdi_data_tmp[z]                 = {r_addr[z][rdi_addr], r_inst[z][rdi_addr]};
                        r_next_state[z]                   = WAIT_SEND;
                    end
                endcase
            end
        end else begin    //!EXTRA_ADDR && !EXTRA_DATA    //don't need wait extra address and extra data
            always @(posedge clk) begin
                // extra_data_exist_data[z]                  <= 1'b0;
                extra_addr_exist_data[z]                  <= 1'b0;
                r_current_state[z]                        <= WAIT_RD_REQ;
            end

            always @(*) begin
                if((rdi_iqsid_new == z) && r_rdi_iqsid_can_send) begin
                    //rd amount <= wr amount, and (v12 F1) the fetched slot must lie inside the
                    //landed-write range [base, base+wr_cnt); a blocked request is held module-
                    //level and re-served here once its write lands (self-throttle, no loss).
                    if((r_rd_inst_cnt[z] < r_wr_inst_cnt[z]) && rdi_addr_valid && ((rdi_addr - r_siq_base_addr[z]) < r_wr_inst_cnt[z])) begin
                        r_rdi_data_valid_tmp[z]           = 1'b1;
                        r_rdi_data_tmp[z]                 = r_inst[z][rdi_addr];
                    end else if(w_hold_serve && (r_req_hold_lane == z)) begin
                        r_rdi_data_valid_tmp[z]           = 1'b1;
                        r_rdi_data_tmp[z]                 = r_inst[z][r_req_hold_addr];
                    end else begin
                        r_rdi_data_valid_tmp[z]           = 1'b0;
                        r_rdi_data_tmp[z]                 = r_inst[z][rdi_addr];
                    end
                end else begin
                    r_rdi_data_valid_tmp[z]               = 1'b0;
                    r_rdi_data_tmp[z]                     = r_inst[z][rdi_addr];
                end
            end
        end
    end
endgenerate

// ---------------- v12 (2026-11-04 §37) ILA probe mirrors ----------------
// Unpacked per-lane arrays can't be probed reliably post-synth; flatten the C2
// refill-race discriminator set and drive it OUT through dbg_iq_refill_o.
// NOTE(v12 respin #3): inside inst_queen BOTH the wire+assign mirrors (3666)
// and the module-level mark_debug reg mirrors (3670) vanished from the netlist
// (no warning, no log — diag20/diag23), while the identical wire form survived
// in iic / dly_queen. Working form = house-proven port + parent wire tap:
// the port driver cone has a functional load at the hierarchy boundary and is
// never swept; the mark_debug lives on the parent's wire (same survival class
// as dbg_iic_fetch / dbg_queen_mem_cnt). Combinational tap: no sample delay.
// Bit layout (MSB->LSB): base3..0[28] cnt3..0[32] valid_tmp[4] can_send[1]
//                        iqsid_new[2] rdi_done[1] start_new[1] req_hold[1] req_served[1]
// The C1 write-port mirror (wri_vld/addr/data) lives at smi_top level
// (dbg_smi_iq27_wri) where the functional wri buses are directly visible.
assign dbg_iq_refill_o = {r_siq_base_addr[3], r_siq_base_addr[2], r_siq_base_addr[1], r_siq_base_addr[0],
                          r_wr_inst_cnt[3], r_wr_inst_cnt[2], r_wr_inst_cnt[1], r_wr_inst_cnt[0],
                          r_rdi_data_valid_tmp, r_rdi_iqsid_can_send, rdi_iqsid_new, rdi_done, rdi_start_new,
                          r_req_hold, w_req_served};

// v13 ⑨: F1 hold 单比特导出（53 lane × {inst_vld, rdi_done, f1_hold} 判别 F5/F1 回归）
assign dbg_req_hold_o = r_req_hold;

endmodule
