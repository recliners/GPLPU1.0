// =============================================================================
// Module: ds_inst_manager
// Function: In-order DS dispatch and per-instruction credit aggregation.
// 两类指令共享一个流，按序切换。连续转置可同时占用两个 bank。
// =============================================================================

`timescale 1ns / 1ps

module ds_inst_manager #(
    parameter DEPTH = 16,
    parameter AW    = (DEPTH > 1) ? $clog2(DEPTH) : 1
)(
    input  wire        clk,
    input  wire        rst_n,

    // From Decoder
    input  wire [5:0]  crd_ds,
    input  wire        inst_fire,
    input  wire [32:0] inst_data,
    input  wire        last_active_smc,

    // From Engines（各自完成信号）
    input  wire        reshape_done,
    input  wire        transpose_done,
    // From Engines（能力指示）
    input  wire        transpose_inst_ready,

    // To Engines（各自发射脉冲）
    output reg         engine_start_reshape,
    output reg         engine_start_transpose,
    output wire        cur_op_type,
    output wire [1:0]  cur_data_type,
    output wire [7:0]  cur_r_in_cnt,
    output wire [7:0]  cur_r_out_cnt,
    output wire [4:0]  cur_t_dim0_cnt,
    output wire [4:0]  cur_t_dim1_cnt,

    // 供 data_shuffle 做流选路：谁先占用共享流
    output wire        reshape_busy,
    output wire        transpose_busy,
    output wire        first_issued_reshape,  // 1=reshape 先占流，0=transpose 先占流（仅当两路都 busy 时用）

    // Feedback to SMI
    output reg  [5:0]  crd_ds_o // {inst_id[5:2], done[1], vld[0]}
);

    // op_type(1) + inst_id(4) + data_type(2) + r_in(8) + r_out(8) + t_dim0(5) + t_dim1(5) = 33 bits
    localparam ENTRY_W = 33;

    reg [ENTRY_W-1:0] inst_fifo [0:(DEPTH-1)];
    reg [AW-1:0] wr_ptr, rd_ptr;
    reg [AW:0]   count;

    reg         reshape_busy_r, transpose_busy_r;  // 内部 reg，输出为 wire 由 assign 驱动
    reg         first_issued_r;   // 1=reshape 先占流，0=transpose
    reg  [3:0]  rsh_inst_id;
    // transpose 最小两槽 inst_id 队列（head=q0, tail=q1）
    reg  [3:0]  trp_id_q0, trp_id_q1;
    reg  [1:0]  trp_inflight_cnt;        // 0..2

    // Reshape exposes idle as a level. Only count its return to idle after a start.
    reg reshape_done_d1;
    wire reshape_done_pulse = reshape_busy_r && reshape_done && !reshape_done_d1;
    wire transpose_done_pulse = transpose_done && (trp_inflight_cnt != 0);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) reshape_done_d1 <= 1'b1;
        else        reshape_done_d1 <= reshape_done;
    end

    wire fifo_empty = (count == 0);
    wire fifo_full  = (count == DEPTH);
    wire accept = inst_fire && !fifo_full;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= 0;
        end else if (accept) begin
            inst_fifo[wr_ptr] <= {inst_data};
            wr_ptr <= (wr_ptr == DEPTH - 1) ? 0 : (wr_ptr + 1);
        end
    end

    wire [ENTRY_W-1:0] curr_inst = inst_fifo[rd_ptr];
    wire [3:0] curr_id = curr_inst[4:1];

    wire can_issue_reshape   = !fifo_empty && (curr_inst[0] == 1'b0) && !reshape_busy_r && !transpose_busy_r;
    wire can_issue_transpose = !fifo_empty && (curr_inst[0] == 1'b1) && (trp_inflight_cnt < 2) &&
                               !reshape_busy_r && transpose_inst_ready && !engine_start_transpose;
    wire can_issue          = can_issue_reshape || can_issue_transpose;

    // 指令参数打一拍输出，与 engine_start_* 同拍对齐（start 为 reg 会晚一拍被下游看到，故 cur_* 用发射拍锁存值）
    reg [ENTRY_W-1:0] cur_inst_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            cur_inst_r <= 0;
        else if (can_issue_reshape || can_issue_transpose)
            cur_inst_r <= curr_inst;
    end

    assign cur_op_type    = cur_inst_r[0];       // 0=reshape, 1=transpose
    assign cur_data_type  = cur_inst_r[6:5];
    assign cur_r_in_cnt   = cur_inst_r[14:7];
    assign cur_r_out_cnt  = cur_inst_r[22:15];
    assign cur_t_dim0_cnt = cur_inst_r[27:23];
    assign cur_t_dim1_cnt = cur_inst_r[32:28];


    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_ptr <= 0;
            reshape_busy_r <= 0; transpose_busy_r <= 0;
            engine_start_reshape <= 0; engine_start_transpose <= 0;
            first_issued_r <= 1'b0;
            rsh_inst_id <= 0;
            trp_id_q0 <= 0; trp_id_q1 <= 0;
            trp_inflight_cnt <= 0;
        end else begin
            engine_start_reshape <= can_issue_reshape;
            engine_start_transpose <= can_issue_transpose;
            if (can_issue)
                rd_ptr <= (rd_ptr == DEPTH - 1) ? 0 : rd_ptr + 1'b1;
            if (can_issue_reshape) begin
                reshape_busy_r <= 1'b1;
                rsh_inst_id <= curr_id;
                first_issued_r <= 1'b1;
            end else if (reshape_done_pulse) begin
                reshape_busy_r <= 1'b0;
            end
            if (can_issue_transpose) first_issued_r <= 1'b0;
            case ({can_issue_transpose, transpose_done_pulse})
                2'b10: begin
                    if (trp_inflight_cnt == 0) trp_id_q0 <= curr_id;
                    else trp_id_q1 <= curr_id;
                    trp_inflight_cnt <= trp_inflight_cnt + 1'b1;
                    transpose_busy_r <= 1'b1;
                end
                2'b01: begin
                    trp_id_q0 <= trp_id_q1;
                    trp_inflight_cnt <= trp_inflight_cnt - 1'b1;
                    transpose_busy_r <= (trp_inflight_cnt == 2);
                end
                // Issue is allowed only below two entries, so replace the sole head.
                2'b11: trp_id_q0 <= curr_id;
                default: ;
            endcase
        end
    end

    assign reshape_busy = reshape_busy_r;
    assign transpose_busy = transpose_busy_r;
    assign first_issued_reshape = first_issued_r;

    // count = FIFO 内条目数；-1 仅当 pop（向任一引擎发射时）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) count <= 0;
        else begin
            case ({accept, can_issue})
                2'b10: count <= count + 1;
                2'b01: count <= count - 1;
                default: count <= count;
            endcase
        end
    end

    // IQ92 bounds outstanding requests to DEPTH (four in SMC_ALL). Its 4-bit
    // IDs are unique until retirement, but need not be consecutive at this SMC.
    // Keep an independent retirement order: the dispatch FIFO pops much earlier.
    reg [3:0] order_id [0:DEPTH-1];
    reg [AW-1:0] retire_ptr;
    reg [AW:0] outstanding;
    reg [15:0] local_done, downstream_done;
    wire [3:0] head_id = order_id[retire_ptr];
    wire retire = (outstanding != 0) && local_done[head_id] && downstream_done[head_id];
    wire [3:0] new_id = inst_data[4:1];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            retire_ptr <= 0;
            outstanding <= 0;
            local_done <= 0;
            downstream_done <= 0;
            crd_ds_o <= 0;
        end else begin
            crd_ds_o <= retire ? {head_id, 2'b11} : 6'b0;
            case ({accept, retire})
                2'b10: outstanding <= outstanding + 1'b1;
                2'b01: outstanding <= outstanding - 1'b1;
                default: ;
            endcase
            if (retire) begin
                retire_ptr <= (retire_ptr == DEPTH-1) ? 0 : retire_ptr + 1'b1;
                local_done[head_id] <= 1'b0;
                downstream_done[head_id] <= 1'b0;
            end
            if (accept) begin
                order_id[wr_ptr] <= new_id;
                downstream_done[new_id] <= last_active_smc;
            end
            if (crd_ds[1:0] == 2'b11) downstream_done[crd_ds[5:2]] <= 1'b1;
            if (reshape_done_pulse)   local_done[rsh_inst_id] <= 1'b1;
            if (transpose_done_pulse) local_done[trp_id_q0] <= 1'b1;
        end
    end
`ifndef SYNTHESIS
    // synthesis translate_off
    always @(posedge clk) begin
        if (rst_n && inst_fire && (fifo_full || ((outstanding == DEPTH) && !retire)))
            $error("DS instruction exceeds the configured outstanding limit");
    end
    // synthesis translate_on
`endif
endmodule
