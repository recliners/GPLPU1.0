// =============================================================================
// Module: ds_inst_manager
// Function: Manages a 16-deep instruction queue and provides feedback to SMI.
// Reshape 与 Transpose 独立发射、可并行：共用一个 FIFO，按队头目标引擎是否空闲发射，不等待另一引擎完成。
// =============================================================================

`timescale 1ns / 1ps

module ds_inst_manager #(
    parameter DEPTH = 16,
    parameter AW    = 4  // clog2(16)
)(
    input  wire        clk,
    input  wire        rst_n,

    // From Decoder
    input  wire [5:0]  crd_ds,
    input  wire        inst_fire,
    input  wire [32:0] inst_data,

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

    reg [5:0] crd_ds_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            crd_ds_r <= 6'b0;
        end else begin
            crd_ds_r <= crd_ds;
        end
    end

    // done 语义处理：
    // - reshape_done 为 done=!active（空闲电平），因此需要上升沿作为“完成脉冲”
    // - transpose_done 在当前实现中为完成脉冲（仍做一拍延迟用于稳健）
    reg reshape_done_d1, transpose_done_d1;
    wire reshape_done_pulse   = reshape_done && !reshape_done_d1;
    wire transpose_done_pulse = transpose_done && !transpose_done_d1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reshape_done_d1 <= 1'b0;
            transpose_done_d1 <= 1'b0;
        end else begin
            reshape_done_d1 <= reshape_done;
            transpose_done_d1 <= transpose_done;
        end
    end

    wire fifo_empty = (count == 0);
    wire fifo_full  = (count == DEPTH);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= 0;
        end else if (inst_fire && !fifo_full) begin
            inst_fifo[wr_ptr] <= {inst_data};
            wr_ptr <= (wr_ptr == DEPTH - 1) ? 0 : (wr_ptr + 1);
        end
    end

    wire [ENTRY_W-1:0] curr_inst = inst_fifo[rd_ptr];
    wire [3:0] curr_id = curr_inst[4:1];

    wire can_issue_reshape   = !fifo_empty && (curr_inst[0] == 1'b0) && !reshape_busy_r;
    wire can_issue_transpose = !fifo_empty && (curr_inst[0] == 1'b1) && (trp_inflight_cnt < 2) &&
                               transpose_inst_ready && !engine_start_transpose;
    wire can_issue          = can_issue_reshape || can_issue_transpose;

    // 指令参数打一拍输出，与 engine_start_* 同拍对齐（start 为 reg 会晚一拍被下游看到，故 cur_* 用发射拍锁存值）
    // 商业化常见做法：数据与使能同拍对齐，不推迟 rd_ptr，避免影响下一拍发射吞吐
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
            engine_start_reshape <= 0;
            engine_start_transpose <= 0;
            if (can_issue_reshape) begin
                rd_ptr <= (rd_ptr == DEPTH - 1) ? 0 : (rd_ptr + 1);
                reshape_busy_r <= 1;
                rsh_inst_id <= curr_id;
                engine_start_reshape <= 1;
                if (!transpose_busy_r) first_issued_r <= 1'b1;
            end else if (can_issue_transpose) begin
                rd_ptr <= (rd_ptr == DEPTH - 1) ? 0 : (rd_ptr + 1);
                // push 当前 id 到两槽队列
                if (trp_inflight_cnt == 0) trp_id_q0 <= curr_id;
                else                       trp_id_q1 <= curr_id;
                trp_inflight_cnt <= trp_inflight_cnt + 1'b1;
                transpose_busy_r <= 1;  // 只要 inflight_cnt>0 就保持 busy
                engine_start_transpose <= 1;
                if (!reshape_busy_r) first_issued_r <= 1'b0;
            end
            if (reshape_done_pulse)  reshape_busy_r <= 0;
            if (transpose_done_pulse) begin
                // pop head；若有 2 条则 shift
                if (trp_inflight_cnt == 2) begin
                    trp_id_q0 <= trp_id_q1;
                    trp_id_q1 <= 4'd0;
                end else begin
                    trp_id_q0 <= 4'd0;
                end
                trp_inflight_cnt <= trp_inflight_cnt - 1'b1;
                if (trp_inflight_cnt == 1) transpose_busy_r <= 0; // 从1->0 时清 busy
            end
        end
    end

    assign reshape_busy = reshape_busy_r;
    assign transpose_busy = transpose_busy_r;
    assign first_issued_reshape = first_issued_r;

    // count = FIFO 内条目数；-1 仅当 pop（向任一引擎发射时）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) count <= 0;
        else begin
            case ({inst_fire && !fifo_full, can_issue})
                2'b10: count <= count + 1;
                2'b01: count <= count - 1;
                default: count <= count;
            endcase
        end
    end

    // Status Feedback to SMI（任一引擎完成即上报对应 inst_id）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) crd_ds_o <= 6'b0;
        else if (reshape_done_pulse && crd_ds_r[1:0] == 2'b11)  crd_ds_o <= {rsh_inst_id, 2'b11};
        else if (transpose_done_pulse && crd_ds_r[1:0] == 2'b11) crd_ds_o <= {trp_id_q0, 2'b11};
        else crd_ds_o <= 6'b0;
    end

endmodule
