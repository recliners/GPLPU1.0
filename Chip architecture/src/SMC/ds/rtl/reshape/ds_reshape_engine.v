// =============================================================================
// Module: ds_reshape_engine
// 三级流水：Input Compactor (按 r_in_cnt 压实) -> Circular FIFO -> Output Formatter (按 r_out_cnt 截取 + TLAST)
// 与发射约定：inst_fire 单周期有效时锁存 data_type/r_in_cnt/r_out_cnt；done = !active（无指令在执行时为 1，便于 TB 采样）。
// =============================================================================

`timescale 1ns / 1ps

module ds_reshape_engine #(
    parameter DATA_W    = 128,
    parameter FIFO_AW   = 7
)(
    input  wire                clk,
    input  wire                rst_n,

    input  wire                inst_fire,
    input  wire [1:0]          data_type,
    input  wire [7:0]          r_in_cnt,
    input  wire [7:0]          r_out_cnt,

    output wire                done,

    input  wire [DATA_W-1:0]   s_tdata,
    input  wire                s_tvalid,
    output wire                s_tready,
    input  wire                s_tlast,
    input  wire [DATA_W/8-1:0] s_tkeep,   // 字节有效掩码；与 r_in_cnt 不同（r_in_cnt=元素数），当前逻辑仅用 r_in_cnt
    input  wire [1:0]          s_tid,     // 源/目的 tid，首拍锁存后随输出带出，用于顶层路由

    output wire [DATA_W-1:0]   m_tdata,
    output wire                m_tvalid,
    input  wire                m_tready,
    output wire                m_tlast,
    output wire [DATA_W/8-1:0] m_tkeep,
    output wire [1:0]          m_tid      // 与 s_tid 一致，供 egress 选路
);

    localparam BYTE_N = DATA_W / 8;
    localparam BW = $clog2(2*DATA_W+1);
    localparam FIFO_DEPTH = 1 << FIFO_AW;

    // Each input contains r_in_cnt densely packed elements, low bits first.
    // Keep normal frame buffering, but start draining at capacity so that
    // long frames can make progress before their final input beat arrives.
    reg active, first_word, input_done, draining;
    reg [1:0] curr_tid;
    reg [BW-1:0] in_bits, out_bits, tail_bits;
    reg [FIFO_AW-1:0] wr_ptr, rd_ptr;
    reg [FIFO_AW:0] fifo_cnt;
    wire fifo_full = fifo_cnt == FIFO_DEPTH;
    wire fifo_empty = fifo_cnt == 0;
    wire start = inst_fire && !active;
    wire s_fire = s_tvalid && s_tready;
    wire m_fire = m_tvalid && m_tready;
    wire finish = m_fire && m_tlast;
    assign s_tready = active && !input_done && !fifo_full;
    assign done = !active;

    // One input can produce at most one full word plus a partial tail.
    reg [DATA_W-1:0] wr_acc;
    reg [BW-1:0] wr_bits;
    wire [BW-1:0] packed_bits = wr_bits + in_bits;
    wire [DATA_W-1:0] masked = s_tdata & ({DATA_W{1'b1}} >> (DATA_W-in_bits));
    wire [2*DATA_W-1:0] packed_data = {{DATA_W{1'b0}}, wr_acc} |
                                      ({{DATA_W{1'b0}}, masked} << wr_bits);
    wire full_word = packed_bits >= DATA_W;
    wire [BW-1:0] remainder = full_word ? packed_bits - DATA_W : packed_bits;
    wire flush = input_done && (wr_bits != 0);
    wire fifo_wr = (s_fire && full_word) || (flush && !fifo_full);
    wire [DATA_W-1:0] compactor_wr_data = flush ? wr_acc : packed_data[DATA_W-1:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active <= 0;
            first_word <= 0;
            input_done <= 0;
            draining <= 0;
            curr_tid <= 0;
            in_bits <= 0;
            out_bits <= 0;
            tail_bits <= 0;
            wr_acc <= 0;
            wr_bits <= 0;
        end else if (start) begin
            active <= 1;
            first_word <= 1;
            input_done <= 0;
            draining <= 0;
            in_bits <= (r_in_cnt << data_type) << 2;
            out_bits <= (r_out_cnt << data_type) << 2;
            wr_acc <= 0;
            wr_bits <= 0;
        end else if (active) begin
            if (fifo_full || (s_fire && s_tlast)) draining <= 1;
            if (s_fire) begin
                if (first_word) curr_tid <= s_tid;
                first_word <= 0;
                wr_acc <= full_word ? packed_data[2*DATA_W-1:DATA_W] : packed_data[DATA_W-1:0];
                wr_bits <= remainder;
                if (s_tlast) begin
                    input_done <= 1;
                    tail_bits <= remainder == 0 ? DATA_W : remainder;
                end
            end else if (flush && fifo_wr) begin
                wr_bits <= 0;
                wr_acc <= 0;
            end
            if (finish) begin
                active <= 0;
                draining <= 0;
            end
        end
    end

    // Split inferred SRAM into two banks when FIFO_AW>1: halves decode fanout (max_cap).
    wire [DATA_W-1:0] fifo_mem_rd_word;
    generate
        if (FIFO_AW > 1) begin : gen_fifo_dual_bank
            localparam FIFO_HALF_DEP = (1 << (FIFO_AW - 1));
            reg [DATA_W-1:0] fifo_mem_lo [0:FIFO_HALF_DEP-1];
            reg [DATA_W-1:0] fifo_mem_hi [0:FIFO_HALF_DEP-1];
            always @(posedge clk) begin
                if (fifo_wr) begin
                    if (wr_ptr[FIFO_AW-1])
                        fifo_mem_hi[wr_ptr[FIFO_AW-2:0]] <= compactor_wr_data;
                    else
                        fifo_mem_lo[wr_ptr[FIFO_AW-2:0]] <= compactor_wr_data;
                end
            end
            wire [FIFO_AW-2:0] rd_idx = rd_ptr[FIFO_AW-2:0];
            assign fifo_mem_rd_word = rd_ptr[FIFO_AW-1] ? fifo_mem_hi[rd_idx] : fifo_mem_lo[rd_idx];
        end else begin : gen_fifo_single
            reg [DATA_W-1:0] fifo_mem [0:(1<<FIFO_AW)-1];
            always @(posedge clk) begin
                if (fifo_wr) fifo_mem[wr_ptr] <= compactor_wr_data;
            end
            assign fifo_mem_rd_word = fifo_mem[rd_ptr];
        end
    endgenerate
    // Count actual resident words, including a flushed partial word. The
    // last FIFO read is identifiable only after any pending flush completes.
    reg [2*DATA_W-1:0] rd_buf;
    reg [BW-1:0] rd_bits;
    wire tail_stored = input_done && !flush;
    wire all_loaded = tail_stored && fifo_empty;
    wire last_read = tail_stored && (fifo_cnt == 1);
    wire [BW-1:0] fetch_bits = last_read ? tail_bits : DATA_W;
    wire [BW-1:0] send_bits = rd_bits < out_bits ? rd_bits : out_bits;
    wire [BW-1:0] send_bytes = (send_bits + 7) >> 3;

    // Refill and output can proceed on the same edge. Keeping a spare word
    // decouples the memory read enable from the downstream ready path.
    wire fifo_rd_en = draining && !fifo_empty && (rd_bits <= DATA_W);
    wire [2*DATA_W-1:0] refill = fifo_rd_en ?
        ({{DATA_W{1'b0}}, fifo_mem_rd_word} << rd_bits) : 0;
    wire [BW-1:0] appended_bits = rd_bits + (fifo_rd_en ? fetch_bits : 0);
    wire [2*DATA_W-1:0] appended = rd_buf | refill;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= 0;
            rd_ptr <= 0;
            fifo_cnt <= 0;
            rd_buf <= 0;
            rd_bits <= 0;
        end else begin
            if (fifo_wr) wr_ptr <= wr_ptr + 1'b1;
            if (fifo_rd_en) rd_ptr <= rd_ptr + 1'b1;
            case ({fifo_wr, fifo_rd_en})
                2'b10: fifo_cnt <= fifo_cnt + 1'b1;
                2'b01: fifo_cnt <= fifo_cnt - 1'b1;
                default: ;
            endcase
            if (m_fire || fifo_rd_en) begin
                rd_buf <= m_fire ? (appended >> send_bits) : appended;
                rd_bits <= m_fire ? appended_bits - send_bits : appended_bits;
            end
        end
    end

    assign m_tvalid = active && (rd_bits != 0) && ((rd_bits >= out_bits) || all_loaded);
    assign m_tlast = m_tvalid && all_loaded && (rd_bits <= out_bits);
    assign m_tdata = m_tvalid ?
        (rd_buf[DATA_W-1:0] & ({DATA_W{1'b1}} >> (DATA_W-send_bits))) : 0;
    assign m_tkeep = m_tvalid ? ({BYTE_N{1'b1}} >> (BYTE_N-send_bytes)) : 0;
    assign m_tid = curr_tid;

`ifndef SYNTHESIS
    // synthesis translate_off
    always @(posedge clk) begin
        if (rst_n && start && (r_in_cnt == 0 || r_out_cnt == 0 ||
            r_in_cnt > (DATA_W >> (data_type + 3'd2)) ||
            r_out_cnt > (DATA_W >> (data_type + 3'd2))))
            $error("DS reshape counts must be nonzero and fit one beat");
    end
    // synthesis translate_on
`endif
endmodule
