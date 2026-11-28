// =============================================================================
// Module: ds_reshape_engine
// 三级流水：Input Compactor (按 r_in_cnt 压实) -> Linear FIFO -> Output Formatter (按 r_out_cnt 截取 + TLAST)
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

    localparam MIN_ELEM_W = 4;
    localparam MAX_ELEMS  = DATA_W / MIN_ELEM_W;
    localparam BYTE_N     = DATA_W / 8;

    // ---- instruction latch ----
    reg               active;
    reg [7:0]         curr_r_in, curr_r_out;
    reg [5:0]         curr_elem_w;
    reg [15:0]        wr_beat_cnt;
    reg [15:0]        rd_total_beats;
    reg               curr_in_done;
    reg               beats_calc_pending;
    reg [23:0]        beats_calc_num;
    reg [7:0]         beats_calc_den;
    reg [7:0]         beats_calc_rem;
    reg [4:0]         beats_calc_iter;
    reg [FIFO_AW:0]   wr_word_cnt;  // 本指令已写入 FIFO 的字数，用于 pop 时释放
    reg [1:0]         curr_tid;     // 本指令对应 stream 的 tid，首拍 s_handshake 锁存
    reg [29:0]        latched_total_bits; // TLAST 后 beats_calc：总有效位数 = 元素总数 * elem_w

    wire inst_accept = inst_fire && !active;

    wire                     s_handshake = s_tvalid && s_tready;
    wire                     m_handshake = m_tvalid && m_tready;

    reg [FIFO_AW-1:0]        wr_ptr;
    reg [FIFO_AW:0]          fifo_cnt;
    wire                     fifo_full = (fifo_cnt == (1 << FIFO_AW));
    wire                     fifo_wr;  // assign 在 compactor 段

    // Output policy for synthesis QoR:
    // - Only start outputting AFTER input is fully received (curr_in_done=1).
    //   This removes the need for continuous per-cycle division-based estimation and
    //   reduces control/data-path complexity for timing/area.
    wire [15:0]              max_output_beats = rd_total_beats;
    wire                     more_beats_to_send;

    // Bit-exact unsigned 24/8 restoring divider, one quotient bit per cycle.
    // Reuses beats_calc_num as the dividend shift register and final quotient.
    wire [8:0] beats_calc_shift = {beats_calc_rem, beats_calc_num[23]};
    wire [8:0] beats_calc_trial = beats_calc_shift - {1'b0, beats_calc_den};
    wire       beats_calc_qbit = ~beats_calc_trial[8];
    wire [7:0] beats_calc_rem_next =
        beats_calc_qbit ? beats_calc_trial[7:0] : beats_calc_shift[7:0];
    wire [23:0] beats_calc_num_next =
        {beats_calc_num[22:0], beats_calc_qbit};


    // 指令结束：最后一拍输出握手时清 active；输出阶段必须在 curr_in_done 后才会开始
    wire                     pop_cmd            = active && curr_in_done && !more_beats_to_send && m_handshake;
    wire [FIFO_AW:0]         pop_num = pop_cmd ? wr_word_cnt : {(FIFO_AW+1){1'b0}};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active   <= 1'b0;
            curr_tid <= 2'b0;
            wr_beat_cnt <= 16'd0;
            rd_total_beats <= 16'd0;
            curr_r_in <= 8'd0;
            curr_r_out <= 8'd0;
            curr_elem_w <= 6'd0;
            curr_in_done  <= 1'b0;
            beats_calc_pending <= 1'b0;
            beats_calc_num <= 24'd0;
            beats_calc_den <= 8'd0;
            beats_calc_rem <= 8'd0;
            beats_calc_iter <= 5'd0;
            wr_word_cnt   <= {(FIFO_AW+1){1'b0}};
            latched_total_bits <= 30'd0;
        end else begin
            if (pop_cmd) begin
                active      <= 1'b0;
                curr_in_done <= 1'b0;
                beats_calc_pending <= 1'b0;
                beats_calc_rem <= 8'd0;
                beats_calc_iter <= 5'd0;
            end
            if (inst_accept) begin
                active    <= 1'b1;
                curr_in_done <= 1'b0;
                beats_calc_pending <= 1'b0;
                beats_calc_rem <= 8'd0;
                beats_calc_iter <= 5'd0;
                curr_r_in <= r_in_cnt;
                curr_r_out <= r_out_cnt;
                case (data_type)
                    2'b00:   curr_elem_w <= 6'd4;
                    2'b01:   curr_elem_w <= 6'd8;
                    2'b10:   curr_elem_w <= 6'd16;
                    default: curr_elem_w <= 6'd32;
                endcase
                wr_beat_cnt <= 16'd0;
                wr_word_cnt <= {(FIFO_AW+1){1'b0}};
            end
            if (s_handshake && !curr_in_done) begin
                if (wr_beat_cnt == 16'd0) curr_tid <= s_tid;  // 首拍锁存 tid，供输出路由
                wr_beat_cnt <= wr_beat_cnt + 1'b1;
                if (s_tlast) begin
                    // Capture numerator/denominator on TLAST, then run the
                    // bit-exact 24-cycle restoring divider before output.
                    beats_calc_num <= (wr_beat_cnt + 16'd1) * curr_r_in;
                    beats_calc_den <= curr_r_out;
                    beats_calc_rem <= 8'd0;
                    beats_calc_iter <= 5'd24;
                    beats_calc_pending <= 1'b1;
                end
            end
            if (beats_calc_pending) begin
                if (beats_calc_iter == 5'd24)
                    latched_total_bits <= beats_calc_num * curr_elem_w;

                if (beats_calc_den == 8'd0) begin
                    rd_total_beats <= 16'd0;
                    curr_in_done <= 1'b1;
                    beats_calc_pending <= 1'b0;
                    beats_calc_iter <= 5'd0;
                end else begin
                    beats_calc_num <= beats_calc_num_next;
                    beats_calc_rem <= beats_calc_rem_next;
                    if (beats_calc_iter == 5'd1) begin
                        rd_total_beats <= beats_calc_num_next[15:0];
                        curr_in_done <= 1'b1;
                        beats_calc_pending <= 1'b0;
                        beats_calc_iter <= 5'd0;
                    end else begin
                        beats_calc_iter <= beats_calc_iter - 1'b1;
                    end
                end
            end
            if (fifo_wr)
                wr_word_cnt <= wr_word_cnt + 1'b1;
        end
    end

    // ========== Input Compactor ==========
    // 数据路径：AXI-Stream 有效数据 → 按 r_in_cnt×elem_w 计算有效位 → 直接写入 wr_acc LSB，满 128b 写 FIFO
    // 假设每拍 AXI 有效位数不超过 DATA_W（由总线位宽保证），wr_acc 容量为 2×DATA_W，不会溢出
    reg  [2*DATA_W-1:0] wr_acc;      
    reg  [8:0]          wr_bits;     
    wire [8:0]          wr_elem_bits = curr_r_in * curr_elem_w;
    wire [DATA_W-1:0]   s_tdata_masked =
        (wr_elem_bits == 9'd0)
            ? {DATA_W{1'b0}}
            : (s_tdata & ({DATA_W{1'b1}} >> (DATA_W - wr_elem_bits)));

    
    wire [8:0]          wr_bits_new = wr_bits + (s_handshake ? wr_elem_bits : 9'd0);
    wire                wr_has_word = wr_bits_new >= DATA_W;
    wire [8:0]          wr_bits_remain = wr_has_word ? (wr_bits_new - DATA_W) : wr_bits_new;
    wire [2*DATA_W-1:0] wr_acc_new =
        s_handshake
            ? (wr_acc | ({{(2*DATA_W-DATA_W){1'b0}}, s_tdata_masked} << wr_bits))
            : wr_acc;
    wire [2*DATA_W-1:0] wr_acc_next   = wr_has_word ? (wr_acc_new >> DATA_W) : wr_acc_new;


    wire [DATA_W-1:0]   compactor_wr_data = wr_acc_new[DATA_W-1:0];
    wire               compactor_wr_this_cycle = (s_handshake && wr_has_word) || (curr_in_done && (wr_bits != 9'd0));
    assign             fifo_wr                 = compactor_wr_this_cycle && !fifo_full;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_acc  <= {(2*DATA_W){1'b0}};
            wr_bits <= 9'd0;
        end else begin
            if (s_handshake) begin
                wr_acc  <= wr_acc_next;
                wr_bits <= wr_bits_remain;
            end
            else if (curr_in_done && (wr_bits != 9'd0)) begin
            wr_acc  <= {(2*DATA_W){1'b0}};
            wr_bits <= 9'd0;
            end
            else if (pop_cmd) begin
                wr_acc  <= {(2*DATA_W){1'b0}};
                wr_bits <= 9'd0;
            end
        end
    end

    assign s_tready = active && !curr_in_done && !beats_calc_pending;

   // ------------------ FIFO Write ------------------
    // rd_ptr used by split/single FIFO read mux; must be declared before generate (DC/Presto).
    reg [FIFO_AW-1:0] rd_ptr;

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
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) wr_ptr <= {FIFO_AW{1'b0}};
        else if (pop_cmd) wr_ptr <= {FIFO_AW{1'b0}};
        else if (fifo_wr) wr_ptr <= wr_ptr + 1'b1;
    end

    // ------------------ FIFO Read ------------------
    wire fifo_empty = (fifo_cnt == {(FIFO_AW+1){1'b0}});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) fifo_cnt <= {(FIFO_AW+1){1'b0}};
        else fifo_cnt <= fifo_cnt + (fifo_wr ? 1'b1 : {(FIFO_AW+1){1'b0}}) - pop_num;
    end

    // ========== Output Formatter ==========
    // 始终维护 2*DATA_W 的 rd_buf；FIFO 当拍读出有效数据，需要时同拍合并到 rd_buf 并可选同拍输出，无需 refill_pending。
    reg [2*DATA_W-1:0]  rd_buf;
    reg [8:0]           rd_bits;   // rd_buf 当前有效位数

    reg [15:0]          out_beat_cnt;

    // 每拍“逻辑上”想送的位数；本拍实际送出 need_bits = min(剩余位数, out_bits_per_beat)，与 tdata/tkeep 一致
    wire [15:0]         out_bits_per_beat = curr_r_out * curr_elem_w;
    wire [31:0]         bits_done_pre     = out_beat_cnt * out_bits_per_beat;
    wire [31:0]         bits_left =
        (latched_total_bits > bits_done_pre) ? (latched_total_bits - bits_done_pre) : 32'd0;
    wire [15:0]         need_bits =
        (bits_left >= out_bits_per_beat) ? out_bits_per_beat : bits_left[15:0];
    wire [15:0]         need_on_bus = (need_bits > DATA_W) ? DATA_W : need_bits;
    wire [15:0]         rd_bits_u    = {7'd0, rd_bits};

    wire                can_output_beat = (need_bits != 16'd0) && (rd_bits_u >= need_bits);
    assign              more_beats_to_send = (out_beat_cnt < (max_output_beats - 1'b1));

    wire                fifo_rd_en = (curr_in_done && active && (out_beat_cnt < max_output_beats)) && !can_output_beat && !fifo_empty;
    wire [DATA_W-1:0]   fifo_rd_data = fifo_rd_en ? fifo_mem_rd_word : {DATA_W{1'b0}};
    wire [8:0]          fifo_rd_cnt = fifo_rd_en ? DATA_W : 0;
    wire [2*DATA_W-1:0] rd_buf_after_refill = rd_buf | ({{DATA_W{1'b0}}, fifo_rd_data} << rd_bits);
    wire [8:0]          rd_bits_after_refill = rd_bits + fifo_rd_cnt;

    wire [DATA_W-1:0]   out_word_raw = rd_buf[DATA_W-1:0];
    wire [DATA_W-1:0]   out_word =
        (need_on_bus >= DATA_W) ? out_word_raw
                                : (out_word_raw & ({DATA_W{1'b1}} >> (DATA_W - need_on_bus)));
    wire [4:0]          out_byte_cnt = (need_on_bus + 16'd7) >> 3;
    wire [BYTE_N-1:0]   m_tkeep_val  =
        (out_byte_cnt == 5'd0) ? {BYTE_N{1'b0}}
        : ((out_byte_cnt >= BYTE_N) ? {BYTE_N{1'b1}}
           : ({BYTE_N{1'b1}} >> (BYTE_N - out_byte_cnt)));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_ptr       <= {FIFO_AW{1'b0}};
            rd_buf       <= {(2*DATA_W){1'b0}};
            rd_bits      <= 9'd0;
            out_beat_cnt <= 16'd0;
        end else begin
            if (pop_cmd || inst_accept) begin
                out_beat_cnt <= 16'd0;
                rd_buf  <= {(2*DATA_W){1'b0}};
                rd_bits <= 9'd0;
                rd_ptr   <= {FIFO_AW{1'b0}};
            end else if (m_handshake) begin
                rd_buf   <= rd_buf_after_refill >> need_bits;
                rd_bits  <= rd_bits_after_refill - need_bits[8:0];
                out_beat_cnt <= out_beat_cnt + 1'b1;
            end else if (fifo_rd_en) begin
                rd_buf   <= rd_buf_after_refill;
                rd_bits  <= rd_bits_after_refill;
            end
            if (fifo_rd_en)
                rd_ptr <= rd_ptr + 1'b1;
        end
    end

    // tdata/tkeep 仅在 tvalid 周期表征本拍；无稀疏数据字节时 tstrb 可与 tkeep 同源（见 data_shuffle）
    assign  m_tdata  = m_tvalid ? out_word : {DATA_W{1'b0}};
    assign  m_tkeep  = m_tvalid ? m_tkeep_val : {BYTE_N{1'b0}};
    assign  m_tid    = curr_tid;
    // Only assert output valid after input phase completes
    assign  m_tvalid = curr_in_done && can_output_beat;
    assign  m_tlast  = curr_in_done && !more_beats_to_send;
    assign  done     = !active;

endmodule
