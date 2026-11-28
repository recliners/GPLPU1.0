// =============================================================================
// Module: ds_transpose_engine
// Function: 4-stage pipeline transpose with Ping-Pong SRAM buffers.
// Notes:
//   - Single outstanding instruction, no true overlap between different
//     instructions (Case5 TB currently assumes serial instructions).
//   - Two SRAM banks (ram_wrapper) used in ping-pong fashion.
//   - Read/write control kept simple and aligned with unit test behavior.
// =============================================================================

`timescale 1ns / 1ps

module ds_transpose_engine #(
    parameter DATA_W         = 128,
    parameter TRANSPOSE_SIZE = 32,
    parameter ADDR_W         = 5  // clog2(32)
)(
    input  wire                clk,
    input  wire                rst_n,

    // Instruction Inputs
    input  wire                inst_fire,
    input  wire [1:0]          data_type,
    input  wire [4:0]          t_dim0_cnt,
    input  wire [4:0]          t_dim1_cnt,

    // 指令接收能力：=1 表示本周期可接受新的 inst_fire
    output wire                inst_ready,

    // AXI Stream Slave (Input)
    input  wire [DATA_W-1:0]   s_tdata,
    input  wire                s_tvalid,
    output wire                s_tready,
    input  wire                s_tlast,
    input  wire [DATA_W/8-1:0] s_tkeep,   // 与 reshape 接口一致，本模块内部未使用
    input  wire [1:0]          s_tid,     // 源/目的 tid，首拍锁存后随输出带出

    // AXI Stream Master (Output)
    output wire [DATA_W-1:0]   m_tdata,
    output wire                m_tvalid,
    input  wire                m_tready,
    output wire                m_tlast,
    output wire [DATA_W/8-1:0] m_tkeep,   // 与 tdata 有效低位对齐；无稀疏字节时 tstrb 可与 tkeep 同源
    output wire [1:0]          m_tid,     // 与 s_tid 一致，供 egress 选路

    // 完成脉冲：每条 transpose 指令在最后一拍输出握手完成时产生 1 个周期的 done=1
    output reg                 done,
    // 完全空闲：无在飞指令、无残留输出 valid
    output wire                idle
);

    localparam BYTE_N = DATA_W / 8;

    // ========= 两在飞：bank 绑定上下文 =========
    // 每条指令独占一个 bank：写满后进入 FULL，随后被读 pipeline 消耗并在最后一拍输出握手后释放。
    localparam ST_EMPTY  = 2'b00;
    localparam ST_WR     = 2'b01;
    localparam ST_FULL   = 2'b10;
    localparam ST_RD     = 2'b11;

    reg [1:0] bank_state0, bank_state1;
    reg [1:0] bank_dtype0, bank_dtype1;
    reg [5:0] bank_dim00, bank_dim01;
    reg [5:0] bank_dim10, bank_dim11;
    reg [1:0] bank_tid0,  bank_tid1;
    reg [7:0] bank_seq0,  bank_seq1;   // 用于选择“最早写满”的 bank 优先读

    reg [7:0] seq_alloc;

    reg        wr_active;
    reg [1:0]  wr_dtype;
    reg [5:0]  wr_dim0, wr_dim1;
    reg [1:0]  wr_tid;

    reg        rd_active;
    reg        rd_pactive;

    // Read-bank selection (based on earliest FULL seq)
    wire rd_sel1     = (bank_state1 == ST_FULL) && !(bank_state0 == ST_FULL && (bank_seq0 <= bank_seq1));
    wire rd_sel_next = rd_sel1; // 1 优先条件已在 rd_sel1 中编码；否则选 0
    wire rd_start    = (!rd_pactive && !rd_active && ((bank_state0 == ST_FULL) || (bank_state1 == ST_FULL)));

    wire m_handshake = m_tvalid && m_tready;

    assign inst_ready = ((bank_state0 == ST_EMPTY) || (bank_state1 == ST_EMPTY)) && bank_state0 != ST_WR && bank_state1 != ST_WR;
    reg inst_fire_d1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) inst_fire_d1 <= 1'b0;
        else inst_fire_d1 <= inst_fire;
    end
    // 对 inst_fire 做边沿化，避免 TB/上游在时序上“同拍置1、下一拍置0”导致的竞态重复接收
    wire   inst_accept = inst_fire && !inst_fire_d1 && inst_ready;

    // ---- Instruction Latch ----
    reg [1:0] p1_r_dtype;
    reg [5:0] p1_dim0;
    reg [5:0] p1_dim1;
    reg [1:0] p1_curr_tid;
    
    // Element width logic
    reg [5:0] elem_w;
    always @(*) begin
        case (p1_r_dtype)
            2'b00:   elem_w = 6'd4;
            2'b01:   elem_w = 6'd8;
            2'b10:   elem_w = 6'd16;
            default: elem_w = 6'd32;
        endcase
    end

    // ---- SRAM 4 control signals: 写切换 写使能 读切换 读使能 ----
    // 约定:
    //  - bank写满 → 马上写切换、关闭写使能; 判定另一bank是否读空, 若读空则开读使能, 否则保持读使能关.
    //  - bank读空 → 马上读切换、关闭读使能; 判定另一bank是否写满, 若写满则开写使能, 否则保持写使能关.
    reg  wr_sw = 1'b0;   // 1.写bank选择: 0=写bank0, 1=写bank1
    wire wr_en_sram;     // 2.写使能: 本拍对当前写bank写; 关直到当前写bank读空(可写)
    reg  rd_sw = 1'b1;   // 3.读bank选择: 0=读bank0, 1=读bank1
    wire rd_en_sram;     // 4.读使能: 本拍对当前读bank读; 关直到当前读bank写满(可读)

    reg [ADDR_W-1:0] wr_row;
    reg bank_filled;
    wire rd_bank_done;

    // 写使能：必须存在正在写的指令上下文，且写入目标 bank 仍处于 WR 状态
    wire wr_bank_ok = wr_sw ? (bank_state1 == ST_WR) : (bank_state0 == ST_WR);
    assign s_tready = wr_active && wr_bank_ok;
    assign wr_en_sram = s_tvalid && s_tready;

    // 写路径: 写满则 写切换 翻转
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_row <= 0; bank_filled <= 0;
        end else if (inst_accept) begin
            wr_row <= 0; bank_filled <= 0;
        end else if (wr_en_sram) begin
            if (wr_row == wr_dim1[ADDR_W-1:0] - 1) begin
                wr_row <= 0;
                bank_filled <= 1;
            end else begin
                wr_row <= wr_row + 1;
                bank_filled <= 0;
            end
        end else begin
            bank_filled <= 0;
        end
    end

    // bank 状态：写满转 FULL；读空转 EMPTY；读选择由“最早写满 seq”决定
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bank_state0 <= ST_EMPTY;
            bank_state1 <= ST_EMPTY;
            bank_seq0   <= 8'h00;
            bank_seq1   <= 8'h00;
            seq_alloc   <= 8'h00;
            wr_active   <= 1'b0;
            wr_dtype    <= 2'b0;
            wr_dim0     <= 6'd0;
            wr_dim1     <= 6'd0;
            wr_tid      <= 2'b0;

            rd_active   <= 1'b0;
            rd_sw       <= 1'b0;
            rd_pactive  <= 1'b0;
            p1_r_dtype  <= 2'b00;
            p1_dim0     <= 6'd0;
            p1_dim1     <= 6'd0;
            p1_curr_tid <= 2'b00;
        end else begin
            // 接收新指令：分配 EMPTY bank 进入 WR，并锁存该 bank 的上下文
            if (inst_accept) begin
                // 选择 EMPTY bank：优先 0 再 1（无所谓）
                if (bank_state0 == ST_EMPTY) begin
                    wr_sw     <= 1'b0;
                    bank_state0 <= ST_WR;
                    bank_dtype0 <= data_type;
                    bank_dim00  <= t_dim0_cnt + 6'd1;
                    bank_dim10  <= t_dim1_cnt + 6'd1;
                    bank_tid0   <= s_tid;
                    bank_seq0   <= seq_alloc;
                end else begin
                    wr_sw     <= 1'b1;
                    bank_state1 <= ST_WR;
                    bank_dtype1 <= data_type;
                    bank_dim01  <= t_dim0_cnt + 6'd1;
                    bank_dim11  <= t_dim1_cnt + 6'd1;
                    bank_tid1   <= s_tid;
                    bank_seq1   <= seq_alloc;
                end
                seq_alloc <= seq_alloc + 1'b1;

                wr_active <= 1'b1;
                wr_dtype  <= data_type;
                wr_dim0   <= t_dim0_cnt + 6'd1;
                wr_dim1   <= t_dim1_cnt + 6'd1;
                wr_tid    <= s_tid;
            end
            // 写满：当前 WR bank -> FULL，停止 wr_active（该指令输入结束应在此附近发生）
            if (bank_filled) begin
                if (!wr_sw) bank_state0 <= ST_FULL;
                else        bank_state1 <= ST_FULL;
                wr_active <= 1'b0;
            end
            // 指令完成：以“最后一拍输出握手”为准释放 RD bank（rd_bank_done 与之存在流水线延迟，不能同拍绑定）
            if (rd_active && m_handshake && m_tlast) begin
                if (!rd_sw) bank_state0 <= ST_EMPTY;
                else        bank_state1 <= ST_EMPTY;
                rd_active <= 1'b0;
                rd_pactive <= 1'b0;
            end

            // 选择 seq 更小（更早写满）的 bank 进入 RD
            if (rd_start) begin
                rd_sw     <= rd_sel_next;
                rd_active <= 1'b1;
                rd_pactive<= 1'b1;
                if (!rd_sel_next) begin
                    bank_state0 <= ST_RD;
                    p1_r_dtype  <= bank_dtype0;
                    p1_dim0     <= bank_dim00;
                    p1_dim1     <= bank_dim10;
                    p1_curr_tid <= bank_tid0;
                end else begin
                    bank_state1 <= ST_RD;
                    p1_r_dtype  <= bank_dtype1;
                    p1_dim0     <= bank_dim01;
                    p1_dim1     <= bank_dim11;
                    p1_curr_tid <= bank_tid1;
                end
            end
        end
    end

    // 读使能：存在 rd_active，且当前 RD bank 处于 RD 状态，且未被 p3 backpressure stall

    // ---- Read Pipeline ----
    reg [ADDR_W-1:0] rd_col = 0, scan_row = 0;
    wire p3_stall;
    // 读侧在“最后一次 SRAM 读”后需要继续 drain pipeline 直到最后一拍输出握手完成。
    // 如果不显式停掉后续读，会在 drain 期间继续发起 rd_en_sram，导致 p2_vld 残留并可能让 m_vld_r 多拉高一拍。
    reg rd_fetch_done = 1'b0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rd_fetch_done <= 1'b0;
        else if (rd_start) rd_fetch_done <= 1'b0;
        else if (rd_bank_done) rd_fetch_done <= 1'b1;
    end

    assign rd_en_sram = rd_pactive && !rd_fetch_done && !p3_stall;

    assign rd_bank_done = rd_en_sram && (scan_row == p1_dim1[ADDR_W-1:0] - 1) && (rd_col == p1_dim0[ADDR_W-1:0] - 1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_col <= 0; scan_row <= 0;
        end else if (rd_start) begin
            rd_col <= 0;
            scan_row <= 0;
        end else if (rd_en_sram) begin
            if (scan_row == p1_dim1[ADDR_W-1:0] - 1) begin
                scan_row <= 0;
                rd_col   <= (rd_col == p1_dim0[ADDR_W-1:0] - 1) ? 0 : rd_col + 1;
            end else scan_row <= scan_row + 1;
        end
    end

    // ---- SRAM: two ram_wrapper instances, driven by 4 control signals ----
    wire wr_bank0 = (wr_sw == 1'b0) && wr_en_sram;
    wire wr_bank1 = (wr_sw == 1'b1) && wr_en_sram;
    wire rd_bank0 = (rd_sw == 1'b0) && rd_en_sram;
    wire rd_bank1 = (rd_sw == 1'b1) && rd_en_sram;

    reg  [ADDR_W-1:0] addr0, addr1;
    reg               cen0, wen0;
    reg               cen1, wen1;
    wire [DATA_W-1:0] q0, q1;
    wire [DATA_W-1:0] d0  = s_tdata;
    wire [DATA_W-1:0] d1  = s_tdata;
    wire [DATA_W-1:0] bwen0, bwen1;
    wire [DATA_W-1:0] full_mask = {DATA_W{1'b1}};
    assign bwen0 = full_mask;
    assign bwen1 = full_mask;

    always @(*) begin
        if (wr_bank0)       begin addr0 = wr_row;   cen0 = 1'b1; wen0 = 1'b1; end
        else if (rd_bank0)  begin addr0 = scan_row; cen0 = 1'b1; wen0 = 1'b0; end
        else                begin addr0 = {ADDR_W{1'b0}}; cen0 = 1'b0; wen0 = 1'b0; end

        if (wr_bank1)       begin addr1 = wr_row;   cen1 = 1'b1; wen1 = 1'b1; end
        else if (rd_bank1)  begin addr1 = scan_row; cen1 = 1'b1; wen1 = 1'b0; end
        else                begin addr1 = {ADDR_W{1'b0}}; cen1 = 1'b0; wen1 = 1'b0; end
    end

    ram_wrapper #(.ADDR_WIDTH(ADDR_W), .DATA_WIDTH(DATA_W), .WR_WIDTH(DATA_W)) u_sram_bank0 (
        .q(q0), .addr(addr0), .clk(clk), .d(d0), .cen(cen0), .oen(1'b0), .bwen(bwen0), .wen(wen0)
    );
    ram_wrapper #(.ADDR_WIDTH(ADDR_W), .DATA_WIDTH(DATA_W), .WR_WIDTH(DATA_W)) u_sram_bank1 (
        .q(q1), .addr(addr1), .clk(clk), .d(d1), .cen(cen1), .oen(1'b0), .bwen(bwen1), .wen(wen1)
    );

    reg [DATA_W-1:0] p1_rdata;
    reg [ADDR_W-1:0] p1_col, p1_scan;
    reg p1_vld, p1_last_r, p1_last_c;
    wire [DATA_W-1:0] sram_rd_data = rd_sw ? q1 : q0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p1_vld <= 0; p1_col <= 0; p1_scan <= 0; p1_last_r <= 0; p1_last_c <= 0; p1_rdata <= {DATA_W{1'b0}};
        end else if (rd_start) begin
            p1_vld <= 0;
            p1_col <= 0;
            p1_scan <= 0;
            p1_last_r <= 0;
            p1_last_c <= 0;
        end else if (!p3_stall) begin
            p1_vld    <= rd_en_sram;
            p1_col    <= rd_col;
            p1_scan   <= scan_row;
            p1_last_r <= (scan_row == p1_dim1[ADDR_W-1:0] - 1);
            p1_last_c <= (rd_col == p1_dim0[ADDR_W-1:0] - 1);
            p1_rdata  <= rd_en_sram ? sram_rd_data : p1_rdata;
        end
    end

    // P2: Element Extraction (Barrel Shifter style)
    reg [31:0] p2_elem;
    reg [ADDR_W-1:0] p2_scan;
    reg p2_vld, p2_last_r, p2_last_c;
    wire [8:0] p1_offset = p1_col * elem_w;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p2_vld <= 0; p2_elem <= 0; p2_scan <= 0; p2_last_r <= 0; p2_last_c <= 0;
        end else if (rd_start) begin
            p2_vld <= 0;
            p2_elem <= 0;
            p2_scan <= 0;
            p2_last_r <= 0;
            p2_last_c <= 0;
        end else if (!p3_stall) begin
            p2_vld    <= p1_vld;
            p2_elem   <= (p1_rdata >> p1_offset); // Lower 32 bits relevant
            p2_scan   <= p1_scan;
            p2_last_r <= p1_last_r;
            p2_last_c <= p1_last_c;
        end
    end

    // P3: Row Assembly & Output
    reg [DATA_W-1:0] assemble_reg;
    reg m_vld_r, m_last_r;
    wire [8:0] p2_offset = p2_scan * elem_w;
    
    // Mask for element width
    reg [31:0] elem_mask;
    always @(*) begin
        case (elem_w)
            6'd4:  elem_mask = 32'h0000000F;
            6'd8:  elem_mask = 32'h000000FF;
            6'd16: elem_mask = 32'h0000FFFF;
            default: elem_mask = 32'hFFFFFFFF;
        endcase
    end

    // When handshake and p2_vld same cycle: if p2 is first elem of next column (p2_scan==0), start with it; else clear.
    // 注意: 这里需要 DATA_W 位宽来容纳整拍数据.
    wire [DATA_W-1:0] p2_elem_shifted = ({{(DATA_W-32){1'b0}}, p2_elem & elem_mask} << p2_offset);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            assemble_reg <= 0; m_vld_r <= 0; m_last_r <= 0;
        end else begin
            if (rd_start) begin
                assemble_reg <= 0;
                m_vld_r <= 0;
                m_last_r <= 0;
            end else begin
                if (m_tvalid && m_tready) m_vld_r <= 0;
                if (p2_vld) begin
                    if (m_tvalid && m_tready && (p2_scan == 0))
                        assemble_reg <= p2_elem_shifted;  // first elem of next column
                    else if (!(m_tvalid && m_tready))
                        assemble_reg <= assemble_reg | p2_elem_shifted;
                    if (p2_last_r) begin
                        m_vld_r  <= 1;
                        m_last_r <= p2_last_c;
                    end
                end
                if (m_tvalid && m_tready && !(p2_vld && (p2_scan == 0)))
                    assemble_reg <= 0;
            end
        end
    end

    // 输出拍沿 scan_row 拼 dim1 个元素 → 有效位 = dim1 * elem_w（不超过总线）
    wire [10:0]         trp_row_bits = p1_dim1 * elem_w;
    wire [15:0]         trp_need_bus = (trp_row_bits > DATA_W) ? DATA_W : trp_row_bits;
    wire [DATA_W-1:0]   trp_datamask =
        (trp_need_bus >= DATA_W) ? {DATA_W{1'b1}}
                                 : ({DATA_W{1'b1}} >> (DATA_W - trp_need_bus));
    wire [4:0]          trp_byte_cnt = (trp_need_bus + 16'd7) >> 3;
    wire [BYTE_N-1:0]   trp_tkeep_val =
        (trp_byte_cnt == 5'd0) ? {BYTE_N{1'b0}}
        : ((trp_byte_cnt >= BYTE_N) ? {BYTE_N{1'b1}}
           : ({BYTE_N{1'b1}} >> (BYTE_N - trp_byte_cnt)));

    assign m_tdata  = m_vld_r ? (assemble_reg & trp_datamask) : {DATA_W{1'b0}};
    assign m_tvalid = m_vld_r;
    assign m_tlast  = m_vld_r && m_last_r;
    assign m_tkeep  = m_vld_r ? trp_tkeep_val : {BYTE_N{1'b0}};
    assign m_tid    = p1_curr_tid;
    assign p3_stall = m_vld_r && !m_tready;

    // done 脉冲：当前读 bank 的最后一拍输出握手完成
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) done <= 1'b0;
        else done <= (rd_active && m_handshake && m_tlast);
    end

    // idle：两 bank 都空且无输出残留 valid
    assign idle = (bank_state0 == ST_EMPTY) && (bank_state1 == ST_EMPTY) && !rd_pactive && !m_vld_r && !wr_active;

endmodule

