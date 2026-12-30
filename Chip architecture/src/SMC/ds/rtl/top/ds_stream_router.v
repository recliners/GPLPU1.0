// =============================================================================
// Module: ds_stream_router
// Function: Routes AXI Stream data between STB/LDB and DS Engines based on tid.
// =============================================================================

`timescale 1ns / 1ps

module ds_stream_router #(
    parameter DATA_W             = 128
)(
    input  wire                clk,
    input  wire                rst_n,

    // ---- Ingress from STB (Slave Port) ----
    input  wire [DATA_W-1:0]   stb_in_tdata,
    input  wire                stb_in_tvalid,
    output wire                stb_in_tready,
    input  wire [1:0]          stb_in_tid,
    input  wire                stb_in_tlast,
    input  wire [DATA_W/8-1:0] stb_in_tkeep,
    input  wire [DATA_W/8-1:0] stb_in_tstrb,

    // ---- Ingress from LDB (Slave Port) ----
    input  wire [DATA_W-1:0]   ldb_in_tdata,
    input  wire                ldb_in_tvalid,
    output wire                ldb_in_tready,
    input  wire [1:0]          ldb_in_tid,
    input  wire                ldb_in_tlast,
    input  wire [DATA_W/8-1:0] ldb_in_tkeep,
    input  wire [DATA_W/8-1:0] ldb_in_tstrb,

    // ---- Egress to LDB (Master Port) ----
    output wire [DATA_W-1:0]   ldb_out_tdata,
    output wire                ldb_out_tvalid,
    input  wire                ldb_out_tready,
    output wire [1:0]          ldb_out_tid,
    output wire                ldb_out_tlast,
    output wire [DATA_W/8-1:0] ldb_out_tkeep,
    output wire [DATA_W/8-1:0] ldb_out_tstrb,

    // ---- Egress to STB (Master Port) ----
    output wire [DATA_W-1:0]   stb_out_tdata,
    output wire                stb_out_tvalid,
    input  wire                stb_out_tready,
    output wire [1:0]          stb_out_tid,
    output wire                stb_out_tlast,
    output wire [DATA_W/8-1:0] stb_out_tkeep,
    output wire [DATA_W/8-1:0] stb_out_tstrb,

    // ---- To DS Engines (Master Port towards Engine) ----
    output wire [DATA_W-1:0]   eng_s_tdata,
    output wire                eng_s_tvalid,
    input  wire                eng_s_tready,
    output wire                eng_s_tlast,
    output wire [DATA_W/8-1:0] eng_s_tkeep,
    output wire [1:0]          eng_s_tid,     

    // ---- From DS Engines (Slave Port from Engine) ----
    input  wire [DATA_W-1:0]   eng_m_tdata,
    input  wire                eng_m_tvalid,
    output wire                eng_m_tready,
    input  wire                eng_m_tlast,
    input  wire [DATA_W/8-1:0] eng_m_tkeep,
    input  wire [1:0]          eng_m_tid     
);


    // Hold the selected input through stalls, bubbles and the last beat.
    wire stb_req = stb_in_tvalid && stb_in_tid[0];
    wire ldb_req = ldb_in_tvalid && ldb_in_tid[0];
    reg in_locked, in_ldb, prefer_ldb;
    wire select_ldb = in_locked ? in_ldb : (ldb_req && (!stb_req || prefer_ldb));
    wire eng_from_stb = stb_req && !select_ldb;
    wire eng_from_ldb = ldb_req && select_ldb;
    assign eng_s_tvalid = eng_from_stb || eng_from_ldb;
    assign eng_s_tdata = select_ldb ? ldb_in_tdata : stb_in_tdata;
    assign eng_s_tlast = select_ldb ? ldb_in_tlast : stb_in_tlast;
    assign eng_s_tkeep = select_ldb ? (ldb_in_tkeep & ldb_in_tstrb) :
                                     (stb_in_tkeep & stb_in_tstrb);
    assign eng_s_tid = select_ldb ? ldb_in_tid : stb_in_tid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_locked <= 0;
            in_ldb <= 0;
            prefer_ldb <= 0;
        end else if (eng_s_tvalid) begin
            in_locked <= !(eng_s_tready && eng_s_tlast);
            in_ldb <= select_ldb;
            if (eng_s_tready && eng_s_tlast) prefer_ldb <= !select_ldb;
        end
    end

    // ---- Pipe 路径：输入先进入 1 级 ingress buffer，再进入 1 级 pipe 输出寄存器 ----
    // 这样可保持“直通打一拍”的时序，并在接收端 backpressure 时不丢中间拍。
    reg         stb_pipe_buf_vld_r, stb_pipe_buf_last_r;
    reg [DATA_W-1:0] stb_pipe_buf_data_r;
    reg [DATA_W/8-1:0] stb_pipe_buf_keep_r;
    reg [DATA_W/8-1:0] stb_pipe_buf_strb_r;
    reg [1:0]   stb_pipe_buf_tid_r;
    reg         ldb_pipe_buf_vld_r, ldb_pipe_buf_last_r;
    reg [DATA_W-1:0] ldb_pipe_buf_data_r;
    reg [DATA_W/8-1:0] ldb_pipe_buf_keep_r;
    reg [DATA_W/8-1:0] ldb_pipe_buf_strb_r;
    reg [1:0]   ldb_pipe_buf_tid_r;

    reg         pipe_ldb_vld_r, pipe_ldb_last_r;
    reg [DATA_W-1:0] pipe_ldb_data_r;
    reg [DATA_W/8-1:0] pipe_ldb_keep_r;
    reg [DATA_W/8-1:0] pipe_ldb_strb_r;
    reg [1:0]   pipe_ldb_tid_r;
    reg         pipe_stb_vld_r, pipe_stb_last_r;
    reg [DATA_W-1:0] pipe_stb_data_r;
    reg [DATA_W/8-1:0] pipe_stb_keep_r;
    reg [DATA_W/8-1:0] pipe_stb_strb_r;
    reg [1:0]   pipe_stb_tid_r;

    // Each destination has one arbiter. A bypass beat leaves its input
    // buffer only when the corresponding output register captures it.
    wire capture_ldb_from_stb, capture_ldb_from_ldb, eng_to_ldb;
    wire capture_stb_from_stb, capture_stb_from_ldb, eng_to_stb;
    ds_output_arbiter to_ldb (
        .clk(clk), .rst_n(rst_n),
        .stb_req(stb_pipe_buf_vld_r && !stb_pipe_buf_tid_r[1]),
        .ldb_req(ldb_pipe_buf_vld_r && !ldb_pipe_buf_tid_r[1]),
        .eng_req(eng_m_tvalid && !eng_m_tid[1]),
        .stb_last(stb_pipe_buf_last_r), .ldb_last(ldb_pipe_buf_last_r),
        .eng_last(eng_m_tlast), .pipe_valid(pipe_ldb_vld_r), .ready(ldb_out_tready),
        .take_stb(capture_ldb_from_stb), .take_ldb(capture_ldb_from_ldb),
        .show_engine(eng_to_ldb)
    );
    ds_output_arbiter to_stb (
        .clk(clk), .rst_n(rst_n),
        .stb_req(stb_pipe_buf_vld_r && stb_pipe_buf_tid_r[1]),
        .ldb_req(ldb_pipe_buf_vld_r && ldb_pipe_buf_tid_r[1]),
        .eng_req(eng_m_tvalid && eng_m_tid[1]),
        .stb_last(stb_pipe_buf_last_r), .ldb_last(ldb_pipe_buf_last_r),
        .eng_last(eng_m_tlast), .pipe_valid(pipe_stb_vld_r), .ready(stb_out_tready),
        .take_stb(capture_stb_from_stb), .take_ldb(capture_stb_from_ldb),
        .show_engine(eng_to_stb)
    );
    wire stb_buf_pop = capture_ldb_from_stb || capture_stb_from_stb;
    wire ldb_buf_pop = capture_ldb_from_ldb || capture_stb_from_ldb;
    assign stb_in_tready = stb_in_tid[0] ? (eng_from_stb && eng_s_tready) :
                                            (!stb_pipe_buf_vld_r || stb_buf_pop);
    assign ldb_in_tready = ldb_in_tid[0] ? (eng_from_ldb && eng_s_tready) :
                                            (!ldb_pipe_buf_vld_r || ldb_buf_pop);
    wire stb_pipe_in_hs = stb_in_tvalid && stb_in_tready && !stb_in_tid[0];
    wire ldb_pipe_in_hs = ldb_in_tvalid && ldb_in_tready && !ldb_in_tid[0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            stb_pipe_buf_vld_r <= 0; stb_pipe_buf_last_r <= 0; stb_pipe_buf_data_r <= 0; stb_pipe_buf_keep_r <= 0; stb_pipe_buf_strb_r <= 0; stb_pipe_buf_tid_r <= 0;
            ldb_pipe_buf_vld_r <= 0; ldb_pipe_buf_last_r <= 0; ldb_pipe_buf_data_r <= 0; ldb_pipe_buf_keep_r <= 0; ldb_pipe_buf_strb_r <= 0; ldb_pipe_buf_tid_r <= 0;
            pipe_ldb_vld_r <= 0; pipe_ldb_last_r <= 0; pipe_ldb_data_r <= 0; pipe_ldb_keep_r <= 0; pipe_ldb_strb_r <= 0; pipe_ldb_tid_r <= 0;
            pipe_stb_vld_r <= 0; pipe_stb_last_r <= 0; pipe_stb_data_r <= 0; pipe_stb_keep_r <= 0; pipe_stb_strb_r <= 0; pipe_stb_tid_r <= 0;
        end else begin
            if (stb_pipe_in_hs) begin
                stb_pipe_buf_vld_r <= 1'b1;
                stb_pipe_buf_last_r <= stb_in_tlast;
                stb_pipe_buf_data_r <= stb_in_tdata;
                stb_pipe_buf_keep_r <= stb_in_tkeep;
                stb_pipe_buf_strb_r <= stb_in_tstrb;
                stb_pipe_buf_tid_r  <= stb_in_tid;
            end else if (stb_buf_pop) begin
                stb_pipe_buf_vld_r <= 1'b0;
            end
            if (ldb_pipe_in_hs) begin
                ldb_pipe_buf_vld_r <= 1'b1;
                ldb_pipe_buf_last_r <= ldb_in_tlast;
                ldb_pipe_buf_data_r <= ldb_in_tdata;
                ldb_pipe_buf_keep_r <= ldb_in_tkeep;
                ldb_pipe_buf_strb_r <= ldb_in_tstrb;
                ldb_pipe_buf_tid_r  <= ldb_in_tid;
            end else if (ldb_buf_pop) begin
                ldb_pipe_buf_vld_r <= 1'b0;
            end

            if (capture_ldb_from_stb) begin
                pipe_ldb_vld_r <= 1;
                pipe_ldb_last_r <= stb_pipe_buf_last_r;
                pipe_ldb_data_r <= stb_pipe_buf_data_r;
                pipe_ldb_keep_r <= stb_pipe_buf_keep_r;
                pipe_ldb_strb_r <= stb_pipe_buf_strb_r;
                pipe_ldb_tid_r  <= stb_pipe_buf_tid_r;
            end else if (capture_ldb_from_ldb) begin
                pipe_ldb_vld_r <= 1;
                pipe_ldb_last_r <= ldb_pipe_buf_last_r;
                pipe_ldb_data_r <= ldb_pipe_buf_data_r;
                pipe_ldb_keep_r <= ldb_pipe_buf_keep_r;
                pipe_ldb_strb_r <= ldb_pipe_buf_strb_r;
                pipe_ldb_tid_r  <= ldb_pipe_buf_tid_r;
            end else if (pipe_ldb_vld_r && ldb_out_tready) begin
                pipe_ldb_vld_r <= 0;
            end
            if (capture_stb_from_stb) begin
                pipe_stb_vld_r <= 1;
                pipe_stb_last_r <= stb_pipe_buf_last_r;
                pipe_stb_data_r <= stb_pipe_buf_data_r;
                pipe_stb_keep_r <= stb_pipe_buf_keep_r;
                pipe_stb_strb_r <= stb_pipe_buf_strb_r;
                pipe_stb_tid_r  <= stb_pipe_buf_tid_r;
            end else if (capture_stb_from_ldb) begin
                pipe_stb_vld_r <= 1;
                pipe_stb_last_r <= ldb_pipe_buf_last_r;
                pipe_stb_data_r <= ldb_pipe_buf_data_r;
                pipe_stb_keep_r <= ldb_pipe_buf_keep_r;
                pipe_stb_strb_r <= ldb_pipe_buf_strb_r;
                pipe_stb_tid_r  <= ldb_pipe_buf_tid_r;
            end else if (pipe_stb_vld_r && stb_out_tready) begin
                pipe_stb_vld_r <= 0;
            end
        end
    end

    assign ldb_out_tdata  = pipe_ldb_vld_r ? pipe_ldb_data_r : eng_m_tdata;
    assign ldb_out_tvalid = pipe_ldb_vld_r ? 1'b1 : eng_to_ldb;
    assign ldb_out_tid    = pipe_ldb_vld_r ? pipe_ldb_tid_r : eng_m_tid;
    assign ldb_out_tlast  = pipe_ldb_vld_r ? pipe_ldb_last_r : eng_m_tlast;
    assign ldb_out_tkeep  = pipe_ldb_vld_r ? pipe_ldb_keep_r : eng_m_tkeep;
    assign ldb_out_tstrb  = pipe_ldb_vld_r ? pipe_ldb_strb_r : eng_m_tkeep;

    assign stb_out_tdata  = pipe_stb_vld_r ? pipe_stb_data_r : eng_m_tdata;
    assign stb_out_tvalid = pipe_stb_vld_r ? 1'b1 : eng_to_stb;
    assign stb_out_tid    = pipe_stb_vld_r ? pipe_stb_tid_r : eng_m_tid;
    assign stb_out_tlast  = pipe_stb_vld_r ? pipe_stb_last_r : eng_m_tlast;
    assign stb_out_tkeep  = pipe_stb_vld_r ? pipe_stb_keep_r : eng_m_tkeep;
    assign stb_out_tstrb  = pipe_stb_vld_r ? pipe_stb_strb_r : eng_m_tkeep;

    assign eng_m_tready = (eng_to_ldb && ldb_out_tready) || (eng_to_stb && stb_out_tready);
endmodule

// Frame-level round robin. Bypass traffic uses the existing output register.
// A selected engine waits for that register to drain before driving the bus.
module ds_output_arbiter (
    input wire clk, rst_n,
    input wire stb_req, ldb_req, eng_req,
    input wire stb_last, ldb_last, eng_last,
    input wire pipe_valid, ready,
    output wire take_stb, take_ldb, show_engine
);
    localparam STB = 2'd0, LDB = 2'd1, ENG = 2'd2;
    reg [1:0] owner, priority_src;
    reg locked;
    reg [1:0] grant;
    always @(*) begin
        if (locked) grant = owner;
        else case (priority_src)
            STB: grant = stb_req ? STB : (ldb_req ? LDB : ENG);
            LDB: grant = ldb_req ? LDB : (eng_req ? ENG : STB);
            default: grant = eng_req ? ENG : (stb_req ? STB : LDB);
        endcase
    end
    assign take_stb = grant == STB && stb_req && (!pipe_valid || ready);
    assign take_ldb = grant == LDB && ldb_req && (!pipe_valid || ready);
    assign show_engine = grant == ENG && eng_req && !pipe_valid;
    wire finish = (take_stb && stb_last) || (take_ldb && ldb_last) ||
                  (show_engine && ready && eng_last);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            locked <= 0;
            owner <= STB;
            priority_src <= STB;
        end else if (take_stb || take_ldb || show_engine) begin
            locked <= !finish;
            owner <= grant;
            if (finish) priority_src <= grant == ENG ? STB : grant + 1'b1;
        end
    end
endmodule
