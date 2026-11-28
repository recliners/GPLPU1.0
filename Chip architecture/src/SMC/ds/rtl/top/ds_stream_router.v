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


    wire stb_to_ldb_pipe = (stb_in_tid == 2'b00) && stb_in_tvalid;
    wire stb_to_ldb = (stb_in_tid == 2'b01) && stb_in_tvalid;
    wire stb_to_stb_pipe = (stb_in_tid == 2'b10) && stb_in_tvalid;
    wire stb_to_stb = (stb_in_tid == 2'b11) && stb_in_tvalid;

    wire ldb_to_ldb_pipe = (ldb_in_tid == 2'b00) && ldb_in_tvalid;
    wire ldb_to_ldb = (ldb_in_tid == 2'b01) && ldb_in_tvalid;
    wire ldb_to_stb_pipe = (ldb_in_tid == 2'b10) && ldb_in_tvalid;
    wire ldb_to_stb = (ldb_in_tid == 2'b11) && ldb_in_tvalid;

    // ---- Ingress to Engine（仅“经 DS 逻辑”的路径进 engine，由 tid 决定） ----
    wire eng_from_stb = stb_to_ldb || stb_to_stb;
    wire eng_from_ldb = ldb_to_ldb || ldb_to_stb;
    assign eng_s_tdata  = eng_from_stb ? stb_in_tdata  : (eng_from_ldb ? ldb_in_tdata  : {DATA_W{1'b0}});
    assign eng_s_tvalid = eng_from_stb ? stb_in_tvalid : (eng_from_ldb ? ldb_in_tvalid : 1'b0);
    assign eng_s_tlast  = eng_from_stb ? stb_in_tlast  : (eng_from_ldb ? ldb_in_tlast  : 1'b0);
    assign eng_s_tkeep  = eng_from_stb ? stb_in_tkeep && stb_in_tstrb  : (eng_from_ldb ? ldb_in_tkeep && ldb_in_tstrb : {(DATA_W/8){1'b0}});
    assign eng_s_tid    = eng_from_stb ? stb_in_tid    : (eng_from_ldb ? ldb_in_tid    : 2'b00);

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

    wire pipe_ldb_ready = !pipe_ldb_vld_r || ldb_out_tready;
    wire pipe_stb_ready = !pipe_stb_vld_r || stb_out_tready;

    wire stb_buf_to_ldb = stb_pipe_buf_vld_r && (stb_pipe_buf_tid_r == 2'b00) && pipe_ldb_ready;
    wire stb_buf_to_stb = stb_pipe_buf_vld_r && (stb_pipe_buf_tid_r == 2'b10) && pipe_stb_ready;
    wire ldb_buf_to_ldb = ldb_pipe_buf_vld_r && (ldb_pipe_buf_tid_r == 2'b00) && pipe_ldb_ready;
    wire ldb_buf_to_stb = ldb_pipe_buf_vld_r && (ldb_pipe_buf_tid_r == 2'b10) && pipe_stb_ready;
    wire stb_buf_pop = stb_buf_to_ldb || stb_buf_to_stb;
    wire ldb_buf_pop = ldb_buf_to_ldb || ldb_buf_to_stb;
    wire stb_pipe_in_ready = !stb_pipe_buf_vld_r || stb_buf_pop;
    wire ldb_pipe_in_ready = !ldb_pipe_buf_vld_r || ldb_buf_pop;
    wire stb_pipe_in_hs = stb_in_tvalid && stb_in_tready && ((stb_in_tid == 2'b00) || (stb_in_tid == 2'b10));
    wire ldb_pipe_in_hs = ldb_in_tvalid && ldb_in_tready && ((ldb_in_tid == 2'b00) || (ldb_in_tid == 2'b10));
    wire capture_ldb_from_stb = stb_buf_to_ldb;
    wire capture_ldb_from_ldb = ldb_buf_to_ldb;
    wire capture_stb_from_stb = stb_buf_to_stb;
    wire capture_stb_from_ldb = ldb_buf_to_stb;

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

    assign stb_in_tready = stb_to_stb_pipe ? stb_pipe_in_ready : (stb_to_ldb_pipe ? stb_pipe_in_ready : (eng_from_stb ? eng_s_tready :  1'b0));
    assign ldb_in_tready = ldb_to_ldb_pipe ? ldb_pipe_in_ready : (ldb_to_stb_pipe ? ldb_pipe_in_ready : (eng_from_ldb ? eng_s_tready :  1'b0));

    // ---- Egress：pipe 寄存器输出 / engine 输出；engine 输出时用 eng_m_tid 选路与带出 tid ----
    wire eng_to_ldb = eng_m_tvalid && !eng_m_tid[1];  // tid 2'b00, 2'b01 -> LDB
    wire eng_to_stb = eng_m_tvalid &&  eng_m_tid[1];  // tid 2'b10, 2'b11 -> STB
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

    // Engine 仅在对应出口未被 pipe 占用时才能握手，避免与 pipe 同时驱动同一通道
    assign eng_m_tready = (eng_to_ldb && !pipe_ldb_vld_r) ? ldb_out_tready :
                          (eng_to_stb && !pipe_stb_vld_r) ? stb_out_tready :
                          1'b0;

endmodule
