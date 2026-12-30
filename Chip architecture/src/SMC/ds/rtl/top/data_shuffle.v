// =============================================================================
// Module: data_shuffle
// Function: Top-level integration of the Data Shuffle (DS) unit.
// 
// =============================================================================

`timescale 1ns / 1ps

module data_shuffle #(
    parameter PARAM_UR_BYTE_CNT           = 16,
    parameter PARAM_TRANSPOSE_SIZE        = 32,
    parameter PARAM_TRANSPOSE_SRC         = 0,
    parameter PARAM_TRANSPOSE_DST         = 0,
    parameter PARAM_OUTSTANDING_INST_NUM  = 4,
    parameter SMC_ID                      = 5'd0,
    parameter DATA_W                      = PARAM_UR_BYTE_CNT * 8
)(

    input  wire                    clk,       
    input  wire                    rst_n,       

    // --- AXI Stream Master - STB ---
    output wire [DATA_W-1:0]       axism_m_stb_tdata,
    output wire                    axism_m_stb_tvalid,
    input  wire                    axism_m_stb_tready,
    output wire [1:0]              axism_m_stb_tid,
    output wire                    axism_m_stb_tlast,
    output wire [DATA_W/8-1:0]     axism_m_stb_tkeep,
    output wire [DATA_W/8-1:0]     axism_m_stb_tstrb,

    // --- AXI Stream Slave - STB ---
    input  wire [DATA_W-1:0]       axism_s_stb_tdata,
    input  wire                    axism_s_stb_tvalid,
    output wire                    axism_s_stb_tready,
    input  wire [1:0]              axism_s_stb_tid,
    input  wire                    axism_s_stb_tlast,
    input  wire [DATA_W/8-1:0]     axism_s_stb_tkeep,
    input  wire [DATA_W/8-1:0]     axism_s_stb_tstrb,

    // --- AXI Stream Master - LDB ---
    output wire [DATA_W-1:0]       axism_m_ldb_tdata,
    output wire                    axism_m_ldb_tvalid,
    input  wire                    axism_m_ldb_tready,
    output wire [1:0]              axism_m_ldb_tid,
    output wire                    axism_m_ldb_tlast,
    output wire [DATA_W/8-1:0]     axism_m_ldb_tkeep,
    output wire [DATA_W/8-1:0]     axism_m_ldb_tstrb,

    // --- AXI Stream Slave - LDB ---
    input  wire [DATA_W-1:0]       axism_s_ldb_tdata,
    input  wire                    axism_s_ldb_tvalid,
    output wire                    axism_s_ldb_tready,
    input  wire [1:0]              axism_s_ldb_tid,
    input  wire                    axism_s_ldb_tlast,
    input  wire [DATA_W/8-1:0]     axism_s_ldb_tkeep,
    input  wire [DATA_W/8-1:0]     axism_s_ldb_tstrb,

    // --- Micro-Instruction registers---
    input  wire [38:0]             cru_ds,
    output wire [38:0]             cru_ds_o,
    input  wire [5:0]              crd_ds,
    output wire [5:0]              crd_ds_o
);

    wire        engine_start_reshape, engine_start_transpose;
    wire        reshape_busy, transpose_busy, first_issued_reshape;
    wire        cur_op_type;
    wire [1:0]  cur_dtype;
    wire [7:0]  cur_rin, cur_rout;
    wire [4:0]  cur_dim0, cur_dim1;
    wire        trp_inst_ready;

    wire [DATA_W-1:0] s_eng_tdata, m_eng_tdata;
    wire              s_eng_tvalid, m_eng_tvalid;
    wire              s_eng_tready, m_eng_tready;
    wire              s_eng_tlast,  m_eng_tlast;
    wire [DATA_W/8-1:0] s_eng_tkeep, m_eng_tkeep;

    wire [DATA_W-1:0] rsh_tdata, trp_tdata;
    wire              rsh_tvalid, trp_tvalid;
    wire              rsh_tready, trp_tready;
    wire              rsh_tlast,  trp_tlast;
    wire [DATA_W/8-1:0] rsh_tkeep, trp_tkeep;
    wire              rsh_done,   trp_done;
   
    wire inst_fire;
    wire [32:0] inst_data;

    // 顶层用 parameter 定实例 ID；解码器仍用端口比较，避免部分仿真器对常数折叠后调度差异
    wire [4:0] smc_id_int = SMC_ID;

    // ---- Decoder ----
    ds_inst_decoder u_decoder (
        .clk       (clk),
        .rst_n     (rst_n),
        .cru_ds    (cru_ds),
        .cru_ds_o  (cru_ds_o),
        .smc_id    (smc_id_int),
        .inst_fire (inst_fire),
        .inst_data (inst_data)
    );


    // ---- Instruction Manager（按共享流顺序发射，连续 transpose 可用双 bank） ----
    ds_inst_manager #(
        .DEPTH(PARAM_OUTSTANDING_INST_NUM)
    ) u_inst_mgr (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .crd_ds                (crd_ds),
        .inst_fire             (inst_fire),
        .inst_data             (inst_data),
        .last_active_smc       (cru_ds[38:34] == smc_id_int),
        .reshape_done          (rsh_done),
        .transpose_done        (trp_done),
        .transpose_inst_ready  (trp_inst_ready),
        .engine_start_reshape  (engine_start_reshape),
        .engine_start_transpose(engine_start_transpose),
        .cur_op_type           (cur_op_type),
        .cur_data_type         (cur_dtype),
        .cur_r_in_cnt          (cur_rin),
        .cur_r_out_cnt         (cur_rout),
        .cur_t_dim0_cnt        (cur_dim0),
        .cur_t_dim1_cnt        (cur_dim1),
        .reshape_busy          (reshape_busy),
        .transpose_busy        (transpose_busy),
        .first_issued_reshape  (first_issued_reshape),
        .crd_ds_o              (crd_ds_o)
    );

    // 共享流归属：
    // - 发射当拍（engine_start_*）需要立即占流，否则 TB 可能在发射后立刻送数导致 tready 超时
    // - busy 期间持续占流
    wire claim_reshape   = reshape_busy   || engine_start_reshape;
    wire claim_transpose = transpose_busy || engine_start_transpose;

    wire stream_to_reshape    = claim_reshape   && (!claim_transpose ||  first_issued_reshape);
    wire stream_to_transpose  = claim_transpose && (!claim_reshape   || !first_issued_reshape);

    wire [1:0] s_eng_tid;
    wire [1:0] m_eng_tid;
    wire [1:0] rsh_tid, trp_tid;

    // ---- Stream Router（按当前占流引擎选路：transpose 占流时按 STB/LDB 参数走） ----
    ds_stream_router #(
        .DATA_W             (DATA_W)
    ) u_router (
        .clk                (clk),
        .rst_n              (rst_n),
        .stb_in_tdata       (axism_s_stb_tdata),
        .stb_in_tvalid      (axism_s_stb_tvalid),
        .stb_in_tready      (axism_s_stb_tready),
        .stb_in_tid         (axism_s_stb_tid),
        .stb_in_tlast       (axism_s_stb_tlast),
        .stb_in_tkeep       (axism_s_stb_tkeep),
        .stb_in_tstrb       (axism_s_stb_tstrb),
        .ldb_in_tdata       (axism_s_ldb_tdata),
        .ldb_in_tvalid      (axism_s_ldb_tvalid),
        .ldb_in_tready      (axism_s_ldb_tready),
        .ldb_in_tid         (axism_s_ldb_tid),
        .ldb_in_tlast       (axism_s_ldb_tlast),
        .ldb_in_tkeep       (axism_s_ldb_tkeep),
        .ldb_in_tstrb       (axism_s_ldb_tstrb),
        .eng_s_tdata        (s_eng_tdata),
        .eng_s_tvalid       (s_eng_tvalid),
        .eng_s_tready       (s_eng_tready),
        .eng_s_tlast        (s_eng_tlast),
        .eng_s_tkeep        (s_eng_tkeep),
        .eng_s_tid          (s_eng_tid),
        .eng_m_tdata        (m_eng_tdata),
        .eng_m_tvalid       (m_eng_tvalid),
        .eng_m_tready       (m_eng_tready),
        .eng_m_tlast        (m_eng_tlast),
        .eng_m_tkeep        (m_eng_tkeep),
        .eng_m_tid          (m_eng_tid),
        .ldb_out_tdata      (axism_m_ldb_tdata),
        .ldb_out_tvalid     (axism_m_ldb_tvalid),
        .ldb_out_tready     (axism_m_ldb_tready),
        .ldb_out_tid        (axism_m_ldb_tid),
        .ldb_out_tlast      (axism_m_ldb_tlast),
        .ldb_out_tkeep      (axism_m_ldb_tkeep),
        .ldb_out_tstrb      (axism_m_ldb_tstrb),
        .stb_out_tdata      (axism_m_stb_tdata),
        .stb_out_tvalid     (axism_m_stb_tvalid),
        .stb_out_tready     (axism_m_stb_tready),
        .stb_out_tid        (axism_m_stb_tid),
        .stb_out_tlast      (axism_m_stb_tlast),
        .stb_out_tkeep      (axism_m_stb_tkeep),
        .stb_out_tstrb      (axism_m_stb_tstrb)
    );

    // Reshape：inst_fire 拍引擎内部锁存 data_type/r_in/r_out，inst_manager 的 cur_* 在 start 拍已对齐，直连即可
    ds_reshape_engine #(.DATA_W(DATA_W)) u_reshape (
        .clk             (clk),
        .rst_n           (rst_n),
        .inst_fire       (engine_start_reshape),
        .data_type       (cur_dtype),
        .r_in_cnt        (cur_rin),
        .r_out_cnt       (cur_rout),
        .done            (rsh_done),
        .s_tdata         (s_eng_tdata),
        .s_tvalid        (s_eng_tvalid && stream_to_reshape),
        .s_tready        (rsh_tready),
        .s_tlast         (s_eng_tlast),
        .s_tkeep         (s_eng_tkeep),
        .s_tid           (s_eng_tid),
        .m_tdata         (rsh_tdata),
        .m_tvalid        (rsh_tvalid),
        .m_tready        (m_eng_tready && stream_to_reshape),
        .m_tlast         (rsh_tlast),
        .m_tkeep         (rsh_tkeep),
        .m_tid           (rsh_tid)
    );

    // Transpose：inst_fire 拍引擎内部锁存参数，cur_* 直连
    ds_transpose_engine #(
        .DATA_W         (DATA_W),
        .TRANSPOSE_SIZE (PARAM_TRANSPOSE_SIZE)
    ) u_transpose (
        .clk             (clk),
        .rst_n           (rst_n),
        .inst_fire       (engine_start_transpose),
        .data_type       (cur_dtype),
        .t_dim0_cnt      (cur_dim0),
        .t_dim1_cnt      (cur_dim1),
        .inst_ready      (trp_inst_ready),
        .done            (trp_done),
        .idle            (),
        .s_tdata         (s_eng_tdata),
        .s_tvalid        (s_eng_tvalid && stream_to_transpose),
        .s_tready        (trp_tready),
        .s_tlast         (s_eng_tlast),
        .s_tkeep         (s_eng_tkeep),
        .s_tid           (s_eng_tid),
        .m_tdata         (trp_tdata),
        .m_tvalid        (trp_tvalid),
        .m_tready        (m_eng_tready && stream_to_transpose),
        .m_tlast         (trp_tlast),
        .m_tkeep         (trp_tkeep),
        .m_tid           (trp_tid)
    );

    // ---- Output Mux：按当前占流引擎选通；无占流时 s_eng_tready=0；m_eng_tready 由 router 驱动 ----
    assign m_eng_tdata  = stream_to_reshape ? rsh_tdata  : trp_tdata;
    assign m_eng_tvalid = stream_to_reshape ? rsh_tvalid : (stream_to_transpose ? trp_tvalid : 1'b0);
    assign m_eng_tlast  = stream_to_reshape ? rsh_tlast  : trp_tlast;
    assign m_eng_tkeep  = stream_to_reshape ? rsh_tkeep  : (stream_to_transpose ? trp_tkeep : {(DATA_W/8){1'b0}});
    assign m_eng_tid    = stream_to_reshape ? rsh_tid    : trp_tid;
    assign s_eng_tready = stream_to_reshape ? rsh_tready : (stream_to_transpose ? trp_tready : 1'b0);


endmodule
