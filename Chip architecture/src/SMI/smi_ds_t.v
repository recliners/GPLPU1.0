/*****************************************************************************
** Project  :  AIACC NPU                                                     **
** Module   :  smi_ds_t - Data Shuffle / Transpose (SMI)                     **
** Spec     :  AIACC ISA v0.4.19 SMI_DS_T                                    **
** Note     :  8x16-byte tile viewed as 8x8 matrix of 16-bit elements;        **
**             each output beat = one transposed row = 16 bytes (128 bit).   **
******************************************************************************/

`timescale 1ns/1ps

module smi_ds_t #(
    parameter PARAM_IN_LINE_BYTE_CNT = 16,
    parameter PARAM_IN_LINE_NUM      = 8,
    parameter PARAM_ELEM_BYTE_CNT    = 2,
    parameter PARAM_INST_NUM         = 4,
    // PACE_GAP=0: 16 consecutive beats (default). When non-zero, stall for
    //              PACE_GAP beats every PACE_BEATS beats.
    // cri_ds_t[1] (IQ intlv_en): bypasses the transpose; CRD appears on
    //              data_out the next cycle.
    // For FPGA sparse s4567: bank3 -> shiftdn -> bypass -> shiftup -> fp16mul.
    parameter integer PACE_BEATS = 4,
    parameter integer PACE_GAP   = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire [128:0]       i_crd_shiftdn,
    input  wire [4:0]         cri_ds_t,
    // F2 fix #4 (2026-11-18): launch-level session scrub. Pulled high on lane14's
    // rdi_start (launch / iteration refire): any half-open pair session left behind
    // by an aborted launch is dropped, so the next T0 opens a clean session instead
    // of mis-pairing as T1 into the stale group (8 stale beats interleaved into the
    // fresh stream). Idle in healthy flow: sessions close at hi_out_last_beat, well
    // before rdi_done, so no in-flight session is ever cut.
    input  wire               session_abort,
    output reg  [127:0]       data_out,
    output reg                data_out_vld,
    output reg                inst_done
);

    localparam OUT_ROWS = PARAM_IN_LINE_BYTE_CNT / PARAM_ELEM_BYTE_CNT;
    localparam RD_DAT_W = PARAM_IN_LINE_NUM * PARAM_ELEM_BYTE_CNT * 8;

    wire cri_vld       = cri_ds_t[0];
    wire cri_bypass    = cri_ds_t[1];  // IQ intlv_en: CRD bypasses, never enters transpose SRAM
    wire cri_intlv_grp = cri_ds_t[2];
    wire cri_intlv_in  = cri_ds_t[3];
    wire cri_intlv_out = cri_ds_t[4];

    wire crd_vld          = i_crd_shiftdn[0];
    wire [127:0] crd_data = i_crd_shiftdn[128:1];

    // -------------------------------------------------------------------------
    // Pair session + write router + output scheduler
    // -------------------------------------------------------------------------
    reg        session_active;
    reg [1:0]  issue_cnt;
    reg        active_grp;
    reg        pair_intlv_in;
    reg        pair_intlv_out;
    reg        slot_en [0:PARAM_INST_NUM-1];
    reg        open_vld [0:PARAM_INST_NUM-1];

    wire [1:0] pair_slot_lo = {active_grp, 1'b0};
    wire [1:0] pair_slot_hi = {active_grp, 1'b1};

    reg        wr_toggle;
    reg [1:0]  wr_slot;
    reg        out_phase;
    reg        out_vld_d;
    reg [4:0]  beat_rd;
    reg [4:0]  beat_out;

    localparam LAST_BEAT = OUT_ROWS * 2 - 1;

    reg        pace_gap;
    reg [7:0]  pace_beat;
    reg [7:0]  pace_wait;
    reg        bypass_pend;
    reg [127:0] bypass_data_r;

    wire lo_out_last_beat = out_vld_d && (pair_intlv_out ? (beat_out == LAST_BEAT - 1) :
                                                           (beat_out == OUT_ROWS - 1));
    wire hi_out_last_beat = out_vld_d && (beat_out == LAST_BEAT);

    wire [1:0] cur_slot_rd = pair_intlv_out ?
                             (beat_rd[0] ? pair_slot_hi : pair_slot_lo) :
                             ((beat_rd < OUT_ROWS) ? pair_slot_lo : pair_slot_hi);

    wire [1:0] cur_slot_out = pair_intlv_out ?
                              (beat_out[0] ? pair_slot_hi : pair_slot_lo) :
                              ((beat_out < OUT_ROWS) ? pair_slot_lo : pair_slot_hi);

    wire do_rd = out_phase && !pace_gap;

    wire rd_en_u0 = do_rd & (cur_slot_rd == 2'd0);
    wire rd_en_u1 = do_rd & (cur_slot_rd == 2'd1);
    wire rd_en_u2 = do_rd & (cur_slot_rd == 2'd2);
    wire rd_en_u3 = do_rd & (cur_slot_rd == 2'd3);

    wire br0, br1, br2, br3;

    wire both_issued = (issue_cnt == 2'd2);
    wire both_open   = active_grp ? (slot_en[2] & slot_en[3]) :
                                    (slot_en[0] & slot_en[1]);

    wire lo_ready = active_grp ? br2 : br0;
    wire hi_ready = active_grp ? br3 : br1;

    wire start_out = both_issued & both_open & lo_ready & hi_ready & ~out_phase;

    wire wr_vld0 = crd_vld & slot_en[0] & (wr_slot == 2'd0);
    wire wr_vld1 = crd_vld & slot_en[1] & (wr_slot == 2'd1);
    wire wr_vld2 = crd_vld & slot_en[2] & (wr_slot == 2'd2);
    wire wr_vld3 = crd_vld & slot_en[3] & (wr_slot == 2'd3);

    wire [RD_DAT_W-1:0] bd0, bd1, bd2, bd3;

    integer si;

    // Combinational write slot select
    always @(*) begin
        if (!session_active || !crd_vld) begin
            wr_slot = pair_slot_lo;
        end else if (!both_open) begin
            wr_slot = pair_slot_lo;
        end else if (pair_intlv_in) begin
            wr_slot = wr_toggle ? pair_slot_hi : pair_slot_lo;
        end else if (!lo_ready) begin
            wr_slot = pair_slot_lo;
        end else begin
            wr_slot = pair_slot_hi;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            session_active <= 1'b0;
            issue_cnt      <= 2'd0;
            active_grp     <= 1'b0;
            pair_intlv_in  <= 1'b0;
            pair_intlv_out <= 1'b0;
            wr_toggle      <= 1'b0;
            out_phase      <= 1'b0;
            out_vld_d      <= 1'b0;
            beat_rd        <= 5'd0;
            beat_out       <= 5'd0;
            data_out_vld   <= 1'b0;
            data_out       <= 128'b0;
            inst_done      <= 1'b0;
            pace_gap       <= 1'b0;
            pace_beat      <= 8'd0;
            pace_wait      <= 8'd0;
            bypass_pend    <= 1'b0;
            bypass_data_r  <= 128'b0;
            for (si = 0; si < PARAM_INST_NUM; si = si + 1) begin
                slot_en[si]  <= 1'b0;
                open_vld[si] <= 1'b0;
            end
        end else begin
            data_out_vld <= 1'b0;
            inst_done    <= 1'b0;
            for (si = 0; si < PARAM_INST_NUM; si = si + 1)
                open_vld[si] <= 1'b0;

            if (session_abort) begin
                // F2 fix #4: drop any leftover pair-session state at lane14 launch.
                // slot_en is the important one: it gates wr_vld0-3, so stale slots
                // silently swallow the next launch's CRD beats into the old group.
                session_active <= 1'b0;
                issue_cnt      <= 2'd0;
                active_grp     <= 1'b0;
                pair_intlv_in  <= 1'b0;
                pair_intlv_out <= 1'b0;
                wr_toggle      <= 1'b0;
                out_phase      <= 1'b0;
                out_vld_d      <= 1'b0;
                beat_rd        <= 5'd0;
                beat_out       <= 5'd0;
                pace_gap       <= 1'b0;
                pace_beat      <= 8'd0;
                pace_wait      <= 8'd0;
                bypass_pend    <= 1'b0;
                for (si = 0; si < PARAM_INST_NUM; si = si + 1)
                    slot_en[si] <= 1'b0;
            end else begin
            out_vld_d    <= do_rd;

            // Bypass: CRD goes straight out the next cycle, no pair session occupied.
            if (cri_vld && cri_bypass && crd_vld) begin
                bypass_pend   <= 1'b1;
                bypass_data_r <= crd_data;
            end else begin
                bypass_pend <= 1'b0;
            end

            // Pair session: issue commands (T0 / T1)
            if (cri_vld && !cri_bypass && !session_active && issue_cnt == 2'd0) begin
                session_active <= 1'b1;
                issue_cnt      <= 2'd1;
                active_grp     <= cri_intlv_grp;
                pair_intlv_in  <= cri_intlv_in;
                pair_intlv_out <= cri_intlv_out;
                wr_toggle      <= 1'b0;
                if (cri_intlv_grp == 1'b0) begin
                    slot_en[0]  <= 1'b1;
                    open_vld[0] <= 1'b1;
                end else begin
                    slot_en[2]  <= 1'b1;
                    open_vld[2] <= 1'b1;
                end
            end else if (cri_vld && !cri_bypass && session_active && issue_cnt == 2'd1) begin
                issue_cnt      <= 2'd2;
                slot_en[pair_slot_hi]  <= 1'b1;
                open_vld[pair_slot_hi] <= 1'b1;
            end

            // Write toggle for interleaved input
            if (crd_vld && both_open && pair_intlv_in)
                wr_toggle <= ~wr_toggle;

            // Output scheduler: read (do_rd) then present registered rd_dat one cycle later (out_vld_d)
            if (start_out) begin
                out_phase <= 1'b1;
                beat_rd   <= 5'd0;
                beat_out  <= 5'd0;
                pace_gap  <= 1'b0;
                pace_beat <= 8'd0;
                pace_wait <= 8'd0;
            end

            if (do_rd) begin
                if (beat_rd == LAST_BEAT)
                    out_phase <= 1'b0;
                else
                    beat_rd <= beat_rd + 5'd1;

                // Row of A done but more beats remain: stall rd, SRAM row pointer holds.
                if ((PACE_GAP != 0) && (beat_rd != LAST_BEAT) &&
                    (pace_beat == PACE_BEATS[7:0] - 8'd1)) begin
                    pace_gap  <= 1'b1;
                    pace_wait <= 8'd0;
                    pace_beat <= 8'd0;
                end else begin
                    pace_beat <= pace_beat + 8'd1;
                end
            end else if (pace_gap) begin
                if (pace_wait == PACE_GAP[7:0] - 8'd1)
                    pace_gap <= 1'b0;
                else
                    pace_wait <= pace_wait + 8'd1;
            end

            if (bypass_pend) begin
                data_out_vld <= 1'b1;
                data_out     <= bypass_data_r;
            end else if (out_vld_d) begin
                data_out_vld <= 1'b1;

                case (cur_slot_out)
                    2'd0: data_out <= bd0;
                    2'd1: data_out <= bd1;
                    2'd2: data_out <= bd2;
                    2'd3: data_out <= bd3;
                    default: data_out <= 128'b0;
                endcase

                if (beat_out != LAST_BEAT)
                    beat_out <= beat_out + 5'd1;

                // Two inst_done pulses: T0 when slot_lo output completes, T1 when slot_hi completes
                if (lo_out_last_beat)
                    inst_done <= 1'b1;
                if (hi_out_last_beat) begin
                    inst_done <= 1'b1;
                    beat_out       <= 5'd0;
                    beat_rd        <= 5'd0;
                    pace_gap       <= 1'b0;
                    pace_beat      <= 8'd0;
                    pace_wait      <= 8'd0;
                    session_active <= 1'b0;
                    issue_cnt      <= 2'd0;
                    for (si = 0; si < PARAM_INST_NUM; si = si + 1)
                        slot_en[si] <= 1'b0;
                end
            end
            end // else: !session_abort (F2 fix #4)
        end
    end

    // -------------------------------------------------------------------------
    // Storage units
    // -------------------------------------------------------------------------
    smi_ds_t_unit #(
        .LINE_BYTE_CNT (PARAM_IN_LINE_BYTE_CNT),
        .LINE_NUM      (PARAM_IN_LINE_NUM),
        .ELEM_BYTE_CNT (PARAM_ELEM_BYTE_CNT)
    ) u0 (
        .clk(clk), .rst_n(rst_n),
        .open_vld(open_vld[0]), .wr_vld(wr_vld0), .wr_dat(crd_data),
        .rd_en(rd_en_u0), .rd_dat(bd0), .ready(br0)
    );
    smi_ds_t_unit #(
        .LINE_BYTE_CNT (PARAM_IN_LINE_BYTE_CNT),
        .LINE_NUM      (PARAM_IN_LINE_NUM),
        .ELEM_BYTE_CNT (PARAM_ELEM_BYTE_CNT)
    ) u1 (
        .clk(clk), .rst_n(rst_n),
        .open_vld(open_vld[1]), .wr_vld(wr_vld1), .wr_dat(crd_data),
        .rd_en(rd_en_u1), .rd_dat(bd1), .ready(br1)
    );
    smi_ds_t_unit #(
        .LINE_BYTE_CNT (PARAM_IN_LINE_BYTE_CNT),
        .LINE_NUM      (PARAM_IN_LINE_NUM),
        .ELEM_BYTE_CNT (PARAM_ELEM_BYTE_CNT)
    ) u2 (
        .clk(clk), .rst_n(rst_n),
        .open_vld(open_vld[2]), .wr_vld(wr_vld2), .wr_dat(crd_data),
        .rd_en(rd_en_u2), .rd_dat(bd2), .ready(br2)
    );
    smi_ds_t_unit #(
        .LINE_BYTE_CNT (PARAM_IN_LINE_BYTE_CNT),
        .LINE_NUM      (PARAM_IN_LINE_NUM),
        .ELEM_BYTE_CNT (PARAM_ELEM_BYTE_CNT)
    ) u3 (
        .clk(clk), .rst_n(rst_n),
        .open_vld(open_vld[3]), .wr_vld(wr_vld3), .wr_dat(crd_data),
        .rd_en(rd_en_u3), .rd_dat(bd3), .ready(br3)
    );

endmodule

// =============================================================================
module smi_ds_t_unit #(
    parameter LINE_BYTE_CNT = 16,
    parameter LINE_NUM      = 8,
    parameter ELEM_BYTE_CNT = 2
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    open_vld,
    input  wire                    wr_vld,
    input  wire [127:0]            wr_dat,
    input  wire                    rd_en,
    output wire [LINE_NUM*ELEM_BYTE_CNT*8-1:0] rd_dat,
    output reg                     ready
);

    localparam TILE_BYTES = LINE_BYTE_CNT * LINE_NUM;
    localparam WR_BEATS   = TILE_BYTES / 16;
    localparam OUT_ROWS   = LINE_BYTE_CNT / ELEM_BYTE_CNT;
    localparam RD_DAT_W   = LINE_NUM * ELEM_BYTE_CNT * 8;
    localparam WP_W       = (WR_BEATS <= 1) ? 1 : $clog2(WR_BEATS);
    localparam RC_W       = (OUT_ROWS <= 1) ? 1 : $clog2(OUT_ROWS);

    reg [7:0]                  m [0:TILE_BYTES-1];
    reg [WP_W-1:0]             wp;
    reg [RC_W-1:0]             rc;
    reg                        collecting;
    reg [RD_DAT_W-1:0]         rd_dat_r;
    integer                    i;
    integer                    gi_idx;
    integer                    eb;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp         <= {WP_W{1'b0}};
            rc         <= {RC_W{1'b0}};
            collecting <= 1'b0;
            ready      <= 1'b0;
            rd_dat_r   <= {RD_DAT_W{1'b0}};
            for (i = 0; i < TILE_BYTES; i = i + 1)
                m[i] <= 8'h00;
        end else begin
            if (open_vld) begin
                collecting <= 1'b1;
                ready      <= 1'b0;
                wp         <= {WP_W{1'b0}};
                rc         <= {RC_W{1'b0}};
                for (i = 0; i < TILE_BYTES; i = i + 1)
                    m[i] <= 8'h00;
            end
            if (wr_vld && collecting) begin
                // CRD_SHIFTDN big-endian: col0@[127:120]..col15@[7:0] -> m[][col]
                for (i = 0; i < LINE_BYTE_CNT; i = i + 1)
                    m[wp * LINE_BYTE_CNT + i] <= wr_dat[8*(LINE_BYTE_CNT-1-i) +: 8];
                if (wp == WR_BEATS - 1) begin
                    collecting <= 1'b0;
                    ready      <= 1'b1;
                end else
                    wp <= wp + {{(WP_W-1){1'b0}}, 1'b1};
            end
            // Transpose 8x8 elements; output row = 16 B, big-endian on DATA_OUT:
            // SMC0@[127:112]..SMC7@[15:0]; within each 16-bit elem MSB byte first.
            if (rd_en && ready) begin
                for (gi_idx = 0; gi_idx < LINE_NUM; gi_idx = gi_idx + 1)
                    for (eb = 0; eb < ELEM_BYTE_CNT; eb = eb + 1)
                        rd_dat_r[8*((LINE_NUM-1-gi_idx)*ELEM_BYTE_CNT + (ELEM_BYTE_CNT-1-eb)) +: 8] <=
                            m[gi_idx * LINE_BYTE_CNT + rc * ELEM_BYTE_CNT + eb];
                if (rc == OUT_ROWS - 1) begin
                    ready <= 1'b0;
                    rc    <= {RC_W{1'b0}};
                end else
                    rc <= rc + {{(RC_W-1){1'b0}}, 1'b1};
            end
        end
    end

    assign rd_dat = rd_dat_r;

endmodule
