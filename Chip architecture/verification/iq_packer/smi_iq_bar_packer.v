`timescale 1ns/1ps

/*****************************************************************************
** Module: smi_iq_bar_packer
** Description:
**   Host-visible 32-bit CSR staging window which emits one complete 128-bit
**   IQ beat to smi_axi_dispatcher on an explicit COMMIT.  Normal CSR and
**   native 128-bit IQ transactions pass through unchanged.
**
** Local CSR map (all offsets are relative to the SMI BAR base):
**   0xF00..0xF0C : DATA0..DATA3
**   0xF10        : WSTRB[15:0]
**   0xF14        : target IQ byte address (16-byte aligned)
**   0xF18        : CTRL[0]=COMMIT, CTRL[1]=CLEAR_ERROR,
**                  CTRL[2]=CLEAR_STAGING
**   0xF1C        : STATUS
**   0xF20        : CAP = "IQP1" (0x49515031)
******************************************************************************/

module smi_iq_bar_packer #(
    parameter DATA_WIDTH = 128
) (
    input  wire                       clk,
    input  wire                       rst_n,

    input  wire                       in_valid,
    input  wire [31:0]                in_addr,
    input  wire [DATA_WIDTH-1:0]      in_wdata,
    input  wire [(DATA_WIDTH/8)-1:0]  in_wstrb,
    input  wire                       in_write,
    output wire                       in_ready,

    output wire                       out_valid,
    output wire [31:0]                out_addr,
    output wire [DATA_WIDTH-1:0]      out_wdata,
    output wire [(DATA_WIDTH/8)-1:0]  out_wstrb,
    output wire                       out_write,
    input  wire                       out_ready,

    output wire                       csr_read_hit,
    output reg  [31:0]                csr_rdata
);

localparam [11:0] ADDR_DATA0  = 12'hF00;
localparam [11:0] ADDR_DATA1  = 12'hF04;
localparam [11:0] ADDR_DATA2  = 12'hF08;
localparam [11:0] ADDR_DATA3  = 12'hF0C;
localparam [11:0] ADDR_WSTRB  = 12'hF10;
localparam [11:0] ADDR_IQADDR = 12'hF14;
localparam [11:0] ADDR_CTRL   = 12'hF18;
localparam [11:0] ADDR_STATUS = 12'hF1C;
localparam [11:0] ADDR_CAP    = 12'hF20;

localparam [31:0] CAP_IQP1 = 32'h4951_5031;

wire csr_hit = (in_addr[11:0] >= ADDR_DATA0) &&
               (in_addr[11:0] <= ADDR_CAP) &&
               (in_addr[31:12] == 20'd0);

wire [31:0] in_word =
    (in_addr[3:2] == 2'b00) ? in_wdata[31:0]   :
    (in_addr[3:2] == 2'b01) ? in_wdata[63:32]  :
    (in_addr[3:2] == 2'b10) ? in_wdata[95:64]  :
                               in_wdata[127:96];

wire [3:0] in_word_strb =
    (in_addr[3:2] == 2'b00) ? in_wstrb[3:0]   :
    (in_addr[3:2] == 2'b01) ? in_wstrb[7:4]   :
    (in_addr[3:2] == 2'b10) ? in_wstrb[11:8]  :
                               in_wstrb[15:12];

function automatic [31:0] merge_wstrb32;
    input [31:0] old_value;
    input [31:0] new_value;
    input [3:0]  byte_enable;
    integer i;
    begin
        merge_wstrb32 = old_value;
        for (i = 0; i < 4; i = i + 1)
            if (byte_enable[i])
                merge_wstrb32[i*8 +: 8] = new_value[i*8 +: 8];
    end
endfunction

reg [31:0] data_reg [0:3];
reg [15:0] wstrb_reg;
reg [31:0] iq_addr_reg;
reg [5:0]  stage_valid;

reg        pending;
reg [127:0] pending_data;
reg [15:0]  pending_wstrb;
reg [31:0]  pending_addr;
reg [15:0]  commit_count;

reg err_incomplete;
reg err_unaligned;
reg err_bad_addr;
reg err_zero_wstrb;

wire any_error = err_incomplete | err_unaligned |
                 err_bad_addr | err_zero_wstrb;

wire write_accept = in_valid && in_write && in_ready && csr_hit;
wire commit_req = write_accept && (in_addr[11:0] == ADDR_CTRL) &&
                  in_word_strb[0] && in_word[0];
wire clear_error_req = write_accept && (in_addr[11:0] == ADDR_CTRL) &&
                       in_word_strb[0] && in_word[1];
wire clear_staging_req = write_accept && (in_addr[11:0] == ADDR_CTRL) &&
                         in_word_strb[0] && in_word[2];

wire stage_complete = (stage_valid == 6'b11_1111);
wire addr_aligned = (iq_addr_reg[3:0] == 4'h0);
wire addr_in_iq_window = (iq_addr_reg >= 32'h0000_1000) &&
                         (iq_addr_reg <  32'h0000_5000);
wire commit_ok = stage_complete && addr_aligned &&
                 addr_in_iq_window && (wstrb_reg != 16'h0000);

// A pending packed beat has priority.  While it is pending, upstream GIF
// traffic is held off so transaction order is preserved exactly.
assign in_ready  = pending ? 1'b0 : (csr_hit ? 1'b1 : out_ready);
assign out_valid = pending ? 1'b1 : (in_valid && !csr_hit);
assign out_addr  = pending ? pending_addr  : in_addr;
assign out_wdata = pending ? pending_data  : in_wdata;
assign out_wstrb = pending ? pending_wstrb : in_wstrb;
assign out_write = pending ? 1'b1          : in_write;

assign csr_read_hit = in_valid && !in_write && csr_hit;

always @(*) begin
    case (in_addr[11:0])
        ADDR_DATA0:  csr_rdata = data_reg[0];
        ADDR_DATA1:  csr_rdata = data_reg[1];
        ADDR_DATA2:  csr_rdata = data_reg[2];
        ADDR_DATA3:  csr_rdata = data_reg[3];
        ADDR_WSTRB:  csr_rdata = {16'd0, wstrb_reg};
        ADDR_IQADDR: csr_rdata = iq_addr_reg;
        ADDR_CTRL:   csr_rdata = 32'd0;
        ADDR_STATUS: csr_rdata = {
            commit_count,
            2'd0,
            stage_valid,
            1'b0,
            err_zero_wstrb,
            err_bad_addr,
            err_unaligned,
            err_incomplete,
            any_error,
            pending,
            ~pending
        };
        ADDR_CAP:    csr_rdata = CAP_IQP1;
        default:     csr_rdata = 32'd0;
    endcase
end

integer d;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (d = 0; d < 4; d = d + 1)
            data_reg[d] <= 32'd0;
        wstrb_reg      <= 16'd0;
        iq_addr_reg    <= 32'd0;
        stage_valid    <= 6'd0;
        pending        <= 1'b0;
        pending_data   <= 128'd0;
        pending_wstrb  <= 16'd0;
        pending_addr   <= 32'd0;
        commit_count   <= 16'd0;
        err_incomplete <= 1'b0;
        err_unaligned  <= 1'b0;
        err_bad_addr   <= 1'b0;
        err_zero_wstrb <= 1'b0;
    end else begin
        if (pending && out_ready) begin
            pending      <= 1'b0;
            commit_count <= commit_count + 1'b1;
        end

        if (clear_error_req) begin
            err_incomplete <= 1'b0;
            err_unaligned  <= 1'b0;
            err_bad_addr   <= 1'b0;
            err_zero_wstrb <= 1'b0;
        end

        if (clear_staging_req) begin
            stage_valid <= 6'd0;
            wstrb_reg   <= 16'd0;
            iq_addr_reg <= 32'd0;
        end

        if (write_accept) begin
            case (in_addr[11:0])
                ADDR_DATA0: begin
                    data_reg[0]  <= merge_wstrb32(data_reg[0], in_word, in_word_strb);
                    stage_valid[0] <= |in_word_strb;
                end
                ADDR_DATA1: begin
                    data_reg[1]  <= merge_wstrb32(data_reg[1], in_word, in_word_strb);
                    stage_valid[1] <= |in_word_strb;
                end
                ADDR_DATA2: begin
                    data_reg[2]  <= merge_wstrb32(data_reg[2], in_word, in_word_strb);
                    stage_valid[2] <= |in_word_strb;
                end
                ADDR_DATA3: begin
                    data_reg[3]  <= merge_wstrb32(data_reg[3], in_word, in_word_strb);
                    stage_valid[3] <= |in_word_strb;
                end
                ADDR_WSTRB: begin
                    wstrb_reg <= merge_wstrb32({16'd0, wstrb_reg}, in_word,
                                               in_word_strb);
                    stage_valid[4] <= |in_word_strb;
                end
                ADDR_IQADDR: begin
                    iq_addr_reg <= merge_wstrb32(iq_addr_reg, in_word, in_word_strb);
                    stage_valid[5] <= |in_word_strb;
                end
                default: ;
            endcase
        end

        if (commit_req) begin
            if (commit_ok) begin
                pending       <= 1'b1;
                pending_data  <= {data_reg[3], data_reg[2], data_reg[1], data_reg[0]};
                pending_wstrb <= wstrb_reg;
                pending_addr  <= iq_addr_reg;
                stage_valid   <= 6'd0;
            end else begin
                if (!stage_complete)
                    err_incomplete <= 1'b1;
                if (!addr_aligned)
                    err_unaligned <= 1'b1;
                if (!addr_in_iq_window)
                    err_bad_addr <= 1'b1;
                if (wstrb_reg == 16'h0000)
                    err_zero_wstrb <= 1'b1;
            end
        end
    end
end

endmodule
