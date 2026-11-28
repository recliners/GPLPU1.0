//=========================================================================
// Project:     AIACC
// File:        smi_iq_lsu_complete.v
// Description:
//   Gate rdi_done to smi_ctrl_regs until LSU outstanding_inst_num drains
//   after inst_queen dispatch-done (rdi_done_dispatch).
//=========================================================================
`timescale 1ns/1ps

module smi_iq_lsu_complete (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rdi_done_dispatch,
    input  wire [1:0] outstanding_inst_num,
    output reg        rdi_done_out
);

    localparam IDLE       = 1'b0;
    localparam WAIT_DRAIN = 1'b1;

    reg state;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= IDLE;
            rdi_done_out <= 1'b0;
        end else begin
            rdi_done_out <= 1'b0;
            case (state)
                IDLE: begin
                    if (rdi_done_dispatch)
                        state <= WAIT_DRAIN;
                end
                WAIT_DRAIN: begin
                    if (outstanding_inst_num == 2'd0) begin
                        rdi_done_out <= 1'b1;
                        state        <= IDLE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end

endmodule
