/*****************************************************************************
** Project  :  AIACC NPU                                                     **
******************************************************************************
** File name:  smi_ir.v                                                      **
** Designer :  AI-Assisted                                                   **
******************************************************************************
** Module Description:                                                       **
** SMI_IR (Instruction Recycle) - Outstanding instruction tracking module.    **
** Manages the outstanding count for long-latency instruction channels        **
** (STB, STBAXI, LDB, LDBAXI, DS). Each instance tracks one CRD channel.    **
**                                                                           **
** Key Features:                                                             **
**   - Outstanding instruction counter with backpressure output              **
**   - Per-inst_id bit-vector tracking for error detection                   **
**   - Detects spurious CRD done signals (ERR output)                       **
**   - Parameterized max outstanding depth and inst_id width                 **
**                                                                           **
** Specification Reference:                                                  **
**   AIACC ISA v0.4.9, Section 5.5.2.4 (SMI_IR / SMI-IS)                   **
**   SMI_Design_v0.4.9.md, Section 2.1                                      **
**                                                                           **
******************************************************************************
** Revision        Date            By               Reason                  **
** ------------   ------------   ------------      ------------            **
**     1.0         2026-03-09     AI-Assisted        Creation               **
******************************************************************************
******************************************************************************
** This file has been provided pursuant to a License Agreement containing   **
** restrictions on its use. This data contains valuable trade secrets       **
** and proprietary information of InchiTech and is protected                **
*****************************************************************************/
// $Revision: 1.0 $

`timescale 1ns/1ps

module smi_ir #(
    parameter PARAM_OUTSTANDING_INST_NUM = 4,    // Max outstanding instructions allowed
    parameter PARAM_INST_ID_WIDTH        = 6     // Width of instruction ID field
) (/*AUTOARG*/
/******************************************************** INPUTS **************************************************************/
    input  wire                              clk,
    input  wire                              rst_n,

    // Upstream: Instruction issue from SMI_IQ
    input  wire                              cru_vld,          // Instruction issued valid
    input  wire [PARAM_INST_ID_WIDTH-1:0]    cru_inst_id,      // Instruction ID of issued instruction

    // Downstream: Execution completion from SMC
    input  wire                              crd_done,         // Instruction execution done
    input  wire [PARAM_INST_ID_WIDTH-1:0]    crd_inst_id,      // Instruction ID of completed instruction

/******************************************************** OUTPUTS *************************************************************/
    // Backpressure: Ready to accept new instructions
    output wire                              is_inst_rdy,      // 1 = IQ can issue; 0 = backpressure

    // Error: Anomaly detection
    output reg                               err               // 1 = received done for untracked inst_id
);

// ============================================================================
// Internal Tracking Table (4 entries)
// ============================================================================
reg  [PARAM_INST_ID_WIDTH-1:0] inst_id_table_r [PARAM_OUTSTANDING_INST_NUM-1:0];
reg  [PARAM_OUTSTANDING_INST_NUM-1:0] slot_vld_r;

// ============================================================================
// Backpressure Output
// ============================================================================
// Ready when there is at least one free slot.
assign is_inst_rdy = !(&slot_vld_r);

// Finds the first free slot index (Bitwise Priority Encoder)
wire [1:0] free_slot_idx;
assign free_slot_idx = (!slot_vld_r[0]) ? 2'd0 :
                       (!slot_vld_r[1]) ? 2'd1 :
                       (!slot_vld_r[2]) ? 2'd2 : 2'd3;

// Finds which slot matches the incoming crd_inst_id
wire [PARAM_OUTSTANDING_INST_NUM-1:0] slot_match_vec;
genvar k;
generate
    for (k = 0; k < PARAM_OUTSTANDING_INST_NUM; k = k + 1) begin : gen_match
        assign slot_match_vec[k] = slot_vld_r[k] && (inst_id_table_r[k] == crd_inst_id);
    end
endgenerate

// ============================================================================
// Slot Management Logic
// ============================================================================
integer j;
wire [PARAM_OUTSTANDING_INST_NUM-1:0] next_slot_vld_base;
assign next_slot_vld_base = crd_done ? (slot_vld_r & ~slot_match_vec) : slot_vld_r;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        slot_vld_r <= {PARAM_OUTSTANDING_INST_NUM{1'b0}};
        for (j = 0; j < PARAM_OUTSTANDING_INST_NUM; j = j + 1) begin
            inst_id_table_r[j] <= {PARAM_INST_ID_WIDTH{1'b0}};
        end
    end else begin
        // Atomic Update
        if (cru_vld && is_inst_rdy) begin
            inst_id_table_r[free_slot_idx] <= cru_inst_id;
            slot_vld_r <= next_slot_vld_base | (1 << free_slot_idx);
        end else if (crd_done) begin
            slot_vld_r <= next_slot_vld_base;
        end
    end
end

// ============================================================================
// Error Detection
// ============================================================================
// 1. Spurious CRD: Done arrives for an inst_id that is NOT in the table.
// 2. Illegal Issue: Issue arrives when all slots are full.
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        err <= 1'b0;
    end else begin
        // Case 1: Spurious CRD (no match in any valid slot)
        if (crd_done && (slot_match_vec == 4'd0)) begin
            err <= 1'b1; // Sticky
        end
        // Case 2: Illegal Issue
        if (cru_vld && !is_inst_rdy) begin
            err <= 1'b1; // Sticky
        end
    end
end

endmodule
