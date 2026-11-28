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
    // v10 (2026-11-02): §30 捕获A 定案 —— rdi_done_dispatch 可先于 dly_queen 首笔
    // outstanding 递增到达（拍级竞速）。旧逻辑在 WAIT_DRAIN 首拍采到 outst==0 即判
    // "已排空"发早产 done：本批一条未执行。早产 done 落在 eid 就位前被 done_match
    // 丢弃 → 真排空无人值守 → DONE 永不发（捕获A 挂死全程）；若晚几拍 eid 已就位
    // 则假 batch_done → 静默数据错误。修复：必须先见过非零 outstanding 才接受 0。
    // 物理约束：credit 回路 ≥100 拍，"首拍即排空"不可能发生，守卫无死锁漏洞。
    reg seen_nonempty;

    // v9 (2026-11-02): WAIT_DRAIN 卡住 = outstanding 未归零（§27 R1 定位）
    (* mark_debug = "true", keep = "true" *) wire dbg_lsu_state;
    assign dbg_lsu_state = state;

    always @(posedge clk) begin
        if (!rst_n) begin
            state         <= IDLE;
            rdi_done_out  <= 1'b0;
            seen_nonempty <= 1'b0;
        end else begin
            rdi_done_out <= 1'b0;
            case (state)
                IDLE: begin
                    seen_nonempty <= 1'b0;
                    if (rdi_done_dispatch)
                        state <= WAIT_DRAIN;
                end
                WAIT_DRAIN: begin
                    if (outstanding_inst_num != 2'd0)
                        seen_nonempty <= 1'b1;
                    if (seen_nonempty && (outstanding_inst_num == 2'd0)) begin
                        rdi_done_out  <= 1'b1;
                        state         <= IDLE;
                        seen_nonempty <= 1'b0;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end

endmodule
