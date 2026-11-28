// =============================================================================
// Module: ds_inst_decoder
// Function: Decodes the cru_ds instruction into internal control signals.
// =============================================================================

`timescale 1ns / 1ps

module ds_inst_decoder (
    input  wire                clk,
    input  wire                rst_n,
    
    input  wire [38:0]         cru_ds,
    output wire [38:0]         cru_ds_o,
    input  wire [4:0]          smc_id,

    output wire                inst_fire,
    output wire [32:0]         inst_data  // cru_ds[32:0]，供同周期 issue 用

);

    // cru_ds 布局（与 TB 一致）: [38:34]=smc_id_en, [33:30]=inst_id, [29:25]=t_dim1, [24:20]=t_dim0, [19:12]=r_out, [11:4]=r_in, [3:2]=dtype, [1]=op_type, [0]=vld
    wire        w_vld          = cru_ds[0];
    wire [4:0]  w_smc_id_en    = cru_ds[38:34];
    wire        w_enabled      = w_vld && (w_smc_id_en >= smc_id);

    // 新指令判定：vld 上升沿 或 (vld=1 且整条 payload 与上一拍不同)
    reg [33:0] payload_d1;  // cru_ds[33:0]，上一拍锁存

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            payload_d1 <= 34'b0;
        else
            payload_d1 <= cru_ds[33:0];
    end

    wire new_inst = w_vld && (!payload_d1[0] || (cru_ds[33:0] != payload_d1));
    assign inst_fire = new_inst && w_enabled;
    // 重排为 inst_manager 约定: inst_data[0]=op_type, [4:1]=inst_id, [6:5]=dtype, [14:7]=r_in, [22:15]=r_out, [27:23]=t_dim0, [32:28]=t_dim1
    assign inst_data = { cru_ds[29:25], cru_ds[24:20], cru_ds[19:12], cru_ds[11:4], cru_ds[3:2], cru_ds[33:30], cru_ds[1] };

    reg [38:0] cru_ds_d1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            cru_ds_d1 <= 39'b0;
        else
            cru_ds_d1 <= cru_ds;
    end
    assign cru_ds_o = cru_ds_d1;


endmodule
