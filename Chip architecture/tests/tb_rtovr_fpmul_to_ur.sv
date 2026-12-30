`timescale 1ns/1ps

module tb_rtovr_fpmul_to_ur;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg [279:0] cru_rtovr = 280'b0;
    reg [127:0] dr_fpmul_d = 128'h0123456789abcdef_fedcba9876543210;
    wire [127:0] uvr_wdata_0;
    wire [127:0] uvr_wdata_1;
    wire [127:0] uvr_wdata_2;
    wire [127:0] uvr_wdata_3;

    always #5 clk = ~clk;

    RtoVR dut (
        .clk(clk),
        .rst_n(rst_n),
        .cru_rtovr(cru_rtovr),
        .dr_fpmul_d(dr_fpmul_d),
        .dr_vout0_d(dr_fpmul_d),
        .uvr_wdata_0(uvr_wdata_0),
        .uvr_wdata_1(uvr_wdata_1),
        .uvr_wdata_2(uvr_wdata_2),
        .uvr_wdata_3(uvr_wdata_3)
    );

    initial begin
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        // Outputs 35..38 select source 3 (DR_FPMUL_D), with valid asserted.
        cru_rtovr[35*7 +: 7] <= 7'h07;
        cru_rtovr[36*7 +: 7] <= 7'h07;
        cru_rtovr[37*7 +: 7] <= 7'h07;
        cru_rtovr[38*7 +: 7] <= 7'h07;
        repeat (3) @(posedge clk);
        #1;

`ifdef USE_RTOVR_SPARSE_MASK
        if ({uvr_wdata_3,uvr_wdata_2,uvr_wdata_1,uvr_wdata_0} !== 512'b0)
            $fatal(1, "sparse mode must block direct FPMUL to UR");
        // Drive the same payload through the legal VOUT0 return (source 13).
        cru_rtovr[35*7 +: 28] = {4{7'h1b}};
        @(posedge clk); #1;
`endif
        if (uvr_wdata_0 !== dr_fpmul_d ||
            uvr_wdata_1 !== dr_fpmul_d ||
            uvr_wdata_2 !== dr_fpmul_d ||
            uvr_wdata_3 !== dr_fpmul_d)
            $fatal(1, "FPMUL data did not reach all UR write ports: %032x %032x %032x %032x",
                   uvr_wdata_0, uvr_wdata_1, uvr_wdata_2, uvr_wdata_3);

        $display("PASS: FPMUL data reaches all four UR write ports");
        $finish;
    end
endmodule
