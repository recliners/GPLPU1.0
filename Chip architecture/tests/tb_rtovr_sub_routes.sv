`timescale 1ns/1ps

module tb_rtovr_sub_routes;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg [279:0] cru_rtovr = 280'b0;

    reg [127:0] dr_fpmul_d = 128'h3333333333333333_3333333333333333;
    reg [127:0] dr_fpadd_d = 128'h4444444444444444_4444444444444444;
    reg [127:0] ur_rdata_0 = 128'ha0a0a0a0a0a0a0a0_a0a0a0a0a0a0a0a0;
    reg [127:0] ur_rdata_1 = 128'hb1b1b1b1b1b1b1b1_b1b1b1b1b1b1b1b1;
    reg [127:0] ur_rdata_2 = 128'hc2c2c2c2c2c2c2c2_c2c2c2c2c2c2c2c2;

    reg vin0_select_ur0 = 1'b0;
    wire [127:0] vin0_data = vin0_select_ur0 ? ur_rdata_0 : ur_rdata_2;
    wire [127:0] dvr_fpmul_s0;
    wire [127:0] dvr_fpmul_s1;
    wire [127:0] dvr_fpadd_s0;
    wire [127:0] dvr_fpadd_s1;
    wire [127:0] uvr_wdata_0;

    always #5 clk = ~clk;

    RtoVR dut (
        .clk(clk),
        .rst_n(rst_n),
        .cru_rtovr(cru_rtovr),
        .dr_fpmul_d(dr_fpmul_d),
        .dr_vin0_d(vin0_data),
        .dr_vin1_d(ur_rdata_1),
        .dr_vout0_d(dr_fpadd_d),
        .dr_fpadd_d(dr_fpadd_d),
        .ur_rdata_0(ur_rdata_0),
        .ur_rdata_1(ur_rdata_1),
        .ur_rdata_2(ur_rdata_2),
        .dvr_fpmul_s0(dvr_fpmul_s0),
        .dvr_fpmul_s1(dvr_fpmul_s1),
        .dvr_fpadd_s0(dvr_fpadd_s0),
        .dvr_fpadd_s1(dvr_fpadd_s1),
        .uvr_wdata_0(uvr_wdata_0)
    );

    initial begin
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        // CRU field is {select[5:0], valid}; output N occupies N*7 +: 7.
        cru_rtovr[3*7 +: 7]  <= 7'h41; // UR_RDATA_2 (source 32) -> FPMUL_S0
        cru_rtovr[4*7 +: 7]  <= 7'h3f; // UR_RDATA_1 (source 31) -> FPMUL_S1
        cru_rtovr[5*7 +: 7]  <= 7'h3d; // UR_RDATA_0 (source 30) -> FPADD_S0
        cru_rtovr[6*7 +: 7]  <= 7'h07; // FPMUL_D  (source 3)  -> FPADD_S1
        cru_rtovr[35*7 +: 7] <= 7'h09; // FPADD_D  (source 4)  -> UVR_WDATA_0
        repeat (3) @(posedge clk);
        #1;

`ifdef USE_RTOVR_SPARSE_MASK
        if ({dvr_fpmul_s0,dvr_fpmul_s1,dvr_fpadd_s0,uvr_wdata_0} !== 512'b0 ||
            dvr_fpadd_s1 !== dr_fpmul_d)
            $fatal(1,"sparse direct route mismatch");
        // Model the VIN/VOUT return buses. VIN0 is reused on a later cycle.
        cru_rtovr[3*7 +: 7]  = 7'h17;
        cru_rtovr[4*7 +: 7]  = 7'h19;
        cru_rtovr[5*7 +: 7]  = 7'h17;
        cru_rtovr[35*7 +: 7] = 7'h1b;
        @(posedge clk); #1;
        if (dvr_fpmul_s0 !== ur_rdata_2 || dvr_fpmul_s1 !== ur_rdata_1)
            $fatal(1,"VIN to FPMUL mismatch");
        cru_rtovr[3*7] = 1'b0;
        vin0_select_ur0 = 1'b1;
        @(posedge clk); #1;
        if (dvr_fpmul_s0 !== ur_rdata_2)
            $fatal(1,"inactive FPMUL input did not hold");
`else
        if (dvr_fpmul_s0 !== ur_rdata_2)
            $fatal(1, "UR_RDATA_2 -> FPMUL_S0 blocked: %032x", dvr_fpmul_s0);
        if (dvr_fpmul_s1 !== ur_rdata_1)
            $fatal(1, "UR_RDATA_1 -> FPMUL_S1 blocked: %032x", dvr_fpmul_s1);
`endif
        if (dvr_fpadd_s0 !== ur_rdata_0)
            $fatal(1, "UR_RDATA_0 -> FPADD_S0 blocked: %032x", dvr_fpadd_s0);
        if (dvr_fpadd_s1 !== dr_fpmul_d)
            $fatal(1, "FPMUL_D -> FPADD_S1 blocked: %032x", dvr_fpadd_s1);
        if (uvr_wdata_0 !== dr_fpadd_d)
            $fatal(1, "FPADD_D -> UVR_WDATA_0 blocked: %032x", uvr_wdata_0);

        $display("PASS: SUB routes match the selected configuration");
        $finish;
    end
endmodule
