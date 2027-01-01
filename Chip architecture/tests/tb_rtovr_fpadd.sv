`timescale 1ns/1ps
// Use the default registered RtoVR outputs with dense and sparse masks.
module tb_rtovr_fpadd;
    reg clk=0, rst_n=0;
    reg [279:0] routes=0;
    reg [9:0] ctrl=0;
    reg [127:0] vin0, vin1;
    wire [127:0] a, b, result, status;
    wire [39:0] flags;
    wire [9:0] forwarded;
    RtoVR router (
        .clk(clk), .rst_n(rst_n), .cru_rtovr(routes),
        .dr_vin0_d(vin0), .dr_vin1_d(vin1),
        .dr_fpadd_d(result), .dr_fpadd_st(status),
        .dvr_fpadd_s0(a), .dvr_fpadd_s1(b)
    );
    fp_adder dut(clk, rst_n, a, b, ctrl, 3'd0, result, status, flags, forwarded);
    task tick;
        begin
            #5 clk=1;
            #5 clk=0;
            routes=0;
            ctrl=0;
        end
    endtask
    initial begin
        tick();
        rst_n=1;
        vin0={4{32'h3f800000}};
        vin1={4{32'h40000000}};
        routes[5*7 +: 7]={6'd11,1'b1};
        routes[6*7 +: 7]={6'd12,1'b1};
        tick();
        if (a !== vin0 || b !== vin1) $fatal(1,"VIN routing");

        // 1+2, compare the two operands, then feed the result back
        // through source 4 while the second operand holds.
        ctrl=10'h00f;
        repeat (3) tick();
        if (result !== 0 || status !== 0) $fatal(1,"Early commit");
        tick();
        if (result !== {4{32'h40400000}} || status !== {4{32'd1}})
            $fatal(1,"FP32 sum or comparison");
        routes[5*7 +: 7]={6'd4,1'b1};
        tick();
        if (a !== result || b !== vin1) $fatal(1,"Result feedback");
        ctrl=10'h01f;
        repeat (4) tick();
        if (result !== vin0 || status !== {4{32'd4}} || flags !== 0)
            $fatal(1,"FP32 subtraction or comparison");

        // Status source 5 is blocked on this destination in sparse mode.
        routes[5*7 +: 7]={6'd5,1'b1};
        tick();
`ifdef USE_RTOVR_SPARSE_MASK
        if (a !== 0) $fatal(1,"Unmasked status feedback");
`else
        if (a !== status) $fatal(1,"Status feedback");
`endif
        $display("PASS RtoVR to FPADD and back");
        $finish;
    end
endmodule
