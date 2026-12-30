`timescale 1ns/1ps
// Exercise all 32 lane positions, both source banks and the DR capture edge.
module tb_fp16mul_array;
    reg clk=0, rst_n=0;
    reg [6:0] load_a=0;
    reg [8:0] load_b=0;
    reg [7:0] op=0;
    reg [511:0] a;
    reg [127:0] b;
    wire [1023:0] data;
    fp16mul dut(
        .clk(clk), .rst_n(rst_n), .i_rounding_mode(3'd0),
        .cru_fp16mul_s0123(load_a), .cru_fp16mul_s4567(load_b), .cru_fp16mul(op),
        .dvr_fp16mul_s0(a[127:0]), .dvr_fp16mul_s1(a[255:128]),
        .dvr_fp16mul_s2(a[383:256]), .dvr_fp16mul_s3(a[511:384]),
        .dvr_fp16mul_s4567(b),
        .dr_fp16mul_d0(data[127:0]), .dr_fp16mul_d1(data[255:128]),
        .dr_fp16mul_d2(data[383:256]), .dr_fp16mul_d3(data[511:384]),
        .dr_fp16mul_d4(data[639:512]), .dr_fp16mul_d5(data[767:640]),
        .dr_fp16mul_d6(data[895:768]), .dr_fp16mul_d7(data[1023:896])
    );

    task tick;
        begin
            #5 clk=1;
            #5 clk=0;
        end
    endtask

    integer bank, lane, row, cycle;
    reg [1023:0] expected=0;
    reg [7:0] exponent;
    initial begin
        tick();
        rst_n=1;
        for (bank=0; bank<2; bank=bank+1) begin
            for (lane=0; lane<32; lane=lane+1)
                a[lane*16 +: 16] = 16'h3c00 + lane + bank*32;
            for (row=0; row<4; row=row+1) begin
                load_a = {5'd0, bank[0], row==0};
                load_b = {5'd0, row[1:0], bank[0], 1'b1};
                // B is a power of two, determined by row and bank.
                for (lane=0; lane<8; lane=lane+1)
                    b[lane*16 +: 16] = (15 + row + bank*4) << 10;
                tick();
            end
        end
        load_a=0;
        load_b=0;
        for (cycle=0; cycle<10; cycle=cycle+1) begin
            op = cycle<4 ? {5'd0, cycle[1:0], 1'b1} : 8'd0;
            tick();
            if (cycle>=4 && cycle<8) begin
                for (lane=0; lane<32; lane=lane+1) begin
                    exponent = 127 + lane/8 + cycle[1]*4;
                    expected[32*lane +: 32] = {1'b0, exponent, 4'd0, cycle[0], lane[4:0], 13'd0};
                end
            end
            if (data !== expected) $fatal(1, "DR mismatch at cycle %0d", cycle);
        end
        $display("PASS 32 FP16 lanes and all four bank combinations");
        $finish;
    end
endmodule
