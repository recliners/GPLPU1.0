`timescale 1ns/1ps
// Run from "Chip architecture" with:
// iverilog -g2012 -Isrc/SMC/define -s tb_ur_read -o ur.vvp tests/tb_ur_read.sv src/SMC/user_register/{user_register,bank_sram}.v
// vvp ur.vvp
module tb_ur_read;
    wire [3:0] done;
    genvar i;
    generate
        for (i=0; i<4; i=i+1) begin : configs
            ur_case #(.RD(i%2), .WR(i/2)) test(done[i]);
        end
    endgenerate
    initial begin
        wait (&done);
        $display("PASS UR read routing, bubbles and URA access in four configurations");
        $finish;
    end
    initial #2000 $fatal(1, "Timeout");
endmodule

module ur_case #(parameter RD=0, WR=0)(output reg done);
    reg clk=0, rst_n=0;
    reg [199:0] cru=0;
    reg ura_re=0;
    reg [14:0] ura_addr=0;
    reg [15:0] ura_we=0;
    reg [127:0] ura_data=0;
    wire [127:0] ura_out;
    wire [511:0] data;
    wire [199:0] forwarded;
    localparam [511:0] FIRST = {128'd13,128'd12,128'd11,128'd10};
    localparam [511:0] SECOND = {128'd23,128'd22,128'd21,128'd20};

    user_register #(.SMC_ID(1), .PARAM_UR_RDI_PIPE_CNT(RD),
                    .PARAM_UR_WRI_PIPE_CNT(WR)) dut (
        .i_clk(clk), .i_rst_n(rst_n), .i_cru_ur(cru), .o_cru_ur(forwarded),
        .i_ura_re(ura_re), .i_ura_raddr(ura_addr), .o_ura_rdata(ura_out),
        .i_ura_we(ura_we), .i_ura_waddr(ura_addr), .i_ura_wdata(ura_data),
        .i_uvr_wdata_0(FIRST[127:0]), .i_uvr_wdata_1(FIRST[255:128]),
        .i_uvr_wdata_2(FIRST[383:256]), .i_uvr_wdata_3(FIRST[511:384]),
        .o_ur_rdata_0(data[127:0]), .o_ur_rdata_1(data[255:128]),
        .o_ur_rdata_2(data[383:256]), .o_ur_rdata_3(data[511:384])
    );

    task tick(input [511:0] expected);
        begin
            #5 clk=1;
            #1;
            if (data !== expected || forwarded !== (rst_n ? cru : 200'd0))
                $fatal(1, "RD=%d WR=%d t=%t got %h expected %h", RD, WR, $time, data, expected);
            #4 clk=0;
            cru=0;
            ura_we=0;
            ura_re=0;
        end
    endtask

    task read_four(input high_bank, input [4:0] mask);
        integer j;
        begin
            for (j=0; j<4; j=j+1)
                cru[132+17*j +: 17] = {mask, 8'd7, high_bank, j[1:0], 1'b1};
        end
    endtask

    integer k;
    initial begin
        done=0;
        tick(0);
        rst_n=1;
        for (k=0; k<4; k=k+1)
            cru[33*k +: 33] = {5'd1, 16'hffff, 8'd7, k[2:0], 1'b1};
        tick(0);
        tick(0);
        // Write a distinct value in another row of every bank via URA.
        for (k=0; k<8; k=k+1) begin
            ura_we=16'hffff;
            ura_addr={k[2:0], 8'd8, 4'd0};
            ura_data=128'd100+k;
            tick(0);
        end
        for (k=4; k<8; k=k+1) begin
            ura_we=16'hffff;
            ura_addr={k[2:0], 8'd7, 4'd0};
            ura_data=128'd16+k;
            tick(0);
        end

        read_four(0, 1);
        tick(RD ? 0 : FIRST);
        read_four(1, 1);
        tick(RD ? FIRST : SECOND);
        read_four(0, 0); // masked off
        tick(SECOND);
        tick(SECOND);
        for (k=0; k<8; k=k+1) begin
            ura_re=1;
            ura_addr={k[2:0], 8'd8, 4'd0};
            tick(SECOND);
            if (ura_out !== 128'd100+k)
                $fatal(1, "RD=%d WR=%d stale URA read in bank %d", RD, WR, k);
        end
        read_four(0, 1);
        tick(RD ? SECOND : FIRST);
        rst_n=0;
        tick(0);
        rst_n=1;
        tick(0);
        done=1;
    end
endmodule
