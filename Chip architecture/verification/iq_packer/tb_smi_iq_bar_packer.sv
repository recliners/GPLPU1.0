`timescale 1ns/1ps

module tb_smi_iq_bar_packer;
    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg rst_n = 1'b0;
    reg in_valid = 1'b0;
    reg [31:0] in_addr = 32'd0;
    reg [127:0] in_wdata = 128'd0;
    reg [15:0] in_wstrb = 16'd0;
    reg in_write = 1'b0;
    wire in_ready;

    wire out_valid;
    wire [31:0] out_addr;
    wire [127:0] out_wdata;
    wire [15:0] out_wstrb;
    wire out_write;
    reg out_ready = 1'b1;
    wire csr_read_hit;
    wire [31:0] csr_rdata;

    integer out_count = 0;
    reg [31:0] seen_addr;
    reg [127:0] seen_data;
    reg [15:0] seen_wstrb;

    smi_iq_bar_packer dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_addr(in_addr),
        .in_wdata(in_wdata), .in_wstrb(in_wstrb),
        .in_write(in_write), .in_ready(in_ready),
        .out_valid(out_valid), .out_addr(out_addr),
        .out_wdata(out_wdata), .out_wstrb(out_wstrb),
        .out_write(out_write), .out_ready(out_ready),
        .csr_read_hit(csr_read_hit), .csr_rdata(csr_rdata)
    );

    always @(posedge clk) begin
        if (out_valid && out_ready) begin
            out_count <= out_count + 1;
            seen_addr <= out_addr;
            seen_data <= out_wdata;
            seen_wstrb <= out_wstrb;
        end
    end

    task automatic write32(input [31:0] addr, input [31:0] data);
        reg [1:0] lane;
        begin
            lane = addr[3:2];
            @(negedge clk);
            in_addr = addr;
            in_wdata = 128'd0;
            in_wdata[lane*32 +: 32] = data;
            in_wstrb = 16'd0;
            in_wstrb[lane*4 +: 4] = 4'hf;
            in_write = 1'b1;
            in_valid = 1'b1;
            while (!in_ready) @(negedge clk);
            @(negedge clk);
            in_valid = 1'b0;
            in_write = 1'b0;
            in_wstrb = 16'd0;
        end
    endtask

    task automatic stage_beat(
        input [31:0] addr,
        input [15:0] strb,
        input [127:0] data
    );
        begin
            write32(32'h0000_0f00, data[31:0]);
            write32(32'h0000_0f04, data[63:32]);
            write32(32'h0000_0f08, data[95:64]);
            write32(32'h0000_0f0c, data[127:96]);
            write32(32'h0000_0f10, {16'd0, strb});
            write32(32'h0000_0f14, addr);
        end
    endtask

    initial begin
        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        stage_beat(32'h0000_1010, 16'hf0ff,
                   128'hddee_ff00_99aa_bbcc_5566_7788_1122_3344);
        write32(32'h0000_0f18, 32'h0000_0001);
        repeat (3) @(posedge clk);

        if (out_count != 1) $fatal(1, "expected one packed output, got %0d", out_count);
        if (seen_addr !== 32'h0000_1010) $fatal(1, "bad addr %h", seen_addr);
        if (seen_data !== 128'hddee_ff00_99aa_bbcc_5566_7788_1122_3344)
            $fatal(1, "bad data %h", seen_data);
        if (seen_wstrb !== 16'hf0ff) $fatal(1, "bad wstrb %h", seen_wstrb);

        // Backpressure: packed valid/data must remain stable and upstream must stall.
        out_ready = 1'b0;
        stage_beat(32'h0000_2020, 16'hffff,
                   128'h0123_4567_89ab_cdef_fedc_ba98_7654_3210);
        write32(32'h0000_0f18, 32'h0000_0001);
        repeat (2) @(posedge clk);
        if (!out_valid || in_ready) $fatal(1, "pending beat did not apply backpressure");
        if (out_addr !== 32'h0000_2020 ||
            out_wdata !== 128'h0123_4567_89ab_cdef_fedc_ba98_7654_3210)
            $fatal(1, "pending beat changed under backpressure");
        @(negedge clk);
        out_ready = 1'b1;
        repeat (3) @(posedge clk);
        if (out_count != 2) $fatal(1, "expected two packed outputs, got %0d", out_count);

        // Native non-packer traffic remains a direct pass-through.
        @(negedge clk);
        in_addr = 32'h0000_0030;
        in_wdata = 128'h55;
        in_wstrb = 16'h000f;
        in_write = 1'b1;
        in_valid = 1'b1;
        @(posedge clk);
        if (!out_valid || out_addr !== 32'h0000_0030) $fatal(1, "pass-through failed");
        @(negedge clk);
        in_valid = 1'b0;
        in_write = 1'b0;
        repeat (2) @(posedge clk);
        if (out_count != 3) $fatal(1, "pass-through was not observed");

        $display("PASS: smi_iq_bar_packer");
        $finish;
    end
endmodule
