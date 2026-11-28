`timescale 1ns/1ps

module tb_rtovr_all_active_routes;
    localparam integer NUM_INPUTS = 64;
    localparam integer NUM_OUTPUTS = 40;
    localparam integer ACTIVE_INPUTS = 34;
    localparam integer ACTIVE_OUTPUTS = 39;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg [279:0] cru_rtovr = 280'b0;
    reg [NUM_INPUTS*128-1:0] input_pattern = {NUM_INPUTS*128{1'b0}};
    integer src;
    integer out_idx;

    always #5 clk = ~clk;

    RtoVR dut (
        .clk(clk),
        .rst_n(rst_n),
        .cru_rtovr(cru_rtovr)
    );

    initial begin
        for (src = 0; src < NUM_INPUTS; src = src + 1)
            input_pattern[src*128 +: 128] = {96'h0, 16'h5a5a, src[15:0]};

        // Isolate and exhaustively test the routing/mask fabric itself.
        force dut.input_array_comb = input_pattern;

        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        for (src = 0; src < ACTIVE_INPUTS; src = src + 1) begin
            for (out_idx = 0; out_idx < ACTIVE_OUTPUTS; out_idx = out_idx + 1)
                cru_rtovr[out_idx*7 +: 7] = (src << 1) | 1;

            repeat (3) @(posedge clk);
            #1;

            for (out_idx = 0; out_idx < ACTIVE_OUTPUTS; out_idx = out_idx + 1) begin
                if (dut.output_array_pipe[out_idx*128 +: 128] !==
                    input_pattern[src*128 +: 128])
                    $fatal(1, "route blocked: source=%0d output=%0d actual=%032x expected=%032x",
                           src, out_idx,
                           dut.output_array_pipe[out_idx*128 +: 128],
                           input_pattern[src*128 +: 128]);
            end
        end

        $display("PASS: all %0d active RtoVR routes are enabled",
                 ACTIVE_INPUTS * ACTIVE_OUTPUTS);
        $finish;
    end
endmodule
