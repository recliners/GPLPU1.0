`timescale 1ns/1ps

module tb_rtovr_all_active_routes;
    localparam integer NUM_INPUTS = 36;
    localparam integer NUM_OUTPUTS = 40;
    localparam integer ACTIVE_INPUTS = 34;
    localparam integer ACTIVE_OUTPUTS = 39;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg [279:0] cru_rtovr = 280'b0;
    reg [NUM_INPUTS*128-1:0] input_pattern = {NUM_INPUTS*128{1'b0}};
    integer src, enabled;
    reg [127:0] expected;

    // Independent routing contract, including reserved selector encodings.
    function automatic allowed(input integer dst, input integer source);
        reg [63:0] routes;
        begin
`ifdef USE_RTOVR_SPARSE_MASK
            case (dst)
                13: routes = 64'h1824;
                14,15,34: routes = 64'h3c0000000;
                16: routes = 64'h7ff;
                17,18: routes = 64'd1 << (dst-17);
                19,20,21,22: routes = 64'h2000 | (64'd1 << (dst-5));
                23: routes = 64'h20002000;
                24,25,26,27,28,29,30,31,32,33: routes = 64'd1 << (dst-6);
                35,36,37,38: routes = 64'h30002000;
                default: routes = 64'h1fdb;
            endcase
`else
            routes = (64'd1 << ACTIVE_INPUTS) - 1;
`endif
            allowed = routes[source];
        end
    endfunction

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

        repeat (2) @(negedge clk);
        rst_n = 1;
        enabled = 0;
        for (src = 0; src < 64; src = src + 1) begin
            for (out_idx = 0; out_idx < ACTIVE_OUTPUTS; out_idx = out_idx + 1)
                cru_rtovr[out_idx*7 +: 7] = {src[5:0], 1'b1};
            @(negedge clk);
            for (out_idx = 0; out_idx < ACTIVE_OUTPUTS; out_idx = out_idx + 1) begin
                expected = 0;
                if (allowed(out_idx, src)) begin
                    enabled = enabled + 1;
                    expected = input_pattern[src*128 +: 128];
                end
                if (dut.output_array_pipe[out_idx*128 +: 128] !== expected)
                    $fatal(1, "route mismatch src=%0d dst=%0d expected=%h got=%h",
                           src, out_idx, expected, dut.output_array_pipe[out_idx*128 +: 128]);
            end
        end
`ifdef USE_RTOVR_SPARSE_MASK
        if (enabled != 204) $fatal(1,"unexpected sparse route count");
`else
        if (enabled != ACTIVE_INPUTS*ACTIVE_OUTPUTS) $fatal(1,"unexpected dense route count");
`endif
        $display("PASS %0d enabled, %0d blocked or reserved",enabled,64*ACTIVE_OUTPUTS-enabled);
        $finish;
    end
endmodule
