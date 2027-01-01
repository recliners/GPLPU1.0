`timescale 1ns/1ps
`include "fp32_defines.vh"

// Shared native binary16/binary32 lane. fp_adder supplies the fourth
// (result) register. Register flags here on the same edge as that result.
module fp_add_core #(
    parameter E = 8,
    parameter F = 23,
    parameter IEEE_754 = 1
)(
    input  wire clk, rst_n, valid,
    input  wire [2:0] mode,
    input  wire [E+F:0] a, b,
    output reg  [E+F:0] sum,
    output reg  [4:0] flags
);
    localparam W = F+4; // hidden bit, fraction, guard, round, sticky
    localparam L = $clog2(W+1);
    localparam [E+F-1:0] INF = {{E{1'b1}}, {F{1'b0}}};
    localparam [E+F-1:0] MAX_FINITE = INF - 1'b1;
    localparam LEGACY = (IEEE_754 != 1);

    // 1. Compare encoded magnitudes before rebiasing exponent zero.
    // The smallest normal and every subnormal have the same scale.
    wire [E+F-1:0] ma = a[E+F-1:0];
    wire [E+F-1:0] mb = b[E+F-1:0];
    wire swap = ma < mb;
    wire sign_a = a[E+F];
    wire sign_b = b[E+F];
    wire subtract = sign_a ^ sign_b;
    wire sign = swap ? sign_b : sign_a;
    wire nan_a = ma > INF;
    wire nan_b = mb > INF;
    wire opposite_inf = (ma == INF) && (mb == INF) && subtract;
    wire invalid = nan_a || nan_b || opposite_inf;
    wire infinity = (ma == INF) || (mb == INF);

    wire [E-1:0] ea = ma[E+F-1:F];
    wire [E-1:0] eb = mb[E+F-1:F];
    wire [E-1:0] scale_a = ea == 0 ? 1 : ea;
    wire [E-1:0] scale_b = eb == 0 ? 1 : eb;
    wire [F:0] sig_a = (LEGACY && ea == 0) ? 0 : {|ea, a[F-1:0]};
    wire [F:0] sig_b = (LEGACY && eb == 0) ? 0 : {|eb, b[F-1:0]};
    wire [F:0] larger = swap ? sig_b : sig_a;
    wire [W-1:0] smaller = {swap ? sig_a : sig_b, 3'b0};
    wire [E-1:0] distance = scale_a >= scale_b ? scale_a-scale_b : scale_b-scale_a;
    wire [L-1:0] shift = distance >= W ? W : distance[L-1:0];
    // Split alignment across stages 1 and 2. The first stage applies
    // multiples of four and folds all discarded bits into sticky.
    wire [L-1:0] coarse = {shift[L-1:2], 2'b00};
    wire [W-1:0] shifted = smaller >> coarse;
    wire sticky = |(smaller & ~({W{1'b1}} << coarse));

    reg [2:0] pending;
    reg [5:0] meta1, meta2, meta3;
    reg [E-1:0] exp1, exp2;
    reg [F:0] large1;
    reg [W-1:0] small1;
    reg sub1;
    reg [1:0] fine1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending <= 0;
            meta1 <= 0;
            exp1 <= 0;
            large1 <= 0;
            small1 <= 0;
            sub1 <= 0;
            fine1 <= 0;
        end else begin
            pending <= {pending[1:0], valid};
            if (valid) begin
                meta1 <= {LEGACY ? `RM_RNE : mode, sign, invalid, infinity};
                exp1 <= swap ? scale_b : scale_a;
                large1 <= larger;
                small1 <= {shifted[W-1:1], shifted[0] | sticky};
                sub1 <= subtract;
                fine1 <= shift[1:0];
            end
        end
    end

    // 2. Magnitude ordering makes subtraction unsigned. Use the same
    // adder for both signs, including pairs of subnormal inputs.
    reg [W:0] raw2;
    wire [W-1:0] fine_shifted = small1 >> fine1;
    wire fine_sticky = |(small1[2:0] & ~(3'b111 << fine1));
    wire [W:0] addend = {1'b0, fine_shifted[W-1:1], fine_shifted[0] | fine_sticky} ^
                        {(W+1){sub1}};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            meta2 <= 0;
            exp2 <= 0;
            raw2 <= 0;
        end else if (pending[0]) begin
            meta2 <= meta1;
            exp2 <= exp1;
            raw2 <= {1'b0, large1, 3'b0} + addend + sub1;
        end
    end

    // 3. Left shift cancellation results only as far as exponent one.
    // A missing hidden bit at that scale denotes a subnormal or zero.
    integer k;
    reg [W-1:0] norm;
    reg [E-1:0] exponent;
    always @* begin
        norm = raw2[W-1:0];
        exponent = exp2;
        for (k=L-1; k>=0; k=k-1) begin
            if (exponent > (1 << k) && ~|(norm >> (W - (1 << k)))) begin
                norm = norm << (1 << k);
                exponent = exponent - (1 << k);
            end
        end
        if (raw2[W]) begin
            norm = {raw2[W:2], |raw2[1:0]};
            exponent = exp2+1'b1;
        end
    end
    reg [E+F-1:0] mag3;
    reg guard3, sticky3;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            meta3 <= 0;
            mag3 <= 0;
            guard3 <= 0;
            sticky3 <= 0;
        end else if (pending[1]) begin
            meta3 <= meta2;
            mag3 <= {norm[W-1] ? exponent : {E{1'b0}}, norm[W-2:3]};
            guard3 <= norm[2];
            sticky3 <= |norm[1:0];
        end
    end

    // Legacy FP32 propagates the selected NaN payload and uses RNE.
    // The default modes use the project's positive all-ones NaN.
    wire [E+F:0] nan_value;
    generate
        if (LEGACY) begin : payload
            wire [F-2:0] bits = nan_a ? a[F-2:0] : b[F-2:0];
            wire snan = (nan_a && !a[F-1]) || (nan_b && !b[F-1]);
            wire [F-2:0] nonzero_bits = (bits == 0) ? 1 : bits;
            reg [F:0] p1, p2, p3;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    p1 <= 0;
                    p2 <= 0;
                    p3 <= 0;
                end else begin
                    if (valid) p1 <= {(nan_a || opposite_inf) ? sign_a : sign_b, !snan, nonzero_bits};
                    if (pending[0]) p2 <= p1;
                    if (pending[1]) p3 <= p2;
                end
            end
            assign nan_value = {p3[F], {E{1'b1}}, p3[F-1:0]};
        end else begin : canonical
            assign nan_value = {1'b0, {(E+F){1'b1}}};
        end
    endgenerate

    // 4. Round once. The increment carries directly into the exponent.
    wire [2:0] mode3;
    wire sign3, invalid3, inf3;
    assign {mode3, sign3, invalid3, inf3} = meta3;
    wire lost = guard3 | sticky3;
    reg increment;
    always @* begin
        case (mode3)
            `RM_RTZ: increment = 1'b0;
            `RM_RDN: increment = sign3 && lost;
            `RM_RUP: increment = !sign3 && lost;
            `RM_RMM: increment = guard3;
            default: increment = guard3 && (sticky3 || mag3[0]);
        endcase
    end
    wire [E+F-1:0] rounded = mag3 + increment;
    wire round_to_max = mode3 == `RM_RTZ || (mode3 == `RM_RDN && !sign3) ||
                        (mode3 == `RM_RUP && sign3);
    reg [4:0] next_flags;
    always @* begin
        next_flags = 5'd0;
        if (invalid3) begin
            sum = nan_value;
            next_flags = 5'b00001;
        end else if (inf3) begin
            sum = {sign3, INF};
        end else if (&rounded[E+F-1:F]) begin
            sum = {sign3, round_to_max ? MAX_FINITE : INF};
            next_flags = 5'b10100;
        end else if (rounded == 0) begin
            sum = 0; // Project convention for exact cancellation and signed zero pairs.
        end else if (LEGACY && !(|rounded[E+F-1:F])) begin
            sum = {sign3, {(E+F){1'b0}}};
            next_flags = 5'b11000;
        end else begin
            sum = {sign3, rounded};
            // Same-format add/sub produces exact multiples of the minimum subnormal.
            next_flags = {lost, 4'b0};
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) flags <= 0;
        else if (pending[2]) flags <= next_flags;
    end
endmodule
