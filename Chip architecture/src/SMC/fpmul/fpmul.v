`timescale 1ns / 1ps

// Include rounding mode definitions
`include "fp32_defines.vh"
`include "smi_iq_cru_widths.vh"


module fpmul  #(
    parameter SMC_ID = 0,                // SMC ID for this module
    parameter IEEE_754 = 1
)(
    // 全局信号
    input  wire         clk,
    input  wire         rst_n,

    input  wire [127:0] dvr_fpmul_s0,
    input  wire [127:0] dvr_fpmul_s1,
    input  wire `W_RANGE(`CRU_FPMUL_W)   cru_fpmul,       // micro-instruction
    input  wire [2:0]   i_rounding_mode,  // 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM

    output reg `W_RANGE(`CRU_FPMUL_W)    cru_fpmul_o,
    output  [127:0]     dr_fpmul_d,
    output  [19:0]      o_exception_flags   // Exception flags per lane (flattened 4*5): [4:0]=lane0, [9:5]=lane1, ...
);

    wire [4:0] smc_id_en = cru_fpmul[7:3];
    wire inst_valid = cru_fpmul[0];
    wire inst_valid_eff = inst_valid && (SMC_ID[4:0] <= smc_id_en);
    wire src_precision_is_32b = cru_fpmul[1];
    wire dst_precision_is_32b = cru_fpmul[2];
    wire issue32 = inst_valid_eff && src_precision_is_32b && dst_precision_is_32b;
    wire issue16 = inst_valid_eff && !src_precision_is_32b && !dst_precision_is_32b;

    // Track the selected precision with the data, including bubbles.
    reg [2:0] valid_pipe;
    reg [1:0] format_pipe [0:2];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= 3'b0;
            format_pipe[0] <= 2'b0;
            format_pipe[1] <= 2'b0;
            format_pipe[2] <= 2'b0;
            cru_fpmul_o <= 8'b0;
        end else begin
            valid_pipe <= {valid_pipe[1:0], inst_valid_eff};
            if (inst_valid_eff) format_pipe[0] <= {issue32, issue16};
            if (valid_pipe[0]) format_pipe[1] <= format_pipe[0];
            if (valid_pipe[1]) format_pipe[2] <= format_pipe[1];
            cru_fpmul_o <= cru_fpmul;
        end
    end

    wire [127:0] result_comb;
`ifdef USE_XILINX_FPMUL
    // C_LATENCY=2 plus one lane register and one shared output register.
    // All lane registers use the same delayed issue enable. Only the
    // selected format reaches data_q, which holds on bubbles.
    wire [1:0] format_out = format_pipe[2];
    reg [127:0] data_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) data_q <= 128'd0;
        else if (valid_pipe[2]) data_q <= result_comb;
    end
    assign dr_fpmul_d = data_q;
`else
    // Native lanes already hold their last result. Hold the matching
    // format on bubbles instead of copying the full 128-bit output.
    reg [1:0] format_out;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) format_out <= 2'd0;
        else if (valid_pipe[2]) format_out <= format_pipe[2];
    end
    assign dr_fpmul_d = result_comb;
`endif

    //------------------------------------------------------------------
    // 并行浮点乘法通道生成（Generate 块）
    //------------------------------------------------------------------
    wire [31:0] s0_lane [3:0];
    wire [31:0] s1_lane [3:0];
    wire [31:0] result_32 [3:0];
    wire [15:0] result_16_low [3:0];
    wire [15:0] result_16_high [3:0];
    wire        v_lane_32    [3:0];
    wire        v_lane_16_low    [3:0];
    wire        v_lane_16_high    [3:0];
    wire [4:0]  exception_flags_32 [3:0];
    wire [4:0]  exception_flags_16_low [3:0];
    wire [4:0]  exception_flags_16_high [3:0];
    wire [4:0]  o_exception_flags_arr [3:0];  // internal array, flattened to port

    genvar i;
    generate
        for (i = 0; i < 4; i = i + 1) begin : fpmul_lanes
            
`ifdef USE_XILINX_FPMUL
            // Share operand isolation across formats. Only the chosen
            // precision receives valid on its two streaming inputs.
            assign s0_lane[i] = inst_valid_eff ? dvr_fpmul_s0[i*32 +: 32] : 32'd0;
            assign s1_lane[i] = inst_valid_eff ? dvr_fpmul_s1[i*32 +: 32] : 32'd0;
`else
            assign s0_lane[i] = dvr_fpmul_s0[i*32 +: 32];
            assign s1_lane[i] = dvr_fpmul_s1[i*32 +: 32];
`endif
            // --- 32 位浮点乘法单元实例化 ---
`ifdef USE_XILINX_FPMUL
            wire [31:0] w_fp32_ip_tdata;
            reg [31:0] w_fp32_ip_tdata_q1;
            floating_point_Mul_FP32_L4_FPMUL u_fp32_mul_ip (
                .aclk(clk),
                .aresetn(rst_n),
                .s_axis_a_tvalid(issue32),
                .s_axis_a_tdata(s0_lane[i]),
                .s_axis_b_tvalid(issue32),
                .s_axis_b_tdata(s1_lane[i]),
                .m_axis_result_tvalid(v_lane_32[i]),
                .m_axis_result_tdata(w_fp32_ip_tdata)
            );
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) w_fp32_ip_tdata_q1 <= 32'd0;
                else if (valid_pipe[1]) w_fp32_ip_tdata_q1 <= w_fp32_ip_tdata;
            end
            assign result_32[i] = w_fp32_ip_tdata_q1;
            assign exception_flags_32[i] = 5'b0;
`else
            fp32_multiplier #(.IEEE_754(IEEE_754)) u_fp32_mul (
                .clk    (clk),
                .rst_n  (rst_n),
                .valid_i(issue32),
                .rounding_mode(i_rounding_mode),
                .a      (s0_lane[i]),
                .b      (s1_lane[i]),
                .valid_o(v_lane_32[i]),
                .result (result_32[i]),
                .exception_flags(exception_flags_32[i])
            );
`endif

            // --- 16 位浮点乘法单元实例化 ---

`ifdef USE_XILINX_FPMUL
            wire [15:0] w_fp16_low_ip_tdata;
            reg [15:0] w_fp16_low_ip_tdata_q1;
            floating_point_Mul_FP16_L4_FPMUL u_fp16_mul_low_ip (
                .aclk(clk),
                .aresetn(rst_n),
                .s_axis_a_tvalid(issue16),
                .s_axis_a_tdata(s0_lane[i][15:0]),
                .s_axis_b_tvalid(issue16),
                .s_axis_b_tdata(s1_lane[i][15:0]),
                .m_axis_result_tvalid(v_lane_16_low[i]),
                .m_axis_result_tdata(w_fp16_low_ip_tdata)
            );
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) w_fp16_low_ip_tdata_q1 <= 16'd0;
                else if (valid_pipe[1]) w_fp16_low_ip_tdata_q1 <= w_fp16_low_ip_tdata;
            end
            assign result_16_low[i] = w_fp16_low_ip_tdata_q1;
            assign exception_flags_16_low[i] = 5'b0;
`else
            fp16_multiplier #(.IEEE_754(IEEE_754)) u_fp16_mul_low (
                .clk    (clk),
                .rst_n  (rst_n),
                .valid_i(issue16),
                .rounding_mode(i_rounding_mode),
                .a      (s0_lane[i][15:0]),
                .b      (s1_lane[i][15:0]),
                .valid_o(v_lane_16_low[i]),
                .result (result_16_low[i]),
                .exception_flags(exception_flags_16_low[i])
            );
`endif
            
`ifdef USE_XILINX_FPMUL
            wire [15:0] w_fp16_high_ip_tdata;
            reg [15:0] w_fp16_high_ip_tdata_q1;
            floating_point_Mul_FP16_L4_FPMUL u_fp16_mul_high_ip (
                .aclk(clk),
                .aresetn(rst_n),
                .s_axis_a_tvalid(issue16),
                .s_axis_a_tdata(s0_lane[i][31:16]),
                .s_axis_b_tvalid(issue16),
                .s_axis_b_tdata(s1_lane[i][31:16]),
                .m_axis_result_tvalid(v_lane_16_high[i]),
                .m_axis_result_tdata(w_fp16_high_ip_tdata)
            );
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) w_fp16_high_ip_tdata_q1 <= 16'd0;
                else if (valid_pipe[1]) w_fp16_high_ip_tdata_q1 <= w_fp16_high_ip_tdata;
            end
            assign result_16_high[i] = w_fp16_high_ip_tdata_q1;
            assign exception_flags_16_high[i] = 5'b0;
`else
            fp16_multiplier #(.IEEE_754(IEEE_754)) u_fp16_mul_high (
                .clk    (clk),
                .rst_n  (rst_n),
                .valid_i(issue16),
                .rounding_mode(i_rounding_mode),
                .a      (s0_lane[i][31:16]),
                .b      (s1_lane[i][31:16]),
                .valid_o(v_lane_16_high[i]),
                .result (result_16_high[i]),
                .exception_flags(exception_flags_16_high[i])
            );
`endif

            // Mixed source/destination formats retain the original zero result.
            assign result_comb[i*32 +: 32] =
                format_out[1] ? result_32[i] :
                format_out[0] ? {result_16_high[i], result_16_low[i]} : 32'd0;
            assign o_exception_flags_arr[i] =
                format_out[1] ? exception_flags_32[i] :
                format_out[0] ? (exception_flags_16_high[i] | exception_flags_16_low[i]) : 5'd0;
        end
    endgenerate
    assign o_exception_flags = {o_exception_flags_arr[3], o_exception_flags_arr[2], o_exception_flags_arr[1], o_exception_flags_arr[0]};

endmodule

module fp16_multiplier #(
    parameter IEEE_754 = 1    // IEEE 754 mode
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_i,
    input  wire [2:0]  rounding_mode,  // Rounding mode: 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    input  wire [15:0] a,
    input  wire [15:0] b,
    output wire         valid_o,
    output wire  [15:0] result,
    output wire  [4:0]  exception_flags  // Exception flags: [0]=Invalid, [1]=DivZero, [2]=Overflow, [3]=Underflow, [4]=Inexact
);
    fpmul_core #(.E(5), .F(10), .IEEE_754(IEEE_754)) core (
        .clk(clk), .rst_n(rst_n), .valid_i(valid_i), .rounding_mode(rounding_mode),
        .a(a), .b(b), .valid_o(valid_o), .result(result), .exception_flags(exception_flags)
    );
endmodule

module fp32_multiplier #(
    parameter IEEE_754 = 1    // IEEE 754 mode
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_i,
    input  wire [2:0]  rounding_mode,  // Rounding mode: 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire         valid_o,
    output wire  [31:0] result,
    output wire  [4:0]  exception_flags  // Exception flags: [0]=Invalid, [1]=DivZero, [2]=Overflow, [3]=Underflow, [4]=Inexact
);
    fpmul_core #(.E(8), .F(23), .IEEE_754(IEEE_754)) core (
        .clk(clk), .rst_n(rst_n), .valid_i(valid_i), .rounding_mode(rounding_mode),
        .a(a), .b(b), .valid_o(valid_o), .result(result), .exception_flags(exception_flags)
    );
endmodule

// Native binary16/binary32 multiplier. The two public wrappers above retain
// their original ports, four rising-edge latency and one result per clock.
module fpmul_core #(
    parameter E = 8,
    parameter F = 23,
    parameter IEEE_754 = 1
)(
    input wire clk, rst_n, valid_i,
    input wire [2:0] rounding_mode,
    input wire [E+F:0] a, b,
    output wire valid_o,
    output reg [E+F:0] result,
    output reg [4:0] exception_flags
);
    localparam P = 2*(F+1);
    localparam L = $clog2(P+1);
    localparam D = $clog2(F+3);
    localparam signed [E+1:0] BIAS = (1 << (E-1)) - 1;
    localparam [E+F-1:0] INF = {{E{1'b1}}, {F{1'b0}}};
    localparam [E+F-1:0] MAX_FINITE = INF - 1'b1;
    // Legacy mode also treats the smallest normal input as signed zero.
    localparam [E+F-1:0] ZERO_LIMIT = (IEEE_754 == 1) ? 0 : (1 << F);
    wire [E-1:0] ea = a[E+F-1:F];
    wire [E-1:0] eb = b[E+F-1:F];
    wire [F:0] sig_a = {|ea, a[F-1:0]};
    wire [F:0] sig_b = {|eb, b[F-1:0]};
    wire [E-1:0] effective_a = (ea == 0) ? {{(E-1){1'b0}}, 1'b1} : ea;
    wire [E-1:0] effective_b = (eb == 0) ? {{(E-1){1'b0}}, 1'b1} : eb;
    wire zero = (a[E+F-1:0] <= ZERO_LIMIT) || (b[E+F-1:0] <= ZERO_LIMIT);
    wire inf = (a[E+F-1:0] == INF) || (b[E+F-1:0] == INF);
    wire invalid = (a[E+F-1:0] > INF) || (b[E+F-1:0] > INF) || (zero && inf);

    reg [3:0] valid_q;
    reg [6:0] meta1, meta2, meta3;
    assign valid_o = valid_q[3];

    // 1. Exact product. Assume the leading one is at P-1 for now.
    reg [P-1:0] product1;
    reg signed [E+1:0] exp1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_q <= 4'd0;
            product1 <= 0;
            exp1 <= 0;
            meta1 <= 0;
        end else begin
            valid_q <= {valid_q[2:0], valid_i};
            if (valid_i) begin
                product1 <= sig_a * sig_b;
                exp1 <= $signed({2'b0, effective_a}) + $signed({2'b0, effective_b}) - BIAS + 1'b1;
                meta1 <= {rounding_mode, a[E+F] ^ b[E+F], invalid, zero, inf};
            end
        end
    end

    // 2. Normalize once, retaining the hidden bit, fraction, guard and
    // the OR of all lower bits. Right shifts can never expose lower bits.
    // Combine the zero count and shift. At each step the upper group
    // either contains a one or can be skipped with a constant shift.
    reg [L-1:0] lz;
    reg [P-1:0] normalized;
    integer k;
    always @* begin
        normalized = product1;
        lz = 0;
        for (k=L-1; k>=0; k=k-1) begin
            if (~|(normalized >> (P - (1 << k)))) begin
                normalized = normalized << (1 << k);
                lz[k] = 1'b1;
            end
        end
    end
    reg [F+1:0] sig2;
    reg sticky2;
    reg signed [E+1:0] exp2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sig2 <= 0;
            sticky2 <= 0;
            exp2 <= 0;
            meta2 <= 0;
        end else if (valid_q[0]) begin
            sig2 <= normalized[P-1:F];
            sticky2 <= |normalized[F-1:0];
            exp2 <= exp1 - $signed({1'b0, lz});
            meta2 <= meta1;
        end
    end

    // 3. Align tiny results before rounding. Saturate overshifts so even
    // the smallest nonzero products retain sticky for directed rounding.
    wire tiny = (exp2 <= 0);
    localparam signed [E+1:0] SHIFT_LIMIT = -(F+1);
    wire [D-1:0] shift = !tiny ? 0 : (exp2 <= SHIFT_LIMIT) ? F+2 : 1-exp2;
    wire [F+1:0] aligned = sig2 >> shift;
    wire [F+1:0] discarded_mask = ~({(F+2){1'b1}} << shift);
    reg [E+F-1:0] magnitude3;
    reg overflow3, guard3, sticky3;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            magnitude3 <= 0;
            overflow3 <= 0;
            guard3 <= 0;
            sticky3 <= 0;
            meta3 <= 0;
        end else if (valid_q[1]) begin
            magnitude3 <= {tiny ? {E{1'b0}} : exp2[E-1:0], aligned[F:1]};
            overflow3 <= exp2 >= $signed({2'b00, {E{1'b1}}});
            guard3 <= aligned[0];
            sticky3 <= sticky2 | (|(sig2 & discarded_mask));
            meta3 <= meta2;
        end
    end

    // 4. A single increment handles carries across both the fraction and
    // exponent boundary, including subnormal to minimum normal promotion.
    wire [2:0] mode3;
    wire sign3, invalid3, zero3, inf3;
    assign {mode3, sign3, invalid3, zero3, inf3} = meta3;
    wire lost = guard3 | sticky3;
    reg increment;
    always @* begin
        case (mode3)
            `RM_RTZ: increment = 1'b0;
            `RM_RDN: increment = sign3 && lost;
            `RM_RUP: increment = !sign3 && lost;
            `RM_RMM: increment = guard3;
            default: increment = guard3 && (sticky3 || magnitude3[0]);
        endcase
    end
    wire [E+F-1:0] rounded = magnitude3 + increment;
    wire overflow = overflow3 || (&rounded[E+F-1:F]);
    wire round_to_max = (mode3 == `RM_RTZ) || (mode3 == `RM_RDN && !sign3) ||
                        (mode3 == `RM_RUP && sign3);
    wire subnormal_or_zero = !(|rounded[E+F-1:F]);
    // Preserve FP32's legacy output flush and FP16's gradual output.
    wire flush = (IEEE_754 != 1) && (F == 23) && subnormal_or_zero;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            result <= 0;
            exception_flags <= 0;
        end else if (valid_q[2]) begin
            if (invalid3) begin
                result <= {1'b0, {(E+F){1'b1}}};
                exception_flags <= 5'b00001;
            end else if (zero3 || inf3) begin
                result <= {sign3, inf3 ? INF : {(E+F){1'b0}}};
                exception_flags <= 5'b0;
            end else if (overflow) begin
                result <= {sign3, round_to_max ? MAX_FINITE : INF};
                exception_flags <= 5'b10100;
            end else begin
                result <= {sign3, flush ? {(E+F){1'b0}} : rounded};
                // Underflow is tiny and inexact after rounding.
                exception_flags <= {lost, lost && subnormal_or_zero, 3'd0};
            end
        end
    end
endmodule
