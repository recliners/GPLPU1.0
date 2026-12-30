// Include rounding mode and exception flag definitions
`include "fp32_defines.vh"

module fp16tofp32_multiplier  #(
    parameter IEEE_754 = 1
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_i,
    input  wire [2:0]  rounding_mode,  // Rounding mode: 000=RNE, 001=RTZ, 010=RDN, 011=RUP, 100=RMM
    input  wire [15:0] a,
    input  wire [15:0] b,
    output wire         valid_o,
    output wire  [31:0] result,
    output wire  [4:0]  exception_flags  // Exception flags: [0]=Invalid, [1]=DivZero, [2]=Overflow, [3]=Underflow, [4]=Inexact
);

`ifdef USE_XILINX_FP16MUL

    wire [31:0] a_fp32;
    wire [31:0] b_fp32;

    // Even the smallest nonzero half is a normal FP32 number (2^-24).
    fp16_to_fp32 widen_a (.fp16_in(a), .fp32_out(a_fp32));
    fp16_to_fp32 widen_b (.fp16_in(b), .fp32_out(b_fp32));

    wire m_axis_result_tvalid;
    wire [31:0] m_axis_result_tdata;

    floating_point_Mul_FP32_L3_FP16MUL u_fp32_mul_ip (
        .aclk(clk),
        .aresetn(rst_n),
        .s_axis_a_tvalid(valid_i),
        .s_axis_a_tdata(a_fp32),
        .s_axis_b_tvalid(valid_i),
        .s_axis_b_tdata(b_fp32),
        .m_axis_result_tvalid(m_axis_result_tvalid),
        .m_axis_result_tdata(m_axis_result_tdata)
    );

    // Xilinx FP IP 是自由流水核（NonBlocking、无 ACLKEN）：m_axis_result_tdata
    // 不随 tvalid 保持，tvalid 过后会被后续无效输入（wrapper 已把输入门控成 0）
    // 算出的 +0.0 覆盖。fp16mul.v 按固定 4 拍（compute_valid_r[3]）采样 result，
    // 因此这里补 2 拍 pad：IP C_Latency=2 + pad 2 = 4，与 `else 手写分支的
    // 4 级流水对齐（做法同 fpmul.v 的 w_fp32_ip_tdata_q1/q2；
    // 若重生成 IP 改 C_Latency，pad 级数必须跟着改）。
    reg        v_q1, v_q2;
    reg [31:0] d_q1, d_q2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_q1 <= 1'b0;
            v_q2 <= 1'b0;
            d_q1 <= 32'b0;
            d_q2 <= 32'b0;
        end else begin
            v_q1 <= m_axis_result_tvalid;
            v_q2 <= v_q1;
            d_q1 <= m_axis_result_tdata;
            d_q2 <= d_q1;
        end
    end

    wire        result_is_nan = (d_q2[30:23] == 8'hFF) && (d_q2[22:0] != 23'd0);

    assign valid_o = v_q2;
    assign result = result_is_nan ? 32'h7FFFFFFF : d_q2;
    assign exception_flags = 5'b0;

`else

    // A finite nonzero half product has at most 22 significant bits and
    // unbiased exponent -48..31. It fits exactly in FP32 for every
    // rounding_mode, including products of two half subnormals.
    wire [4:0] ea = a[14:10];
    wire [4:0] eb = b[14:10];
    wire [4:0] effective_a = (ea == 0) ? 5'd1 : ea;
    wire [4:0] effective_b = (eb == 0) ? 5'd1 : eb;

    // Preserve the legacy non-IEEE policy, including the minimum normal.
    localparam [14:0] ZERO_LIMIT = (IEEE_754 == 1) ? 15'h0000 : 15'h0400;
    wire zero = (a[14:0] <= ZERO_LIMIT) || (b[14:0] <= ZERO_LIMIT);
    wire inf  = (a[14:0] == 15'h7c00) || (b[14:0] == 15'h7c00);
    wire invalid = (a[14:0] > 15'h7c00) || (b[14:0] > 15'h7c00) ||
                   (zero && inf);

    reg [3:0] valid_q;
    reg [10:0] sig_a_q, sig_b_q;
    reg [21:0] product_q, coarse_q;
    reg [7:0] exp1, exp2, exp3;
    reg [3:0] meta1, meta2, meta3;
    wire sign3, invalid3, zero3, inf3;
    assign {sign3, invalid3, zero3, inf3} = meta3;

    // Normalize in two steps to avoid a serial priority encoder and
    // a full variable shift on the same path.
    wire sh16 = ~|product_q[21:6];
    wire [21:0] n16 = sh16 ? product_q << 16 : product_q;
    wire sh8 = ~|n16[21:14];
    wire [21:0] n8 = sh8 ? n16 << 8 : n16;
    wire sh4 = ~|n8[21:18];
    wire [21:0] n4 = sh4 ? n8 << 4 : n8;

    wire sh2 = ~|coarse_q[21:20];
    wire [21:0] n2 = sh2 ? coarse_q << 2 : coarse_q;
    wire sh1 = ~n2[21];
    wire [20:0] fraction = sh1 ? {n2[19:0], 1'b0} : n2[20:0];
    wire [7:0] exponent = exp3 - {6'd0, sh2, sh1};

    reg [31:0] result_q;
    reg invalid_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_q <= 4'b0;
            sig_a_q <= 11'd0;
            sig_b_q <= 11'd0;
            product_q <= 22'd0;
            coarse_q <= 22'd0;
            exp1 <= 8'd0;
            exp2 <= 8'd0;
            exp3 <= 8'd0;
            meta1 <= 4'd0;
            meta2 <= 4'd0;
            meta3 <= 4'd0;
            result_q <= 32'd0;
            invalid_q <= 1'b0;
        end else begin
            valid_q <= {valid_q[2:0], valid_i};
            if (valid_i) begin
                sig_a_q <= {|ea, a[9:0]};
                sig_b_q <= {|eb, b[9:0]};
                // Bias 127 - 2*15, plus one if product bit 21 is set.
                exp1 <= 8'd98 + {3'd0, effective_a} + {3'd0, effective_b};
                meta1 <= {a[15] ^ b[15], invalid, zero, inf};
            end
            if (valid_q[0]) begin
                product_q <= sig_a_q * sig_b_q;
                exp2 <= exp1;
                meta2 <= meta1;
            end
            if (valid_q[1]) begin
                coarse_q <= n4;
                exp3 <= exp2 - {3'd0, sh16, sh8, sh4, 2'd0};
                meta3 <= meta2;
            end
            if (valid_q[2]) begin
                invalid_q <= invalid3;
                if (invalid3)
                    result_q <= 32'h7fffffff;
                else if (zero3)
                    result_q <= {sign3, 31'd0};
                else if (inf3)
                    result_q <= {sign3, 8'hff, 23'd0};
                else
                    result_q <= {sign3, exponent, fraction, 2'd0};
            end
        end
    end

    assign valid_o = valid_q[3];
    assign result = result_q;
    assign exception_flags = {4'b0, invalid_q};

`endif

endmodule
