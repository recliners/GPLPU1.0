//=========================================================================//
// Project  : int2fp32
// File     : int2fp32.v
// Module   : int2fp32
// Author   : cypher
// Modified : 2025-12-4  
// Version  : 0.28
//=========================================================================//
// Description:
// 32位整数转FP32浮点数转换模块
//
// Features:
// - 支持有符号和无符号整数转换
// - 前导零计数实现归一化
// - IEEE 754 FP32格式输出
//
//=========================================================================//

module int2fp32 (
    input  wire [31:0] i_in,
    input  wire        i_is_signed,
    output wire [31:0] o_out
);
    inttofp_lane u_lane (
        .i_in(i_in), .i_is_signed(i_is_signed),
        .fp32(o_out), .fp16()
    );
endmodule

// Normalize once for both destination formats. Each shift decision also
// supplies one bit of the leading-zero count (including the INT_MIN case).
module inttofp_lane (
    input  wire [31:0] i_in,
    input  wire        i_is_signed,
    output wire [31:0] fp32,
    output wire [15:0] fp16
);
    wire sign_bit = i_is_signed && i_in[31];
    wire [31:0] mag = sign_bit ? (~i_in + 32'd1) : i_in;
    wire zero = (mag == 0);

    wire [4:0] lz;
    assign lz[4] = ~|mag[31:16];
    wire [31:0] s16 = lz[4] ? mag << 16 : mag;
    assign lz[3] = ~|s16[31:24];
    wire [31:0] s8 = lz[3] ? s16 << 8 : s16;
    assign lz[2] = ~|s8[31:28];
    wire [31:0] s4 = lz[2] ? s8 << 4 : s8;
    assign lz[1] = ~|s4[31:30];
    wire [31:0] s2 = lz[1] ? s4 << 2 : s4;
    assign lz[0] = ~s2[31];
    wire [31:0] norm = lz[0] ? s2 << 1 : s2;

    // Round each format directly from the normalized integer, ties to even.
    // Carry from the fraction increments the biased exponent.
    wire inc32 = norm[7] && (norm[8] || (|norm[6:0]));
    wire [7:0] exp32 = 8'd158 - {3'd0, lz};
    wire [30:0] rounded32 = {exp32, norm[30:8]} + {{30{1'b0}}, inc32};
    assign fp32 = zero ? 32'b0 : {sign_bit, rounded32};

    // For magnitudes below 2^16, 15 + floor(log2(mag)) = 30 - lz[3:0].
    // Larger integers overflow. Rounding 65520..65535 also produces infinity.
    wire inc16 = norm[20] && (norm[21] || (|norm[19:0]));
    wire [4:0] exp16 = 5'd30 - {1'b0, lz[3:0]};
    wire [14:0] rounded16 = {exp16, norm[30:21]} + {{14{1'b0}}, inc16};
    assign fp16 = zero ? 16'b0 : {sign_bit, lz[4] ? rounded16 : 15'h7c00};
endmodule
