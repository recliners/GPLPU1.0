//=========================================================================//
// Project  : int2fp16
// File     : int2fp16.v
// Module   : int2fp16
// Author   : cypher
// Modified : 2025-12-4  
// Version  : 0.28
//=========================================================================//
// Description:
// 16位整数转FP16浮点数转换模块
//
// Features:
// - 支持有符号和无符号整数转换
// - 前导零计数实现归一化
// - IEEE 754 FP16格式输出
//
//=========================================================================//

module int2fp16 (
    input  wire [15:0] i_in,
    input  wire        i_is_signed,
    output wire [15:0] o_out
);
    wire sign_bit = i_is_signed && i_in[15];
    wire [15:0] mag = sign_bit ? (~i_in + 16'd1) : i_in;
    wire [3:0] lz;
    assign lz[3] = ~|mag[15:8];
    wire [15:0] s8 = lz[3] ? mag << 8 : mag;
    assign lz[2] = ~|s8[15:12];
    wire [15:0] s4 = lz[2] ? s8 << 4 : s8;
    assign lz[1] = ~|s4[15:14];
    wire [15:0] s2 = lz[1] ? s4 << 2 : s4;
    assign lz[0] = ~s2[15];
    wire [15:0] norm = lz[0] ? s2 << 1 : s2;

    // Round to nearest even with exponent carry, including overflow to infinity.
    wire inc = norm[4] && (norm[5] || (|norm[3:0]));
    wire [4:0] biased_exp = 5'd30 - {1'b0, lz};
    wire [14:0] rounded = {biased_exp, norm[14:5]} + {{14{1'b0}}, inc};
    assign o_out = (mag == 0) ? 16'b0 : {sign_bit, rounded};
endmodule
