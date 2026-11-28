`timescale 1ns / 1ps

module add8_comb (
    input  [7:0] src_base,
    input  [3:0] src2,
    input          sign_base,
    input          sign_s2,
    input          i_sign_d,
    input          sub_en,      // 减法使能：1=减法，0=加法
    output [7:0] dst
);
    wire [9:0]         s2_ext;
    wire [9:0]         base_ext;
    wire signed [9:0]  s2_val;
    wire signed [9:0]  base_val;
    wire signed [9:0]  result_signed_real;
    wire signed [7:0]  result_signed;
    wire [7:0]         result_clipped;

    assign s2_ext   = sign_s2   ? {{6{src2[3]}}, src2} : {6'b000000, src2};
    assign base_ext = sign_base ? {{2{src_base[7]}}, src_base} : {2'b00, src_base};
    assign s2_val   = sign_s2   ? $signed(s2_ext) : s2_ext;
    assign base_val = sign_base ? $signed(base_ext) : base_ext;

    // 与既有行为保持一致：sub_en=1 时执行 src2 - src_base；否则执行 src2 + src_base
    assign result_signed_real = sub_en ? (s2_val - base_val) : (s2_val + base_val);
    assign result_signed = result_signed_real[7:0];

    // 保持与原 add8_comb 一致的 8bit 饱和判定逻辑
    assign result_clipped = (!i_sign_d && (result_signed_real[9:8] == 2'b01)) ? 8'hff :
                            (!i_sign_d && (result_signed_real[9:8] == 2'b11)) ? 8'h00 :
                            (!i_sign_d && (result_signed_real[9:8] == 2'b10)) ? 8'h00 :
                            ( i_sign_d && (result_signed_real[9:7] == 3'b110)) ? 8'h80 :
                            ( i_sign_d && (result_signed_real[9:8] == 2'b10)) ? 8'h80 :
                            ( i_sign_d && ((result_signed_real[9:7] == 3'b001) || (result_signed_real[9:8] == 2'b01))) ? 8'h7f :
                            result_signed;
    assign dst = result_clipped;

endmodule