`timescale 1ns/1ps
// check_fp32_normalizers.py supplies the pre-optimization gold modules.
// Use the widths instantiated by the two adders, including the carry bit.
module tb;
    reg clk=0, rst_n=0;
    reg [52:0] m;
    reg [7:0] e;
    reg s;
    reg [2:0] rm;
    wire [35:0] g5, g8, n5, n8;
    gold_5to1 #(51) a(clk,rst_n,m[50:0],e,s,rm,g5[35:4],g5[3],g5[2],g5[1],g5[0]);
    gold_8to1 #(53) b(clk,rst_n,m,e,s,rm,g8[35:4],g8[3],g8[2],g8[1],g8[0]);
    fp32_normalizer_rounder_5to1 #(51) c(clk,rst_n,m[50:0],e,s,rm,n5[35:4],n5[3],n5[2],n5[1],n5[0]);
    fp32_normalizer_rounder_8to1 #(53) d(clk,rst_n,m,e,s,rm,n8[35:4],n8[3],n8[2],n8[1],n8[0]);
    integer i,j;
    initial begin
        // Directed leading-bit positions and neighbors, then random sums
        // with emphasis on low exponents and cancellation.
        for (i=0; i<60000; i=i+1) begin
            rst_n=(i%10000)!=0;
            e=(i/53)%256;
            s=$random;
            rm=(i/53)%5;
            j=i%53;
            m={$random,$random};
            if(i<5300) begin
                e=(i/265)%5;
                case(i/1325)
                    0:m=53'd1<<j;
                    1:m=(53'd1<<j)-1;
                    2:m=(53'd1<<j)+1;
                    3:m=0;
                endcase
            end else if(i%3!=0) begin
                m=m>>j;
                e=(i%2)?$random:((i/53)%8);
            end
            #5 clk=1;
            #1;
            if ({n5,n8}!== {g5,g8} || (^({n5,n8}))===1'bx)
                $fatal(1,"i=%d m=%h e=%h s=%b rm=%b new=%h/%h old=%h/%h",i,m,e,s,rm,n5,n8,g5,g8);
            #4 clk=0;
        end
        $display("PASS %0d cycles both normalizers",i);
        $finish;
    end
endmodule
