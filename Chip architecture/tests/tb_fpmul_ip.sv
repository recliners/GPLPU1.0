`timescale 1ns/1ps
// Behavioral interface doubles only. Distinct XOR tags detect precision,
// lane and operand mixups. Invalid cycles intentionally corrupt tdata.
`define FPMUL_STUB(NAME, WIDTH, TAG) \
module NAME ( \
    input wire aclk, aresetn, s_axis_a_tvalid, s_axis_b_tvalid, \
    input wire [WIDTH-1:0] s_axis_a_tdata, s_axis_b_tdata, \
    output reg m_axis_result_tvalid, output reg [WIDTH-1:0] m_axis_result_tdata \
); \
    reg v; \
    reg [WIDTH-1:0] payload; \
    always @(posedge aclk) begin \
        if (!aresetn) begin \
            v <= 0; \
            m_axis_result_tvalid <= 0; \
        end else begin \
            if (s_axis_a_tvalid !== s_axis_b_tvalid) $fatal(1, "Unpaired input"); \
            v <= s_axis_a_tvalid; \
            payload <= s_axis_a_tdata ^ s_axis_b_tdata ^ TAG; \
            m_axis_result_tvalid <= v; \
            m_axis_result_tdata <= v ? payload : {WIDTH{1'bx}}; \
        end \
    end \
endmodule
`FPMUL_STUB(floating_point_Mul_FP32_L4_FPMUL, 32, 32'h13579bdf)
`FPMUL_STUB(floating_point_Mul_FP16_L4_FPMUL, 16, 16'h2468)
`undef FPMUL_STUB

module tb_fpmul_ip;
    reg clk=0, rst_n;
    reg [127:0] a, b;
    reg [7:0] ctrl;
    wire [7:0] fwd;
    wire [127:0] data;
    wire [19:0] flags;
    fpmul #(.SMC_ID(3)) dut(clk, rst_n, a, b, ctrl, 3'd0, fwd, data, flags);

    reg [3:0] pending;
    reg [127:0] answers [0:3];
    reg [127:0] expected;
    reg issue;
    integer i, j;
    initial begin
        for (i=0; i<4096; i=i+1) begin
            rst_n=(i%512)!=0;
            a={$random,$random,$random,$random};
            b={$random,$random,$random,$random};
            case (i%8)
                0,2: ctrl=8'h1f;
                1,3: ctrl=8'h19;
                4: ctrl=8'h17; // masked
                5: ctrl=0;
                default: ctrl=$random;
            endcase
            issue=ctrl[0] && ctrl[7:3]>=3;
            #4;
            if ({dut.issue32,dut.issue16} !== {issue && ctrl[2:1]==3,issue && ctrl[2:1]==0})
                $fatal(1, "Issue mismatch at %0d",i);
            clk=1;
            #1;
            pending = rst_n ? {pending[2:0],issue} : 0;
            for (j=3; j>0; j=j-1) answers[j]=answers[j-1];
            case (ctrl[2:1])
                3: answers[0]=a ^ b ^ {4{32'h13579bdf}};
                0: answers[0]=a ^ b ^ {8{16'h2468}};
                default: answers[0]=0;
            endcase
            if (!rst_n) expected=0;
            else if (pending[3]) expected=answers[3];
            if (data !== expected || flags !== 0 || fwd !== (rst_n ? ctrl : 8'd0))
                $fatal(1,"IP alignment at %0d: got %h expected %h",i,data,expected);
            #5 clk=0;
        end
        $display("PASS %0d cycles of FPMUL IP interface alignment", i);
        $finish;
    end
endmodule
