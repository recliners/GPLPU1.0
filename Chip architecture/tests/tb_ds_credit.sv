`timescale 1ns/1ps
// Eight actual DS instances, wired like aiacc_top_f. Four instructions per
// batch, with partial participation, skewed service, mixed types and ID wrap.
module tb_ds_credit;
    localparam N=8;
    reg clk=0, rst_n=0;
    always #5 clk=~clk;
    reg [38:0] cmd=0;
    wire [38:0] cru [0:N];
    wire [5:0] crd [0:N];
    assign cru[0]=cmd;
    assign crd[N]=0;
    integer cycle=0, sent=0, returned=0, batch, j, k;
    integer done [0:N-1];
    function automatic integer target(input integer idx);
        case (idx%4)
            0: target=7;
            1: target=0;
            2: target=1;
            default: target=7;
        endcase
    endfunction
    function automatic integer required_count(input integer idx,input integer smc);
        integer n;
        begin
            required_count=0;
            for(n=0;n<=idx;n=n+1)
                if(target(n)>=smc) required_count=required_count+1;
        end
    endfunction
    genvar g;
    generate for(g=0;g<N;g=g+1) begin: lanes
        wire ready, valid, last;
        wire [127:0] result;
        reg [7:0] word_in;
        wire allow = ((cycle+g)%5!=0) && (g!=0 || cycle%61>=30)
                                          && (g!=7 || cycle%97>=40);
        data_shuffle #(.SMC_ID(g)) dut (
            .clk(clk),.rst_n(rst_n),.cru_ds(cru[g]),.cru_ds_o(cru[g+1]),
            .crd_ds(crd[g+1]),.crd_ds_o(crd[g]),
            .axism_s_stb_tvalid(rst_n),.axism_s_stb_tready(ready),
            .axism_s_stb_tdata({120'd0,word_in}),.axism_s_stb_tlast(1'b1),
            .axism_s_stb_tid(2'b01),.axism_s_stb_tkeep(16'd1),.axism_s_stb_tstrb(16'd1),
            .axism_s_ldb_tvalid(1'b0),.axism_s_ldb_tdata(128'b0),.axism_s_ldb_tlast(1'b0),
            .axism_s_ldb_tid(2'b00),.axism_s_ldb_tkeep(16'd0),.axism_s_ldb_tstrb(16'd0),
            .axism_m_stb_tready(1'b1),.axism_m_ldb_tready(allow),
            .axism_m_ldb_tvalid(valid),.axism_m_ldb_tlast(last),.axism_m_ldb_tdata(result)
        );
        always @(posedge clk) begin
            if(!rst_n) begin done[g]<=0; word_in<=1; end
            else begin
                if(ready) word_in<=word_in+1;
                if(valid && allow) begin
                    if(last!==1 || result!==(done[g]+1))
                        $fatal(1,"SMC %0d incorrect output %h at %0d",g,result,done[g]);
                    done[g]<=done[g]+1;
                end
            end
        end
    end endgenerate
    always @(posedge clk) begin
        cycle<=cycle+1;
        if(cycle>5000) $fatal(1,"timeout sent=%0d returned=%0d",sent,returned);
        if(rst_n && crd[0][0]) begin
            if(crd[0]!=={returned[3:0],2'b11} || returned>=sent)
                $fatal(1,"duplicate or out-of-order credit %h for %0d",crd[0],returned);
            for(k=0;k<N;k=k+1)
                if(done[k]<required_count(returned,k)) $fatal(1,"early credit at SMC %0d",k);
            returned<=returned+1;
        end
    end
    initial begin
        repeat(4) @(negedge clk);
        rst_n=1;
        for(batch=0;batch<10;batch=batch+1) begin
            for(j=0;j<4;j=j+1) begin
                cmd={5'd0,sent[3:0],10'd0,8'd1,8'd1,2'b01,(j<2),1'b1};
                cmd[38:34]=target(sent);
                sent=sent+1;
                @(negedge clk);
            end
            cmd=0;
            while(returned<sent) @(negedge clk);
        end
        repeat(30) @(negedge clk);
        for(j=0;j<N;j=j+1)
            if(done[j]!=required_count(39,j)) $fatal(1,"SMC %0d output count",j);
        $display("PASS 40 ordered credits through 8 SMCs with ID wrap and partial participation");
        $finish;
    end
endmodule
