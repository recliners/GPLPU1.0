`timescale 1ns/1ps
// Directed probes for GPLPU data_shuffle. Drives on falling edges.
// Input A = STB, B = LDB. Output X = STB, Y = LDB.
// Tail credit matches aiacc_top_f. Each scenario starts from reset.
module tb_ds_stream;
  reg clk=0, rst_n=0;
  always #5 clk=~clk;
  reg [38:0] cmd;
  reg av,bv,al,bl,xr,yr;
  reg [1:0] at,bt;
  reg [127:0] ad,bd;
  reg [15:0] ak,bk;
  wire ar,br,xv,yv,xl,yl;
  wire [1:0] xt,yt;
  wire [127:0] xd,yd;
  wire [15:0] xk,yk;
  wire [5:0] credit;
  data_shuffle dut(.clk(clk),.rst_n(rst_n),.cru_ds(cmd),.crd_ds(6'b0),.crd_ds_o(credit),
    .axism_s_stb_tvalid(av),.axism_s_stb_tready(ar),.axism_s_stb_tdata(ad),.axism_s_stb_tid(at),
    .axism_s_stb_tlast(al),.axism_s_stb_tkeep(ak),.axism_s_stb_tstrb(ak),
    .axism_s_ldb_tvalid(bv),.axism_s_ldb_tready(br),.axism_s_ldb_tdata(bd),.axism_s_ldb_tid(bt),
    .axism_s_ldb_tlast(bl),.axism_s_ldb_tkeep(bk),.axism_s_ldb_tstrb(bk),
    .axism_m_stb_tvalid(xv),.axism_m_stb_tready(xr),.axism_m_stb_tdata(xd),.axism_m_stb_tid(xt),
    .axism_m_stb_tlast(xl),.axism_m_stb_tkeep(xk),
    .axism_m_ldb_tvalid(yv),.axism_m_ldb_tready(yr),.axism_m_ldb_tdata(yd),.axism_m_ldb_tid(yt),
    .axism_m_ldb_tlast(yl),.axism_m_ldb_tkeep(yk));
  integer cyc,ni,nx,ny,nc,ne,nlast,tin,tfirst,tend,err,i,wr,ndone;
  reg [127:0] first,last;
  reg [1:0] first_tid;
  reg [15:0] mask,km;
  always @(posedge clk) begin
    if(!rst_n) begin
      cyc=0; ni=0; nx=0; ny=0; nc=0; nlast=0; ne=0; tin=0; tfirst=0; tend=0;
      first=0; last=0; first_tid=0; mask=0; km=0; wr=0; ndone=0;
    end else begin
      cyc=cyc+1;
      if(av && ar) begin ni=ni+1; tin=cyc; end
      if(bv && br) begin ni=ni+1; tin=cyc; end
      if(dut.s_eng_tvalid && dut.s_eng_tready) begin ne=ne+1; mask=dut.s_eng_tkeep; end
      if(dut.u_reshape.fifo_wr) wr=wr+1;
      if(dut.trp_done || (dut.u_inst_mgr.reshape_done_pulse && dut.reshape_busy)) ndone=ndone+1;
      if(credit[1:0]==3) nc=nc+1;
      if((xv && xr)||(yv && yr)) begin
        if(nx+ny==0) begin
          first=(xv && xr)?xd:yd; first_tid=(xv && xr)?xt:yt; tfirst=cyc;
        end
        last=(xv && xr)?xd:yd; km=(xv && xr)?xk:yk;
        tend=cyc;
      end
      if(xv && xr) begin nx=nx+1; if(xl) nlast=nlast+1; end
      if(yv && yr) begin ny=ny+1; if(yl) nlast=nlast+1; end
    end
  end
  task tick; begin @(negedge clk); end endtask
  task reset_dut; begin
    rst_n=0; cmd=0; av=0; bv=0; at=1; bt=1; al=1; bl=1; xr=1; yr=1;
    ad=128'h11; bd=128'h22; ak='1; bk='1;
    repeat(3) tick; rst_n=1; repeat(3) tick;
  end endtask
  task reshape(input [7:0] rin, input [7:0] rout); begin
    cmd={5'd0,4'd0,10'd0,rout,rin,2'b01,2'b01}; tick; cmd=0; repeat(4) tick;
  end endtask
  task transpose(input [4:0] dx, input [4:0] dy); begin
    cmd={5'd0,4'd0,dy,dx,16'd0,2'b01,2'b11}; tick; cmd=0; repeat(4) tick;
  end endtask
  task check_case(input logic good,input string label_text); begin
    if(good===1'b1) $display("PASS %s",label_text);
    else begin err=err+1; $display("FAIL %s",label_text); end
  end endtask
  reg [127:0] held;
  initial #100000 $fatal(1,"timeout");
  initial begin
    err=0;
    reset_dut; reshape(16,16);
    for(i=0;i<8;i=i+1) begin av=1; al=(i==7); ad=i+1; tick; end
    av=0; repeat(70) tick;
    $display("baseline in=%0d out=%0d done=%0d credits=%0d input_last_to_first_out=%0d output_span=%0d",ni,ny,ndone,nc,tfirst-tin,tend-tfirst+1);
    check_case(ni==8 && ny==8 && first==1 && last==8 && nlast==1 && ndone==1,"reshape 8 full beats, endpoints and counts");
    check_case(nc==1,"one credit at chain tail");
    $display("engine keep=%h (input ffff)",mask);
    check_case(mask==16'hffff,"full byte mask");
    reset_dut; at=0; bt=0; av=1; bv=1; tick; av=0; bv=0; repeat(8) tick;
    $display("bypass same dest in=%0d out=%0d first=%h",ni,ny,first[7:0]);
    check_case(ni==ny && ni>0,"bypass conservation for accepted beats");
    reset_dut; reshape(16,16); av=1; bv=1; tick; av=0; bv=0; repeat(45) tick;
    $display("both request engine in=%0d engine_accepted=%0d",ni,ne);
    check_case(ni==ne && ne>0,"engine admission conservation");
    // Keep an engine word stalled while a bypass beat arrives for the same port.
    reset_dut; reshape(16,16); yr=0; av=1; tick; av=0;
    for(i=0;i<45 && !yv;i=i+1) tick;
    bt=0; bv=1; tick; bv=0; repeat(4) tick;
    check_case(yv && yd==8'h11 && yt==1,"stalled engine keeps output ownership");
    yr=1; repeat(6) tick;
    check_case(ny==2 && first==8'h11 && last==8'h22,"delayed bypass forwarded");
    reset_dut; transpose(0,0); at=3; av=1; tick; av=0; repeat(30) tick;
    $display("late data TID=3 out_stb=%0d out_ldb=%0d output_tid=%0d",nx,ny,first_tid);
    check_case(nx==1 && ny==0 && first_tid==3,"transpose destination with delayed input");
    reset_dut; transpose(0,0); av=1; ad=8'h11; tick; ad=8'h22; tick; av=0; repeat(30) tick;
    $display("1x1 transpose accepted=%0d out=%0d data=%h",ni,nx+ny,first[7:0]);
    check_case(ni==1 && first[7:0]==8'h11,"no extra acceptance after last row");
    reset_dut; transpose(1,1); yr=0; xr=0; av=1; al=0; ad=16'h0201; tick;
    al=1; ad=16'h0804; tick; av=0;
    for(i=0;i<25 && !(xv||yv);i=i+1) tick;
    held=xv?xd:yd; repeat(3) tick;
    $display("stalled transpose first=%h after_3=%h",held[15:0],xv?xd[15:0]:yd[15:0]);
    check_case((xv||yv) && held==16'h0401 && (xv?xd:yd)==held,"stable data under stall");
    xr=1; yr=1; repeat(15) tick;
    check_case(ny==2 && first==16'h0401 && last==16'h0802 && nlast==1,"resume after stall");
    // The ISA encodes a dimension of 32 as 31. 32 four-bit elements fit exactly.
    reset_dut;
    cmd={5'd0,4'd0,5'd31,5'd31,16'd0,2'b00,2'b11}; tick; cmd=0; repeat(4) tick;
    for(i=0;i<32;i=i+1) begin av=1; al=(i==31); ad={32{i[3:0]}}; tick; end
    av=0; repeat(1100) tick;
    $display("32x32 INT4 accepted=%0d out=%0d busy=%b",ni,nx+ny,dut.transpose_busy);
    check_case(ni==32 && nx+ny==32 && !dut.transpose_busy &&
               first=={2{64'hfedcba9876543210}} && last==first && nlast==1,"32x32 INT4 dimension");
    // Issue a second transpose when the first (1x1) result is transferred.
    // Its FIFO entry then reaches issue in the cycle of the registered done.
    reset_dut; transpose(0,0); av=1; tick; av=0;
    for(i=0;i<25 && !(xv||yv);i=i+1) tick;
    cmd={5'd0,4'd1,10'd0,16'd0,2'b01,2'b11}; tick; cmd=0;
    $display("simultaneous issue=%b done=%b",dut.u_inst_mgr.can_issue_transpose,dut.u_inst_mgr.transpose_done_pulse);
    repeat(4) tick;
    $display("second transpose inflight=%0d busy=%b",dut.u_inst_mgr.trp_inflight_cnt,dut.transpose_busy);
    check_case(dut.transpose_busy && dut.u_inst_mgr.trp_inflight_cnt==1,"push and pop on same cycle");
    reset_dut; reshape(3,2); av=1; ak=7; ad=24'h030201; tick; av=0; repeat(60) tick;
    $display("3 to 2 beats=%0d final_keep=%h final_data=%h",ny,km,last[15:0]);
    check_case(ny==2 && last==3 && km==1,"preserve partial final beat with tail");
    reset_dut; reshape(1,2); av=1; ak=1; tick; av=0; repeat(60) tick;
    $display("1 to 2 beats=%0d busy=%b",ny,dut.reshape_busy);
    check_case(ny==1 && !dut.reshape_busy,"short frame with tail");
    reset_dut; reshape(16,16);
    for(i=0;i<129;i=i+1) begin av=1; al=(i==128); ad=i+1; #1;
      while(!ar) tick;
      tick;
    end
    av=0; repeat(350) tick;
    $display("129 beats accepted=%0d stored=%0d out=%0d last=%h",ni,wr,ny,last[15:0]);
    check_case(ni==129 && ny==129 && last==129,"129-word frame");
    $display("Unmet checks: %0d.",err);
    if(err!=0) $fatal(1,"DS stream mismatches");
    $display("PASS data_shuffle");
    $finish;
  end
endmodule
