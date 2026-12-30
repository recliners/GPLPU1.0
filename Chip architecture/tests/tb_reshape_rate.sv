`timescale 1ns/1ps
// Unit-level scoreboard for dense, one-beat rows with arbitrary tail lengths.
// Check output data and sidebands, including the last partial word.
module tb_reshape_rate;
  reg clk=0,rst_n=0,go=0,sv=0,sl=0,mr=1;
  always #5 clk=~clk;
  reg [1:0] dtype;
  reg [7:0] rin,rout;
  reg [127:0] sd;
  reg [15:0] sk;
  wire sr,mv,ml,done;
  wire [127:0] md;
  wire [15:0] mk;
  wire [1:0] mt;
  ds_reshape_engine dut(.clk(clk),.rst_n(rst_n),.inst_fire(go),.data_type(dtype),
    .r_in_cnt(rin),.r_out_cnt(rout),.s_tdata(sd),.s_tkeep(sk),.s_tvalid(sv),
    .s_tready(sr),.s_tlast(sl),.s_tid(2'd1),.m_tdata(md),.m_tvalid(mv),.m_tready(mr),
    .m_tlast(ml),.m_tkeep(mk),.m_tid(mt),.done(done));
  integer d,a,b,n=0,seed=12345;
  task tick; begin @(negedge clk); end endtask
  task run_frame(input integer fmt,ri,ro,rows,stalls);
    integer i,iw,ow,nout,k,cycles,first,final_in;
    reg [65535:0] stream;
    reg [127:0] expected,previous;
    reg [15:0] keep;
    reg paused;
    begin
      dtype=fmt; rin=ri; rout=ro; iw=ri*(4<<fmt); ow=ro*(4<<fmt); nout=(rows*ri+ro-1)/ro;
      if(rows*iw>65536) $fatal(1,"test configuration");
      stream=0; go=1; tick; go=0;
      sk=16'hffff >> (16-((iw+7)/8)); keep=16'hffff >> (16-((ow+7)/8));
      i=0; k=0; first=0; cycles=0; paused=0; final_in=0;
      while(k<nout && cycles<10000) begin
        if(!sv && i<rows && (stalls!=2 || ($random(seed)&3)!=0)) begin
          sd={$random(seed),$random(seed),$random(seed),$random(seed)};
          sd=sd & ({128{1'b1}} >> (128-iw));
          stream[i*iw +: 128]=sd;
          sv=1; sl=(i==rows-1);
        end
        mr=stalls ? (($random(seed)&3)!=0) : 1; #1;
        cycles=cycles+1;
        if(sv && sr) begin
          i=i+1;
          if(sl) final_in=cycles;
        end
        if(paused && (!mv || md!==previous)) $fatal(1,"data changed while stalled");
        if(mv) begin
          if(k==nout-1 && (rows*ri)%ro!=0)
            keep=16'hffff >> (16-((((rows*ri)%ro)*(4<<fmt)+7)/8));
          expected=stream[k*ow +: 128] & ({128{1'b1}} >> (128-ow));
          if(md!==expected || mk!==keep || mt!==1 || ml!==(k==nout-1))
            $fatal(1,"case %0d fmt=%0d in=%0d out=%0d beat=%0d got=%h expected=%h",n,fmt,ri,ro,k,md,expected);
          if(mr) begin
            if(k==0) first=cycles;
            k=k+1;
          end
        end
        paused=mv && !mr; previous=md;
        if(sv && sr) begin
          tick; sv=0; sl=0;
        end else tick;
      end
      if(i!=rows || k!=nout || done!==1 || mv!==0) $fatal(1,"timeout or frame did not drain");
      if(!stalls && cycles-first+1!=k) $fatal(1,"unexpected output bubble");
      if(!stalls) $display("full width: beats=%0d first=%0d span=%0d last=%0d",k,first-final_in,cycles-first+1,cycles-final_in);
      mr=1; n=n+1;
    end
  endtask
  initial begin
    repeat(3) tick; rst_n=1; tick;
    run_frame(1,16,16,8,0);
    run_frame(1,16,16,128,0);
    for(d=0;d<4;d=d+1)
      for(a=1;a<=(32>>d);a=a+1)
        for(b=1;b<=(32>>d);b=b+1)
          run_frame(d,a,b,b,1);
    for(a=1;a<=16;a=a+1)
      for(b=1;b<=16;b=b+1)
        run_frame(1,a,b,17,1);
    // More than two FIFO wraps, with simultaneous writes, reads and stalls.
    run_frame(1,16,16,400,2);
    run_frame(1,15,7,389,2);
    run_frame(0,27,31,499,2);
    run_frame(2,8,1,360,2);
    $display("PASS %0d frames including 1360 width pairs with randomized backpressure",n);
    $finish;
  end
endmodule
