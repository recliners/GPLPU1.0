module ram_wrapper ( // Port declaration
    q,
    addr,
    clk,
    d,
    cen,
    oen,
    bwen,
    wen
);

parameter       ADDR_WIDTH = 13;
parameter       DATA_WIDTH = 128;
parameter       WR_WIDTH   = 128;
output [DATA_WIDTH-1:0]    q;
input  [ADDR_WIDTH-1:0]    addr;
input                      clk;
input  [DATA_WIDTH-1:0]    d;
input                      cen;
input                      oen;
input	                   wen;
input  [WR_WIDTH-1:0]      bwen;



wire  [ADDR_WIDTH-1:0]    ADDR;
wire  [DATA_WIDTH-1:0]    D;
wire                      CEN;
wire                      OEN;
wire	                   WEN;
wire  [WR_WIDTH-1:0]      BWEN;
wire  [DATA_WIDTH-1:0]    Q;

assign ADDR = addr;
assign D = d;
assign CEN = cen;
assign OEN = oen;
assign WEN = wen;
assign BWEN = bwen;
//assign q = scan_mode ? D : Q;
assign q = Q;

`ifndef SRAM 
parameter	ADDR_DEPTH = 2**(ADDR_WIDTH);
    reg  [DATA_WIDTH-1:0] mem [0:ADDR_DEPTH-1];
    reg                   wr_ff;
    reg  [DATA_WIDTH-1:0] d_ff;
    reg  [DATA_WIDTH-1:0] rdat;
    reg  [ADDR_WIDTH-1:0] addr_ff; 
    reg  [WR_WIDTH-1:0]   bw_ff;
    wire [DATA_WIDTH-1:0] wd_ff;
    wire                  bypass;
    integer               ii;
    initial begin
        for (ii = 0; ii < ADDR_DEPTH; ii = ii + 1) mem[ii] = 0;
        rdat = 0;
    end
    
    assign wd_ff  = (d_ff & bw_ff) | (rdat & ~bw_ff);
    assign bypass = (ADDR == addr_ff) && (CEN) && wr_ff;
    // Sim: combinatorial read (0-cycle latency) to match original reg-array behavior
    assign Q      = (CEN && !WEN) ? (bypass ? wd_ff : mem[ADDR]) : rdat;
    // ----------------------------------
    // Write: commit in same cycle (sim) so next-cycle read sees data
    always @(posedge clk)
    begin
        wr_ff   <= (CEN) & (WEN);
        bw_ff   <= BWEN;
        d_ff    <= D;
        addr_ff <= ADDR;
        if (CEN && WEN)
            mem[ADDR] <= (D & BWEN) | (mem[ADDR] & ~BWEN);
    end
   
    // hold rdat when not reading (for Q when CEN=0)
    always @(posedge clk)
    begin
        if (CEN && !WEN)
            rdat <= bypass ? wd_ff : mem[ADDR];
    end
`endif

endmodule
