`timescale 1ns / 1ps

// One BMC downstream AXI4/128-bit path to one HBM AXI3/256-bit port.
// The data-width converter preserves the 12-bit BMC route ID on its slave
// side. The protocol converter splits AXI4 bursts that exceed AXI3 limits.
module hbm_axi_path #(
    parameter integer S_ID_WIDTH = 12
)(
    input  wire                       aclk,
    input  wire                       aresetn,

    input  wire [S_ID_WIDTH-1:0]      s_axi_awid,
    input  wire [32:0]                s_axi_awaddr,
    input  wire [7:0]                 s_axi_awlen,
    input  wire [2:0]                 s_axi_awsize,
    input  wire [1:0]                 s_axi_awburst,
    input  wire                       s_axi_awlock,
    input  wire [3:0]                 s_axi_awcache,
    input  wire [2:0]                 s_axi_awprot,
    input  wire                       s_axi_awvalid,
    output wire                       s_axi_awready,
    input  wire [127:0]               s_axi_wdata,
    input  wire [15:0]                s_axi_wstrb,
    input  wire                       s_axi_wlast,
    input  wire                       s_axi_wvalid,
    output wire                       s_axi_wready,
    output wire [S_ID_WIDTH-1:0]      s_axi_bid,
    output wire [1:0]                 s_axi_bresp,
    output wire                       s_axi_bvalid,
    input  wire                       s_axi_bready,
    input  wire [S_ID_WIDTH-1:0]      s_axi_arid,
    input  wire [32:0]                s_axi_araddr,
    input  wire [7:0]                 s_axi_arlen,
    input  wire [2:0]                 s_axi_arsize,
    input  wire [1:0]                 s_axi_arburst,
    input  wire                       s_axi_arlock,
    input  wire [3:0]                 s_axi_arcache,
    input  wire [2:0]                 s_axi_arprot,
    input  wire                       s_axi_arvalid,
    output wire                       s_axi_arready,
    output wire [S_ID_WIDTH-1:0]      s_axi_rid,
    output wire [127:0]               s_axi_rdata,
    output wire [1:0]                 s_axi_rresp,
    output wire                       s_axi_rlast,
    output wire                       s_axi_rvalid,
    input  wire                       s_axi_rready,

    output wire [32:0]                m_axi_awaddr,
    output wire [3:0]                 m_axi_awlen,
    output wire [2:0]                 m_axi_awsize,
    output wire [1:0]                 m_axi_awburst,
    output wire                       m_axi_awvalid,
    input  wire                       m_axi_awready,
    output wire [255:0]               m_axi_wdata,
    output wire [31:0]                m_axi_wstrb,
    output wire                       m_axi_wlast,
    output wire                       m_axi_wvalid,
    input  wire                       m_axi_wready,
    input  wire [1:0]                 m_axi_bresp,
    input  wire                       m_axi_bvalid,
    output wire                       m_axi_bready,
    output wire [32:0]                m_axi_araddr,
    output wire [3:0]                 m_axi_arlen,
    output wire [2:0]                 m_axi_arsize,
    output wire [1:0]                 m_axi_arburst,
    output wire                       m_axi_arvalid,
    input  wire                       m_axi_arready,
    input  wire [255:0]               m_axi_rdata,
    input  wire [1:0]                 m_axi_rresp,
    input  wire                       m_axi_rlast,
    input  wire                       m_axi_rvalid,
    output wire                       m_axi_rready
);

wire [32:0]  dwc_awaddr;
wire [7:0]   dwc_awlen;
wire [2:0]   dwc_awsize;
wire [1:0]   dwc_awburst;
wire [0:0]   dwc_awlock;
wire [3:0]   dwc_awcache;
wire [2:0]   dwc_awprot;
wire [3:0]   dwc_awregion;
wire [3:0]   dwc_awqos;
wire         dwc_awvalid;
wire         dwc_awready;
wire [255:0] dwc_wdata;
wire [31:0]  dwc_wstrb;
wire         dwc_wlast;
wire         dwc_wvalid;
wire         dwc_wready;
wire [1:0]   dwc_bresp;
wire         dwc_bvalid;
wire         dwc_bready;
wire [32:0]  dwc_araddr;
wire [7:0]   dwc_arlen;
wire [2:0]   dwc_arsize;
wire [1:0]   dwc_arburst;
wire [0:0]   dwc_arlock;
wire [3:0]   dwc_arcache;
wire [2:0]   dwc_arprot;
wire [3:0]   dwc_arregion;
wire [3:0]   dwc_arqos;
wire         dwc_arvalid;
wire         dwc_arready;
wire [255:0] dwc_rdata;
wire [1:0]   dwc_rresp;
wire         dwc_rlast;
wire         dwc_rvalid;
wire         dwc_rready;

wire [32:0] protocol_awaddr;
wire [32:0] protocol_araddr;
assign m_axi_awaddr = protocol_awaddr;
assign m_axi_araddr = protocol_araddr;

axi_dwidth_converter_0 u_dwidth_converter (
    .s_axi_aclk(aclk),
    .s_axi_aresetn(aresetn),
    .s_axi_awid(s_axi_awid),
    .s_axi_awaddr(s_axi_awaddr),
    .s_axi_awlen(s_axi_awlen),
    .s_axi_awsize(s_axi_awsize),
    .s_axi_awburst(s_axi_awburst),
    .s_axi_awlock(s_axi_awlock),
    .s_axi_awcache(s_axi_awcache),
    .s_axi_awprot(s_axi_awprot),
    .s_axi_awregion(4'b0),
    .s_axi_awqos(4'b0),
    .s_axi_awvalid(s_axi_awvalid),
    .s_axi_awready(s_axi_awready),
    .s_axi_wdata(s_axi_wdata),
    .s_axi_wstrb(s_axi_wstrb),
    .s_axi_wlast(s_axi_wlast),
    .s_axi_wvalid(s_axi_wvalid),
    .s_axi_wready(s_axi_wready),
    .s_axi_bid(s_axi_bid),
    .s_axi_bresp(s_axi_bresp),
    .s_axi_bvalid(s_axi_bvalid),
    .s_axi_bready(s_axi_bready),
    .s_axi_arid(s_axi_arid),
    .s_axi_araddr(s_axi_araddr),
    .s_axi_arlen(s_axi_arlen),
    .s_axi_arsize(s_axi_arsize),
    .s_axi_arburst(s_axi_arburst),
    .s_axi_arlock(s_axi_arlock),
    .s_axi_arcache(s_axi_arcache),
    .s_axi_arprot(s_axi_arprot),
    .s_axi_arregion(4'b0),
    .s_axi_arqos(4'b0),
    .s_axi_arvalid(s_axi_arvalid),
    .s_axi_arready(s_axi_arready),
    .s_axi_rid(s_axi_rid),
    .s_axi_rdata(s_axi_rdata),
    .s_axi_rresp(s_axi_rresp),
    .s_axi_rlast(s_axi_rlast),
    .s_axi_rvalid(s_axi_rvalid),
    .s_axi_rready(s_axi_rready),
    .m_axi_awaddr(dwc_awaddr),
    .m_axi_awlen(dwc_awlen),
    .m_axi_awsize(dwc_awsize),
    .m_axi_awburst(dwc_awburst),
    .m_axi_awlock(dwc_awlock),
    .m_axi_awcache(dwc_awcache),
    .m_axi_awprot(dwc_awprot),
    .m_axi_awregion(dwc_awregion),
    .m_axi_awqos(dwc_awqos),
    .m_axi_awvalid(dwc_awvalid),
    .m_axi_awready(dwc_awready),
    .m_axi_wdata(dwc_wdata),
    .m_axi_wstrb(dwc_wstrb),
    .m_axi_wlast(dwc_wlast),
    .m_axi_wvalid(dwc_wvalid),
    .m_axi_wready(dwc_wready),
    .m_axi_bresp(dwc_bresp),
    .m_axi_bvalid(dwc_bvalid),
    .m_axi_bready(dwc_bready),
    .m_axi_araddr(dwc_araddr),
    .m_axi_arlen(dwc_arlen),
    .m_axi_arsize(dwc_arsize),
    .m_axi_arburst(dwc_arburst),
    .m_axi_arlock(dwc_arlock),
    .m_axi_arcache(dwc_arcache),
    .m_axi_arprot(dwc_arprot),
    .m_axi_arregion(dwc_arregion),
    .m_axi_arqos(dwc_arqos),
    .m_axi_arvalid(dwc_arvalid),
    .m_axi_arready(dwc_arready),
    .m_axi_rdata(dwc_rdata),
    .m_axi_rresp(dwc_rresp),
    .m_axi_rlast(dwc_rlast),
    .m_axi_rvalid(dwc_rvalid),
    .m_axi_rready(dwc_rready)
);

axi_protocol_converter_hbm u_protocol_converter (
    .aclk(aclk),
    .aresetn(aresetn),
    .s_axi_awaddr(dwc_awaddr),
    .s_axi_awlen(dwc_awlen),
    .s_axi_awsize(dwc_awsize),
    .s_axi_awburst(dwc_awburst),
    .s_axi_awlock(dwc_awlock),
    .s_axi_awcache(dwc_awcache),
    .s_axi_awprot(dwc_awprot),
    .s_axi_awregion(dwc_awregion),
    .s_axi_awqos(dwc_awqos),
    .s_axi_awvalid(dwc_awvalid),
    .s_axi_awready(dwc_awready),
    .s_axi_wdata(dwc_wdata),
    .s_axi_wstrb(dwc_wstrb),
    .s_axi_wlast(dwc_wlast),
    .s_axi_wvalid(dwc_wvalid),
    .s_axi_wready(dwc_wready),
    .s_axi_bresp(dwc_bresp),
    .s_axi_bvalid(dwc_bvalid),
    .s_axi_bready(dwc_bready),
    .s_axi_araddr(dwc_araddr),
    .s_axi_arlen(dwc_arlen),
    .s_axi_arsize(dwc_arsize),
    .s_axi_arburst(dwc_arburst),
    .s_axi_arlock(dwc_arlock),
    .s_axi_arcache(dwc_arcache),
    .s_axi_arprot(dwc_arprot),
    .s_axi_arregion(dwc_arregion),
    .s_axi_arqos(dwc_arqos),
    .s_axi_arvalid(dwc_arvalid),
    .s_axi_arready(dwc_arready),
    .s_axi_rdata(dwc_rdata),
    .s_axi_rresp(dwc_rresp),
    .s_axi_rlast(dwc_rlast),
    .s_axi_rvalid(dwc_rvalid),
    .s_axi_rready(dwc_rready),
    .m_axi_awaddr(protocol_awaddr),
    .m_axi_awlen(m_axi_awlen),
    .m_axi_awsize(m_axi_awsize),
    .m_axi_awburst(m_axi_awburst),
    .m_axi_awlock(),
    .m_axi_awcache(),
    .m_axi_awprot(),
    .m_axi_awqos(),
    .m_axi_awvalid(m_axi_awvalid),
    .m_axi_awready(m_axi_awready),
    .m_axi_wdata(m_axi_wdata),
    .m_axi_wstrb(m_axi_wstrb),
    .m_axi_wlast(m_axi_wlast),
    .m_axi_wvalid(m_axi_wvalid),
    .m_axi_wready(m_axi_wready),
    .m_axi_bresp(m_axi_bresp),
    .m_axi_bvalid(m_axi_bvalid),
    .m_axi_bready(m_axi_bready),
    .m_axi_araddr(protocol_araddr),
    .m_axi_arlen(m_axi_arlen),
    .m_axi_arsize(m_axi_arsize),
    .m_axi_arburst(m_axi_arburst),
    .m_axi_arlock(),
    .m_axi_arcache(),
    .m_axi_arprot(),
    .m_axi_arqos(),
    .m_axi_arvalid(m_axi_arvalid),
    .m_axi_arready(m_axi_arready),
    .m_axi_rdata(m_axi_rdata),
    .m_axi_rresp(m_axi_rresp),
    .m_axi_rlast(m_axi_rlast),
    .m_axi_rvalid(m_axi_rvalid),
    .m_axi_rready(m_axi_rready)
);

endmodule
