`timescale 1ns/1ps
// The default test checks the production topology. Also exercise a mix of
// registered and bypassed ports and a fully pipelined input stage.
module tb_rtovr_all_active_routes;
    wire [2:0] done;
    rtovr_case #(.CONFIG(0)) normal(done[0]);
    rtovr_case #(.CONFIG(1)) mixed(done[1]);
    rtovr_case #(.CONFIG(2)) staged(done[2]);
    initial begin
        wait (&done);
        $display("PASS RtoVR physical ports, all selectors and three pipeline configurations");
        $finish;
    end
    initial #5000 $fatal(1, "RtoVR timeout");
endmodule

module rtovr_case #(parameter CONFIG=0)(output reg done);
    localparam integer ACTIVE_INPUTS = 34;
    localparam integer ACTIVE_OUTPUTS = 39;
    localparam [35:0] IN_REG = CONFIG == 1 ? 36'h555555555 : 0;
    localparam [39:0] OUT_REG = CONFIG == 1 ? 40'haaaaaaaaaa : 0;
    reg clk=0, rst_n=0;
    reg [279:0] ctrl;
    wire [279:0] forwarded;
    reg [127:0] src [0:33];
    wire [127:0] dst [0:39];
    reg [127:0] previous [0:33];
    reg [127:0] held [0:39];
    integer tick, i, enabled;
    reg [5:0] sel;

    // Independent routing contract, including reserved selector encodings.
    function automatic allowed(input integer dst, input integer source);
        reg [63:0] routes;
        begin
`ifdef USE_RTOVR_SPARSE_MASK
            case (dst)
                13: routes = 64'h1824;
                14,15,34: routes = 64'h3c0000000;
                16: routes = 64'h7ff;
                17,18: routes = 64'd1 << (dst-17);
                19,20,21,22: routes = 64'h2000 | (64'd1 << (dst-5));
                23: routes = 64'h20002000;
                24,25,26,27,28,29,30,31,32,33: routes = 64'd1 << (dst-6);
                35,36,37,38: routes = 64'h30002000;
                default: routes = 64'h1fdb;
            endcase
`else
            routes = (64'd1 << ACTIVE_INPUTS) - 1;
`endif
            allowed = routes[source];
        end
    endfunction

    RtoVR #(
        .INPUT_PIPE_STAGE(CONFIG == 2), .IN_PIPE_EN(IN_REG),
        .OUTPUT_PIPE_STAGE(CONFIG != 1), .OUT_PIPE_EN(OUT_REG)
    ) dut (
        .clk(clk), .rst_n(rst_n), .cru_rtovr(ctrl), .cru_rtovr_o(forwarded),
        .dr_intadd_d0(src[0]),
        .dr_intadd_d1(src[1]),
        .dr_intadd_st(src[2]),
        .dr_fpmul_d(src[3]),
        .dr_fpadd_d(src[4]),
        .dr_fpadd_st(src[5]),
        .dr_fptofp_d(src[6]),
        .dr_inttoint_d(src[7]),
        .dr_fptoint_d(src[8]),
        .dr_inttofp_d(src[9]),
        .dr_logic_d(src[10]),
        .dr_vin0_d(src[11]),
        .dr_vin1_d(src[12]),
        .dr_vout0_d(src[13]),
        .dr_int8tofp16_d0(src[14]),
        .dr_int8tofp16_d1(src[15]),
        .dr_int8tofp16_d2(src[16]),
        .dr_int8tofp16_d3(src[17]),
        .dr_fp16mul_d0(src[18]),
        .dr_fp16mul_d1(src[19]),
        .dr_fp16mul_d2(src[20]),
        .dr_fp16mul_d3(src[21]),
        .dr_fp16mul_d4(src[22]),
        .dr_fp16mul_d5(src[23]),
        .dr_fp16mul_d6(src[24]),
        .dr_fp16mul_d7(src[25]),
        .dr_fp32addtree5to1_d0(src[26]),
        .dr_fp32addtree5to1_d1(src[27]),
        .dr_fp32addtree8to1_d(src[28]),
        .dr_shiftup_d(src[29]),
        .ur_rdata_0(src[30]),
        .ur_rdata_1(src[31]),
        .ur_rdata_2(src[32]),
        .ur_rdata_3(src[33]),
        .dvr_intadd_s0(dst[0]),
        .dvr_intadd_s1(dst[1]),
        .dvr_intadd_s2(dst[2]),
        .dvr_fpmul_s0(dst[3]),
        .dvr_fpmul_s1(dst[4]),
        .dvr_fpadd_s0(dst[5]),
        .dvr_fpadd_s1(dst[6]),
        .dvr_fptofp_s(dst[7]),
        .dvr_inttoint_s(dst[8]),
        .dvr_fptoint_s(dst[9]),
        .dvr_inttofp_s(dst[10]),
        .dvr_logic_s0(dst[11]),
        .dvr_logic_s1(dst[12]),
        .dvr_logic_st(dst[13]),
        .dvr_vin0_s(dst[14]),
        .dvr_vin1_s(dst[15]),
        .dvr_vout0_s(dst[16]),
        .dvr_int8tofp16_s0(dst[17]),
        .dvr_int8tofp16_s1(dst[18]),
        .dvr_fp16mul_s0(dst[19]),
        .dvr_fp16mul_s1(dst[20]),
        .dvr_fp16mul_s2(dst[21]),
        .dvr_fp16mul_s3(dst[22]),
        .dvr_fp16mul_s4567(dst[23]),
        .dvr_fp32addtree5to1_s0(dst[24]),
        .dvr_fp32addtree5to1_s1(dst[25]),
        .dvr_fp32addtree5to1_s2(dst[26]),
        .dvr_fp32addtree5to1_s3(dst[27]),
        .dvr_fp32addtree5to1_s4(dst[28]),
        .dvr_fp32addtree5to1_s5(dst[29]),
        .dvr_fp32addtree5to1_s6(dst[30]),
        .dvr_fp32addtree5to1_s7(dst[31]),
        .dvr_fp32addtree8to1_s0(dst[32]),
        .dvr_fp32addtree8to1_s1(dst[33]),
        .dvr_shiftdn_s(dst[34]),
        .uvr_wdata_0(dst[35]),
        .uvr_wdata_1(dst[36]),
        .uvr_wdata_2(dst[37]),
        .uvr_wdata_3(dst[38]),
        .reserved_out_39(dst[39])
    );

    function automatic [127:0] selected(input integer index);
        integer code;
        begin
            code = ctrl[7*index+1 +: 6];
            selected = 0;
            if (index < ACTIVE_OUTPUTS && code < ACTIVE_INPUTS && allowed(index,code))
                selected = (CONFIG == 2 || IN_REG[code]) ? previous[code] : src[code];
        end
    endfunction

    task check_outputs;
        integer j;
        reg [127:0] expected;
        begin
            for (j=0; j<40; j=j+1) begin
                // Bypassed outputs follow the selector even if valid is low.
                expected = (CONFIG != 1 || OUT_REG[j]) ? held[j] : selected(j);
                if (dst[j] !== expected)
                    $fatal(1, "config=%0d cycle=%0d dst=%0d ctrl=%h expected=%h got=%h",
                           CONFIG,tick,j,ctrl[7*j +: 7],expected,dst[j]);
            end
        end
    endtask

    initial begin
        done = 0;
        enabled = 0;
        for (tick=0; tick<196; tick=tick+1) begin
            rst_n = (tick != 0 && tick != 129);
            for (i=0; i<34; i=i+1) begin
                src[i] = {$random,$random,$random,$random};
                if (!rst_n) previous[i] = 0;
            end
            for (i=0; i<40; i=i+1) begin
                if (!rst_n) held[i] = 0;
                // The first sweep covers every selector for every destination.
                sel = (tick-1 + 13*i) % 64;
                if (tick >= 65) sel = $random;
                ctrl[7*i +: 7] = {sel, (tick < 65) || (($random & 3) != 0)};
                if (tick > 0 && tick < 65 && i < ACTIVE_OUTPUTS && allowed(i,sel))
                    enabled = enabled+1;
            end
            #3;
            if (tick > 0) check_outputs();
            for (i=0; i<40; i=i+1)
                if (rst_n && ctrl[7*i]) held[i] = selected(i);
            clk=1;
            #2;
            if (forwarded !== (rst_n ? ctrl : 280'd0)) $fatal(1, "CRU forwarding");
            if (rst_n)
                for (i=0; i<34; i=i+1) previous[i] = src[i];
            check_outputs();
            #5 clk=0;
        end
`ifdef USE_RTOVR_SPARSE_MASK
        if (enabled != 204) $fatal(1, "unexpected sparse route count");
`else
        if (enabled != ACTIVE_INPUTS*ACTIVE_OUTPUTS) $fatal(1, "unexpected dense route count");
`endif
        $display("config %0d: %0d enabled, %0d blocked or reserved", CONFIG,enabled,64*ACTIVE_OUTPUTS-enabled);
        done=1;
    end
endmodule
