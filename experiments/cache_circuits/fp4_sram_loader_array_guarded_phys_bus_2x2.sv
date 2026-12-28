module matrixflow_fp4_sram_loader_guarded_phys_bus_2x2 (
    input wire ref_clk,
    input wire reset_n,
    input wire config_mode,

    input wire cfg_req00, output wire cfg_ack00,
    input wire [6:0] cfg_addr00, input wire [7:0] cfg_data00,
    input wire cfg_req01, output wire cfg_ack01,
    input wire [6:0] cfg_addr01, input wire [7:0] cfg_data01,
    input wire cfg_req10, output wire cfg_ack10,
    input wire [6:0] cfg_addr10, input wire [7:0] cfg_data10,
    input wire cfg_req11, output wire cfg_ack11,
    input wire [6:0] cfg_addr11, input wire [7:0] cfg_data11,

    input wire [3:0] left0_data, input wire left0_req, output wire left0_ack,
    input wire [3:0] top0_data, input wire top0_req, output wire top0_ack,
    input wire [3:0] left1_data, input wire left1_req, output wire left1_ack,
    input wire [3:0] top1_data, input wire top1_req, output wire top1_ack,

    output wire [3:0] sink_data, output wire sink_req, input wire sink_ack,

    output wire [18:0] sram_addr00, inout wire [7:0] sram_dq00,
    output wire sram_ce_n00, sram_oe_n00, sram_we_n00,
    output wire [18:0] sram_addr01, inout wire [7:0] sram_dq01,
    output wire sram_ce_n01, sram_oe_n01, sram_we_n01,
    output wire [18:0] sram_addr10, inout wire [7:0] sram_dq10,
    output wire sram_ce_n10, sram_oe_n10, sram_we_n10,
    output wire [18:0] sram_addr11, inout wire [7:0] sram_dq11,
    output wire sram_ce_n11, sram_oe_n11, sram_we_n11
);
    wire [6:0] tile_addr00, tile_addr01, tile_addr10, tile_addr11;
    wire [7:0] tile_din00, tile_din01, tile_din10, tile_din11;
    wire [7:0] tile_dout00, tile_dout01, tile_dout10, tile_dout11;
    wire tile_ce_n00, tile_oe_n00, tile_we_n00;
    wire tile_ce_n01, tile_oe_n01, tile_we_n01;
    wire tile_ce_n10, tile_oe_n10, tile_we_n10;
    wire tile_ce_n11, tile_oe_n11, tile_we_n11;
    wire done00, done01, done10, done11;

    matrixflow_sram_completion_guard #(
        .REF_CLK_MHZ(100), .READ_ACCESS_NS(10), .WRITE_CYCLE_NS(10), .GUARD_NS(10)
    ) completion00 (
        .ref_clk(ref_clk), .reset_n(reset_n),
        .request_active_async(~tile_ce_n00), .write_active_async(~tile_we_n00),
        .cycle_done(done00)
    );
    matrixflow_sram_completion_guard #(
        .REF_CLK_MHZ(100), .READ_ACCESS_NS(10), .WRITE_CYCLE_NS(10), .GUARD_NS(10)
    ) completion01 (
        .ref_clk(ref_clk), .reset_n(reset_n),
        .request_active_async(~tile_ce_n01), .write_active_async(~tile_we_n01),
        .cycle_done(done01)
    );
    matrixflow_sram_completion_guard #(
        .REF_CLK_MHZ(100), .READ_ACCESS_NS(10), .WRITE_CYCLE_NS(10), .GUARD_NS(10)
    ) completion10 (
        .ref_clk(ref_clk), .reset_n(reset_n),
        .request_active_async(~tile_ce_n10), .write_active_async(~tile_we_n10),
        .cycle_done(done10)
    );
    matrixflow_sram_completion_guard #(
        .REF_CLK_MHZ(100), .READ_ACCESS_NS(10), .WRITE_CYCLE_NS(10), .GUARD_NS(10)
    ) completion11 (
        .ref_clk(ref_clk), .reset_n(reset_n),
        .request_active_async(~tile_ce_n11), .write_active_async(~tile_we_n11),
        .cycle_done(done11)
    );

    matrixflow_fp4_sram_loader_array_2x2 fabric (
        .reset_n(reset_n), .config_mode(config_mode),
        .cfg_req00(cfg_req00), .cfg_ack00(cfg_ack00), .cfg_addr00(cfg_addr00), .cfg_data00(cfg_data00),
        .cfg_req01(cfg_req01), .cfg_ack01(cfg_ack01), .cfg_addr01(cfg_addr01), .cfg_data01(cfg_data01),
        .cfg_req10(cfg_req10), .cfg_ack10(cfg_ack10), .cfg_addr10(cfg_addr10), .cfg_data10(cfg_data10),
        .cfg_req11(cfg_req11), .cfg_ack11(cfg_ack11), .cfg_addr11(cfg_addr11), .cfg_data11(cfg_data11),
        .left0_data(left0_data), .left0_req(left0_req), .left0_ack(left0_ack),
        .top0_data(top0_data), .top0_req(top0_req), .top0_ack(top0_ack),
        .left1_data(left1_data), .left1_req(left1_req), .left1_ack(left1_ack),
        .top1_data(top1_data), .top1_req(top1_req), .top1_ack(top1_ack),
        .sink_data(sink_data), .sink_req(sink_req), .sink_ack(sink_ack),
        .sram_addr00(tile_addr00), .sram_din00(tile_din00), .sram_dout00(tile_dout00),
        .sram_ce_n00(tile_ce_n00), .sram_oe_n00(tile_oe_n00), .sram_we_n00(tile_we_n00), .sram_done00(done00),
        .sram_addr01(tile_addr01), .sram_din01(tile_din01), .sram_dout01(tile_dout01),
        .sram_ce_n01(tile_ce_n01), .sram_oe_n01(tile_oe_n01), .sram_we_n01(tile_we_n01), .sram_done01(done01),
        .sram_addr10(tile_addr10), .sram_din10(tile_din10), .sram_dout10(tile_dout10),
        .sram_ce_n10(tile_ce_n10), .sram_oe_n10(tile_oe_n10), .sram_we_n10(tile_we_n10), .sram_done10(done10),
        .sram_addr11(tile_addr11), .sram_din11(tile_din11), .sram_dout11(tile_dout11),
        .sram_ce_n11(tile_ce_n11), .sram_oe_n11(tile_oe_n11), .sram_we_n11(tile_we_n11), .sram_done11(done11)
    );

    matrixflow_fp4_async_sram_bus_wrapper bus00 (
        .tile_addr(tile_addr00), .tile_din(tile_din00), .tile_dout(tile_dout00),
        .tile_ce_n(tile_ce_n00), .tile_oe_n(tile_oe_n00), .tile_we_n(tile_we_n00),
        .sram_addr(sram_addr00), .sram_dq(sram_dq00),
        .sram_ce_n(sram_ce_n00), .sram_oe_n(sram_oe_n00), .sram_we_n(sram_we_n00)
    );
    matrixflow_fp4_async_sram_bus_wrapper bus01 (
        .tile_addr(tile_addr01), .tile_din(tile_din01), .tile_dout(tile_dout01),
        .tile_ce_n(tile_ce_n01), .tile_oe_n(tile_oe_n01), .tile_we_n(tile_we_n01),
        .sram_addr(sram_addr01), .sram_dq(sram_dq01),
        .sram_ce_n(sram_ce_n01), .sram_oe_n(sram_oe_n01), .sram_we_n(sram_we_n01)
    );
    matrixflow_fp4_async_sram_bus_wrapper bus10 (
        .tile_addr(tile_addr10), .tile_din(tile_din10), .tile_dout(tile_dout10),
        .tile_ce_n(tile_ce_n10), .tile_oe_n(tile_oe_n10), .tile_we_n(tile_we_n10),
        .sram_addr(sram_addr10), .sram_dq(sram_dq10),
        .sram_ce_n(sram_ce_n10), .sram_oe_n(sram_oe_n10), .sram_we_n(sram_we_n10)
    );
    matrixflow_fp4_async_sram_bus_wrapper bus11 (
        .tile_addr(tile_addr11), .tile_din(tile_din11), .tile_dout(tile_dout11),
        .tile_ce_n(tile_ce_n11), .tile_oe_n(tile_oe_n11), .tile_we_n(tile_we_n11),
        .sram_addr(sram_addr11), .sram_dq(sram_dq11),
        .sram_ce_n(sram_ce_n11), .sram_oe_n(sram_oe_n11), .sram_we_n(sram_we_n11)
    );
endmodule
