module matrixflow_fp4_sram_loader_array_2x2 (
    input wire reset_n,
    input wire config_mode,

    input wire cfg_req00,
    output wire cfg_ack00,
    input wire [6:0] cfg_addr00,
    input wire [7:0] cfg_data00,

    input wire cfg_req01,
    output wire cfg_ack01,
    input wire [6:0] cfg_addr01,
    input wire [7:0] cfg_data01,

    input wire cfg_req10,
    output wire cfg_ack10,
    input wire [6:0] cfg_addr10,
    input wire [7:0] cfg_data10,

    input wire cfg_req11,
    output wire cfg_ack11,
    input wire [6:0] cfg_addr11,
    input wire [7:0] cfg_data11,

    input wire [3:0] left0_data,
    input wire left0_req,
    output wire left0_ack,
    input wire [3:0] top0_data,
    input wire top0_req,
    output wire top0_ack,
    input wire [3:0] left1_data,
    input wire left1_req,
    output wire left1_ack,
    input wire [3:0] top1_data,
    input wire top1_req,
    output wire top1_ack,

    output wire [3:0] sink_data,
    output wire sink_req,
    input wire sink_ack,

    output wire [6:0] sram_addr00,
    output wire [7:0] sram_din00,
    input wire [7:0] sram_dout00,
    output wire sram_ce_n00, sram_oe_n00, sram_we_n00,
    input wire sram_done00,

    output wire [6:0] sram_addr01,
    output wire [7:0] sram_din01,
    input wire [7:0] sram_dout01,
    output wire sram_ce_n01, sram_oe_n01, sram_we_n01,
    input wire sram_done01,

    output wire [6:0] sram_addr10,
    output wire [7:0] sram_din10,
    input wire [7:0] sram_dout10,
    output wire sram_ce_n10, sram_oe_n10, sram_we_n10,
    input wire sram_done10,

    output wire [6:0] sram_addr11,
    output wire [7:0] sram_din11,
    input wire [7:0] sram_dout11,
    output wire sram_ce_n11, sram_oe_n11, sram_we_n11,
    input wire sram_done11
);
    wire [3:0] q00, q01, q10;
    wire r00, r01, r10;
    wire ack01_left, ack10_top, ack11_left, ack11_top;

    matrixflow_fp4_async_sram_tile_with_loader t00 (
        .reset_n(reset_n), .config_mode(config_mode),
        .config_write_req(cfg_req00), .config_write_ack(cfg_ack00),
        .config_write_addr(cfg_addr00), .config_write_data(cfg_data00),
        .left_data(left0_data), .left_req(left0_req), .left_ack(left0_ack),
        .top_data(top0_data), .top_req(top0_req), .top_ack(top0_ack),
        .sram_addr(sram_addr00), .sram_din(sram_din00), .sram_dout(sram_dout00),
        .sram_ce_n(sram_ce_n00), .sram_oe_n(sram_oe_n00), .sram_we_n(sram_we_n00),
        .sram_cycle_done(sram_done00),
        .out_data(q00), .out_req(r00), .out_ack(ack01_left & ack10_top)
    );

    matrixflow_fp4_async_sram_tile_with_loader t01 (
        .reset_n(reset_n), .config_mode(config_mode),
        .config_write_req(cfg_req01), .config_write_ack(cfg_ack01),
        .config_write_addr(cfg_addr01), .config_write_data(cfg_data01),
        .left_data(q00), .left_req(r00), .left_ack(ack01_left),
        .top_data(top1_data), .top_req(top1_req), .top_ack(top1_ack),
        .sram_addr(sram_addr01), .sram_din(sram_din01), .sram_dout(sram_dout01),
        .sram_ce_n(sram_ce_n01), .sram_oe_n(sram_oe_n01), .sram_we_n(sram_we_n01),
        .sram_cycle_done(sram_done01),
        .out_data(q01), .out_req(r01), .out_ack(ack11_top)
    );

    matrixflow_fp4_async_sram_tile_with_loader t10 (
        .reset_n(reset_n), .config_mode(config_mode),
        .config_write_req(cfg_req10), .config_write_ack(cfg_ack10),
        .config_write_addr(cfg_addr10), .config_write_data(cfg_data10),
        .left_data(left1_data), .left_req(left1_req), .left_ack(left1_ack),
        .top_data(q00), .top_req(r00), .top_ack(ack10_top),
        .sram_addr(sram_addr10), .sram_din(sram_din10), .sram_dout(sram_dout10),
        .sram_ce_n(sram_ce_n10), .sram_oe_n(sram_oe_n10), .sram_we_n(sram_we_n10),
        .sram_cycle_done(sram_done10),
        .out_data(q10), .out_req(r10), .out_ack(ack11_left)
    );

    matrixflow_fp4_async_sram_tile_with_loader t11 (
        .reset_n(reset_n), .config_mode(config_mode),
        .config_write_req(cfg_req11), .config_write_ack(cfg_ack11),
        .config_write_addr(cfg_addr11), .config_write_data(cfg_data11),
        .left_data(q10), .left_req(r10), .left_ack(ack11_left),
        .top_data(q01), .top_req(r01), .top_ack(ack11_top),
        .sram_addr(sram_addr11), .sram_din(sram_din11), .sram_dout(sram_dout11),
        .sram_ce_n(sram_ce_n11), .sram_oe_n(sram_oe_n11), .sram_we_n(sram_we_n11),
        .sram_cycle_done(sram_done11),
        .out_data(sink_data), .out_req(sink_req), .out_ack(sink_ack)
    );
endmodule
