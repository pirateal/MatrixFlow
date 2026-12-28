module matrixflow_fp4_async_sram_tile_with_loader (
    input wire reset_n,

    // Programming phase: config_mode must only change while SRAM is idle.
    input wire config_mode,
    input wire config_write_req,
    output wire config_write_ack,
    input wire [6:0] config_write_addr,
    input wire [7:0] config_write_data,

    // Compute phase: two FP4 inputs form one truth-table entry address.
    input wire [3:0] left_data,
    input wire left_req,
    output wire left_ack,
    input wire [3:0] top_data,
    input wire top_req,
    output wire top_ack,

    // External single-port 128 x 8 asynchronous SRAM interface.
    output wire [6:0] sram_addr,
    output wire [7:0] sram_din,
    input wire [7:0] sram_dout,
    output wire sram_ce_n,
    output wire sram_oe_n,
    output wire sram_we_n,
    input wire sram_cycle_done,

    output wire [3:0] out_data,
    output wire out_req,
    input wire out_ack
);
    wire joined_req;
    wire [7:0] pair_index;
    wire config_active;
    wire compute_active;

    assign pair_index = {left_data, top_data};
    assign config_active = config_mode & config_write_req;
    assign compute_active = (~config_mode) & joined_req;

    mf_muller_c_element join_control (
        .reset_n(reset_n),
        .a(left_req),
        .b(top_req),
        .q(joined_req)
    );

    // The one SRAM port is time-multiplexed by a static phase/mode input.
    // The host must finish and release all writes before entering compute mode.
    assign sram_addr = config_mode ? config_write_addr : pair_index[7:1];
    assign sram_din  = config_write_data;
    assign sram_ce_n = ~(config_active | compute_active);
    assign sram_oe_n = ~compute_active;
    assign sram_we_n = ~config_active;

    assign out_data = pair_index[0] ? sram_dout[7:4] : sram_dout[3:0];

    assign config_write_ack = config_active & sram_cycle_done;
    assign out_req = compute_active & sram_cycle_done;
    assign left_ack = out_req & out_ack;
    assign top_ack = out_req & out_ack;
endmodule
