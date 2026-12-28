module matrixflow_fp4_async_sram_read_tile (
    input wire reset_n,
    input wire [3:0] left_data,
    input wire left_req,
    output wire left_ack,
    input wire [3:0] top_data,
    input wire top_req,
    output wire top_ack,
    output wire [6:0] sram_addr,
    output wire sram_ce_n,
    output wire sram_oe_n,
    output wire sram_we_n,
    input wire [7:0] sram_dout,
    input wire sram_cycle_done,
    output wire [3:0] out_data,
    output wire out_req,
    input wire out_ack
);
    wire joined_req;
    wire [7:0] pair_index;
    assign pair_index = {left_data, top_data};

    mf_muller_c_element join_control (
        .reset_n(reset_n), .a(left_req), .b(top_req), .q(joined_req)
    );

    // Two FP4 results share each SRAM byte: even entry in low nibble,
    // odd entry in high nibble.
    assign sram_addr = pair_index[7:1];
    assign sram_ce_n = ~joined_req;
    assign sram_oe_n = ~joined_req;
    assign sram_we_n = 1'b1;
    assign out_data = pair_index[0] ? sram_dout[7:4] : sram_dout[3:0];

    // Completion comes from an external SRAM timing adapter. No internal
    // access delay or global clock is assumed here.
    assign out_req  = joined_req & sram_cycle_done;
    assign left_ack = out_req & out_ack;
    assign top_ack  = out_req & out_ack;
endmodule
