// Clockless SRAM bus logic. All tri-state behavior is isolated in the
// board-facing I/O wrapper below this module.
module matrixflow_fp4_async_sram_bus_core (
    input  wire [6:0] tile_addr,
    input  wire [7:0] tile_din,
    output wire [7:0] tile_dout,
    input  wire       tile_ce_n,
    input  wire       tile_oe_n,
    input  wire       tile_we_n,

    output wire [18:0] sram_addr,
    input  wire [7:0]  sram_dq_in,
    output wire [7:0]  sram_dq_out,
    output wire        sram_dq_oe,
    output wire        sram_ce_n,
    output wire        sram_oe_n,
    output wire        sram_we_n
);
    // One FP4 truth table occupies 128 bytes at addresses 0..127.
    assign sram_addr = {12'b0, tile_addr};

    assign sram_ce_n = tile_ce_n;
    assign sram_oe_n = tile_oe_n;
    assign sram_we_n = tile_we_n;

    // Explicit split-bus contract: input is always sampled, output-enable
    // is asserted only for a selected write, and output data is stable from
    // the controller's tile_din register.
    assign sram_dq_out = tile_din;
    assign sram_dq_oe = (~tile_ce_n) & (~tile_we_n);
    assign tile_dout = sram_dq_in;
endmodule

// Generic board-level pad adapter. For an FPGA, replace this module's
// assign/inout with the vendor's IOBUF/ALTIOBUF primitive. No tri-state
// behavior exists in the MatrixFlow bus core itself.
module matrixflow_fp4_async_sram_bus_wrapper (
    input  wire [6:0] tile_addr,
    input  wire [7:0] tile_din,
    output wire [7:0] tile_dout,
    input  wire       tile_ce_n,
    input  wire       tile_oe_n,
    input  wire       tile_we_n,

    output wire [18:0] sram_addr,
    inout  wire [7:0]  sram_dq,
    output wire        sram_ce_n,
    output wire        sram_oe_n,
    output wire        sram_we_n
);
    wire [7:0] dq_out;
    wire [7:0] dq_in;
    wire dq_oe;

    matrixflow_fp4_async_sram_bus_core core (
        .tile_addr(tile_addr), .tile_din(tile_din), .tile_dout(tile_dout),
        .tile_ce_n(tile_ce_n), .tile_oe_n(tile_oe_n), .tile_we_n(tile_we_n),
        .sram_addr(sram_addr), .sram_dq_in(dq_in), .sram_dq_out(dq_out),
        .sram_dq_oe(dq_oe), .sram_ce_n(sram_ce_n), .sram_oe_n(sram_oe_n),
        .sram_we_n(sram_we_n)
    );

    // This is the sole generic tri-state boundary. A target FPGA build should
    // map it to the vendor's dedicated bidirectional I/O buffer primitive.
    assign sram_dq = dq_oe ? dq_out : 8'hzz;
    assign dq_in = sram_dq;
endmodule
