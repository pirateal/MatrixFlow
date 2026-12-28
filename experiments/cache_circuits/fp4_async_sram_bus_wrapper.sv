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
    // One FP4 truth table occupies 128 bytes at addresses 0..127.
    assign sram_addr = {12'b0, tile_addr};

    assign sram_ce_n = tile_ce_n;
    assign sram_oe_n = tile_oe_n;
    assign sram_we_n = tile_we_n;

    // The controller drives the shared bus only during an active write.
    // For reads and idle periods it releases DQ to high impedance.
    wire host_drive_enable;
    assign host_drive_enable = (~tile_ce_n) & (~tile_we_n);
    assign sram_dq = host_drive_enable ? tile_din : 8'hzz;

    // During reads the SRAM drives DQ; during writes this resolves to
    // the controller's own write data.
    assign tile_dout = sram_dq;
endmodule
