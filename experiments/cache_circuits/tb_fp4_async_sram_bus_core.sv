`timescale 1ns/1ps
module tb_matrixflow_fp4_async_sram_bus_core;
    reg [6:0] addr=7'h35;
    reg [7:0] din=8'hA6;
    reg ce_n=1, oe_n=1, we_n=1;
    reg [7:0] dq_in=8'h3C;
    wire [7:0] dout;
    wire [18:0] sram_addr;
    wire [7:0] dq_out;
    wire dq_oe, sram_ce_n, sram_oe_n, sram_we_n;

    matrixflow_fp4_async_sram_bus_core dut(
        .tile_addr(addr),.tile_din(din),.tile_dout(dout),
        .tile_ce_n(ce_n),.tile_oe_n(oe_n),.tile_we_n(we_n),
        .sram_addr(sram_addr),.sram_dq_in(dq_in),.sram_dq_out(dq_out),
        .sram_dq_oe(dq_oe),.sram_ce_n(sram_ce_n),
        .sram_oe_n(sram_oe_n),.sram_we_n(sram_we_n)
    );

    initial begin
        #1;
        if(dq_oe!==0) $fatal(1,"idle must release SRAM DQ");
        if(dout!==dq_in) $fatal(1,"read input path mismatch");
        if(sram_addr!=={12'b0,addr}) $fatal(1,"address mapping mismatch");

        // Selected write: controller owns DQ and output data is forwarded.
        ce_n=0; we_n=0; oe_n=1; #1;
        if(dq_oe!==1 || dq_out!==din)
            $fatal(1,"write must enable controller DQ output");
        if(sram_ce_n!==0 || sram_we_n!==0 || sram_oe_n!==1)
            $fatal(1,"write control pins incorrect");

        // Selected read: SRAM owns DQ; core output driver must be disabled.
        we_n=1; oe_n=0; dq_in=8'h5D; #1;
        if(dq_oe!==0) $fatal(1,"read must release controller DQ output");
        if(dout!==8'h5D) $fatal(1,"read data input mismatch");
        if(sram_ce_n!==0 || sram_oe_n!==0 || sram_we_n!==1)
            $fatal(1,"read control pins incorrect");

        // CE inactive overrides WE and releases the bus.
        ce_n=1; we_n=0; #1;
        if(dq_oe!==0) $fatal(1,"inactive CE must release DQ");
        $display("PASS: split SRAM bus core; idle/write/read ownership; data and address paths; no tri-state in core");
        $finish;
    end
endmodule
