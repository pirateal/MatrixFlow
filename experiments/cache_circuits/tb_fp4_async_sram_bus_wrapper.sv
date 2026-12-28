`timescale 1ns/1ps

module mf_async_sram_512kx8_bus_model #(
    parameter integer READ_DELAY = 10,
    parameter integer WRITE_DELAY = 12
) (
    input  wire [18:0] address,
    input  wire        ce_n,
    input  wire        oe_n,
    input  wire        we_n,
    inout  wire [7:0]  dq,
    output reg         cycle_done,
    output reg [31:0]  write_count,
    output reg [31:0]  read_count,
    output reg         mem_drive_enable
);
    // The test uses the first 128 bytes of a 512K x 8 address space.
    reg [7:0] mem [0:127];
    reg [7:0] mem_drive_data;
    integer i;

    assign dq = mem_drive_enable ? mem_drive_data : 8'hzz;

    initial begin
        cycle_done = 1'b0;
        write_count = 0;
        read_count = 0;
        mem_drive_enable = 1'b0;
        mem_drive_data = 8'h00;
        for (i=0; i<128; i=i+1)
            mem[i] = 8'h00;
    end

    // Simulation-only memory completion model. Delays are not physical
    // access-time guarantees and are not hardware clock cycles.
    always @(negedge ce_n) begin
        cycle_done = 1'b0;
        mem_drive_enable = 1'b0;

        if (!we_n) begin
            #WRITE_DELAY;
            if (!ce_n && oe_n && !we_n) begin
                if ((^dq) === 1'bx)
                    $fatal(1, "SRAM write DQ is floating or contended");
                if (address[18:7] !== 12'b0)
                    $fatal(1, "unexpected upper address bits during 128-byte write");
                mem[address[6:0]] = dq;
                write_count = write_count + 1;
                cycle_done = 1'b1;
            end
        end else begin
            #READ_DELAY;
            if (!ce_n && !oe_n && we_n) begin
                if (address[18:7] !== 12'b0)
                    $fatal(1, "unexpected upper address bits during 128-byte read");
                mem_drive_data = mem[address[6:0]];
                mem_drive_enable = 1'b1;
                read_count = read_count + 1;
                cycle_done = 1'b1;
            end
        end
    end

    always @(posedge ce_n) begin
        cycle_done = 1'b0;
        mem_drive_enable = 1'b0;
    end
endmodule

module tb_matrixflow_fp4_async_sram_bus_wrapper;
    reg reset_n = 1'b0;
    reg config_mode = 1'b1;

    reg config_write_req = 1'b0;
    wire config_write_ack;
    reg [6:0] config_write_addr = 0;
    reg [7:0] config_write_data = 0;

    reg [3:0] left_data = 0, top_data = 0;
    reg left_req = 0, top_req = 0;
    wire left_ack, top_ack;

    wire [6:0] tile_addr;
    wire [7:0] tile_din, tile_dout;
    wire tile_ce_n, tile_oe_n, tile_we_n;
    wire [3:0] out_data;
    wire out_req;
    reg out_ack = 0;

    wire [18:0] sram_addr;
    tri [7:0] sram_dq;
    wire sram_ce_n, sram_oe_n, sram_we_n;
    wire sram_cycle_done;
    wire [31:0] write_count, read_count;
    wire mem_drive_enable;

    reg [7:0] logic_image [0:127];
    string image_filename;
    integer i, a, b, writes, reads, stall;

    matrixflow_fp4_async_sram_tile_with_loader tile (
        .reset_n(reset_n),
        .config_mode(config_mode),
        .config_write_req(config_write_req),
        .config_write_ack(config_write_ack),
        .config_write_addr(config_write_addr),
        .config_write_data(config_write_data),
        .left_data(left_data), .left_req(left_req), .left_ack(left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(top_ack),
        .sram_addr(tile_addr), .sram_din(tile_din), .sram_dout(tile_dout),
        .sram_ce_n(tile_ce_n), .sram_oe_n(tile_oe_n), .sram_we_n(tile_we_n),
        .sram_cycle_done(sram_cycle_done),
        .out_data(out_data), .out_req(out_req), .out_ack(out_ack)
    );

    matrixflow_fp4_async_sram_bus_wrapper bus_wrapper (
        .tile_addr(tile_addr), .tile_din(tile_din), .tile_dout(tile_dout),
        .tile_ce_n(tile_ce_n), .tile_oe_n(tile_oe_n), .tile_we_n(tile_we_n),
        .sram_addr(sram_addr), .sram_dq(sram_dq),
        .sram_ce_n(sram_ce_n), .sram_oe_n(sram_oe_n), .sram_we_n(sram_we_n)
    );

    mf_async_sram_512kx8_bus_model #(
        .READ_DELAY(10), .WRITE_DELAY(12)
    ) physical_sram_model (
        .address(sram_addr), .ce_n(sram_ce_n), .oe_n(sram_oe_n), .we_n(sram_we_n),
        .dq(sram_dq), .cycle_done(sram_cycle_done),
        .write_count(write_count), .read_count(read_count),
        .mem_drive_enable(mem_drive_enable)
    );

    function [3:0] fp4_nonlinear(input [3:0] x, input [3:0] y);
        begin
            fp4_nonlinear = (x + y + ((x ^ y) >> 1) + 4'd1) & 4'hf;
        end
    endfunction

    task automatic write_byte(input integer address, input [7:0] value);
        begin
            config_write_addr = address[6:0];
            config_write_data = value;
            #1;
            config_write_req = 1'b1;

            wait (sram_ce_n === 1'b0);
            #0.001; // allow zero-delay continuous tri-state drivers to settle
            if (sram_addr !== {12'b0, address[6:0]} ||
                sram_we_n !== 1'b0 || sram_oe_n !== 1'b1)
                $fatal(1, "invalid physical SRAM write controls/address at byte %0d", address);
            if (sram_dq !== value)
                $fatal(1, "host failed to drive DQ during write %0d: dq=%h expected=%h CE=%b OE=%b WE=%b tile_ce=%b tile_we=%b tile_din=%h host_oe=%b mem_oe=%b", address, sram_dq, value, sram_ce_n, sram_oe_n, sram_we_n, tile_ce_n, tile_we_n, tile_din, bus_wrapper.host_drive_enable, mem_drive_enable);
            if (mem_drive_enable !== 1'b0)
                $fatal(1, "SRAM drove DQ during host write");

            wait (config_write_ack === 1'b1);
            #1;
            config_write_req = 1'b0;
            wait (config_write_ack === 1'b0 && sram_ce_n === 1'b1);
            #1;

            if (sram_dq !== 8'hzz)
                $fatal(1, "DQ bus not high-Z after write %0d", address);
            if (mem_drive_enable !== 1'b0)
                $fatal(1, "SRAM did not release DQ after write %0d", address);
            writes = writes + 1;
        end
    endtask

    task automatic run_pair(input integer av, input integer bv);
        integer expected, pause_count;
        begin
            left_data = av & 15;
            top_data = bv & 15;

            if ((av ^ bv) & 1) begin
                left_req = 1'b1; #1; top_req = 1'b1;
            end else begin
                top_req = 1'b1; #1; left_req = 1'b1;
            end

            wait (sram_ce_n === 1'b0);
            #0.001; // sample the resolved DQ/control nets after delta propagation
            if (sram_we_n !== 1'b1 || sram_oe_n !== 1'b0)
                $fatal(1, "invalid physical SRAM read controls");
            if (sram_addr !== {12'b0, (((av << 4) | bv) >> 1)})
                $fatal(1, "physical SRAM address mismatch for %0d,%0d", av,bv);
            if (bus_wrapper.host_drive_enable !== 1'b0)
                $fatal(1, "host still drives DQ during read");

            wait (out_req === 1'b1);
            #0.001; // allow SRAM DQ and the tile's split read-data path to settle
            expected = fp4_nonlinear(left_data, top_data);
            if (out_data !== expected[3:0])
                $fatal(1, "physical SRAM bus read mismatch %0d,%0d: got=%h expected=%h DQ=%h tile_dout=%h tile_pin=%h pair=%h req=%b mem_oe=%b done=%b CE=%b OE=%b WE=%b host_oe=%b",
                       av,bv,out_data,expected,sram_dq,tile_dout,tile.sram_dout,
                       tile.pair_index,out_req,mem_drive_enable,sram_cycle_done,
                       sram_ce_n,sram_oe_n,sram_we_n,bus_wrapper.host_drive_enable);
            if (sram_dq !== physical_sram_model.mem_drive_data)
                $fatal(1, "DQ bus does not carry SRAM output");
            if (mem_drive_enable !== 1'b1)
                $fatal(1, "SRAM did not drive DQ during read");

            pause_count = ((av + 3*bv) % 5) + 1;
            for (stall=0; stall<pause_count; stall=stall+1) begin
                #1;
                if (out_req !== 1'b1 || out_data !== expected[3:0])
                    $fatal(1, "physical SRAM result changed during sink stall");
                if (left_ack || top_ack)
                    $fatal(1, "input acknowledged before sink acceptance");
            end

            out_ack = 1'b1;
            wait (left_ack && top_ack);
            #1;
            left_req = 1'b0; top_req = 1'b0; out_ack = 1'b0;
            wait (out_req === 1'b0);
            wait (!left_ack && !top_ack);
            wait (sram_ce_n === 1'b1);
            #1;

            if (sram_dq !== 8'hzz || mem_drive_enable !== 1'b0)
                $fatal(1, "DQ not released after read transaction");
            reads = reads + 1;
        end
    endtask

    initial begin
        if (!$value$plusargs("IMAGE=%s", image_filename))
            image_filename = "fp4_logic_image.mem";
        $readmemh(image_filename, logic_image);
        for (i=0; i<128; i=i+1)
            if ((^logic_image[i]) === 1'bx)
                $fatal(1, "undefined or missing logic image byte %0d", i);

        writes = 0;
        reads = 0;
        #2 reset_n = 1'b1;

        for (i=0; i<128; i=i+1)
            write_byte(i, logic_image[i]);

        if (writes != 128 || write_count != 128)
            $fatal(1, "expected 128 SRAM writes, got testbench=%0d model=%0d", writes,write_count);
        if (sram_ce_n !== 1'b1 || sram_dq !== 8'hzz)
            $fatal(1, "SRAM bus not idle after configuration");

        #1 config_mode = 1'b0;
        #1;
        for (a=0; a<16; a=a+1)
            for (b=0; b<16; b=b+1)
                run_pair(a,b);

        if (reads != 256 || read_count != 256)
            $fatal(1, "expected 256 SRAM reads, got testbench=%0d model=%0d",reads,read_count);

        $display("PASS: physical-style 19-bit SRAM address mapping; bidirectional DQ writes/reads; 128-byte configuration; 256 FP4 lookups; bus high-Z checks; asynchronous handshakes; no clock");
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "timeout: SRAM bus wrapper or handshake deadlock");
    end
endmodule
