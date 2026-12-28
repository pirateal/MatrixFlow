`timescale 1ns/1ps
module tb_matrixflow_fp4_async_sram_tile_with_loader;
    reg reset_n = 0;

    reg config_mode = 1;
    reg config_write_req = 0;
    reg [6:0] config_write_addr = 0;
    reg [7:0] config_write_data = 0;
    wire config_write_ack;

    reg [3:0] left_data = 0, top_data = 0;
    reg left_req = 0, top_req = 0;
    wire left_ack, top_ack;

    wire [6:0] sram_addr;
    wire [7:0] sram_din;
    reg [7:0] sram_dout = 0;
    wire sram_ce_n, sram_oe_n, sram_we_n;
    reg sram_cycle_done = 0;

    wire [3:0] out_data;
    wire out_req;
    reg out_ack = 0;

    reg [7:0] sram_mem [0:127];
    reg [7:0] logic_image [0:127];
    reg [1023:0] image_filename;
    integer i, a, b, writes, reads;

    matrixflow_fp4_async_sram_tile_with_loader dut (
        .reset_n(reset_n),
        .config_mode(config_mode),
        .config_write_req(config_write_req),
        .config_write_ack(config_write_ack),
        .config_write_addr(config_write_addr),
        .config_write_data(config_write_data),
        .left_data(left_data), .left_req(left_req), .left_ack(left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(top_ack),
        .sram_addr(sram_addr), .sram_din(sram_din), .sram_dout(sram_dout),
        .sram_ce_n(sram_ce_n), .sram_oe_n(sram_oe_n), .sram_we_n(sram_we_n),
        .sram_cycle_done(sram_cycle_done),
        .out_data(out_data), .out_req(out_req), .out_ack(out_ack)
    );

    function [3:0] fp4_from_index(input integer index);
        integer x, y;
        begin
            x = (index >> 4) & 15;
            y = index & 15;
            fp4_from_index = (x + y + ((x ^ y) >> 1) + 1) & 15;
        end
    endfunction

    // Simulation-only SRAM timing model. Writes complete after five time
    // units; reads complete after four. These delays are not clock cycles.
    always @(negedge sram_ce_n) begin
        sram_cycle_done = 1'b0;
        if (!sram_we_n) begin
            #5;
            if (!sram_ce_n && sram_oe_n && !sram_we_n) begin
                sram_mem[sram_addr] = sram_din;
                sram_cycle_done = 1'b1;
            end
        end else begin
            #4;
            if (!sram_ce_n && !sram_oe_n && sram_we_n) begin
                sram_dout = sram_mem[sram_addr];
                sram_cycle_done = 1'b1;
            end
        end
    end

    always @(posedge sram_ce_n) begin
        sram_cycle_done = 1'b0;
        sram_dout = 8'h00;
    end

    task automatic write_byte(input integer address, input [7:0] value);
        begin
            config_write_addr = address[6:0];
            config_write_data = value;
            #1;
            config_write_req = 1'b1;
            wait (sram_ce_n === 1'b0);
            if (sram_oe_n !== 1'b1 || sram_we_n !== 1'b0)
                $fatal(1, "invalid SRAM write controls at byte %0d", address);
            if (sram_addr !== address[6:0] || sram_din !== value)
                $fatal(1, "SRAM write bus mismatch at byte %0d", address);
            wait (config_write_ack === 1'b1);
            #1;
            config_write_req = 1'b0;
            wait (config_write_ack === 1'b0 && sram_ce_n === 1'b1);
            #1;
            writes = writes + 1;
        end
    endtask

    task automatic run_pair(input integer av, input integer bv);
        integer expected, pause_count, n;
        begin
            left_data = av & 15;
            top_data = bv & 15;
            if ((av ^ bv) & 1) begin
                left_req=1; #1; top_req=1;
            end else begin
                top_req=1; #1; left_req=1;
            end

            wait (sram_ce_n === 1'b0);
            if (sram_oe_n !== 1'b0 || sram_we_n !== 1'b1)
                $fatal(1, "invalid SRAM read controls for %0d,%0d",av,bv);
            if (sram_addr !== (((av << 4) | bv) >> 1))
                $fatal(1, "SRAM byte-address mismatch for %0d,%0d",av,bv);

            wait (out_req === 1'b1);
            expected = fp4_from_index((av << 4) | bv);
            if (out_data !== expected[3:0])
                $fatal(1, "readback mismatch for %0d,%0d: got %0d expected %0d",
                       av,bv,out_data,expected);

            pause_count = ((av + 3*bv) % 5) + 1;
            for (n=0; n<pause_count; n=n+1) begin
                #1;
                if (out_req !== 1'b1 || out_data !== expected[3:0])
                    $fatal(1, "output changed during downstream stall");
                if (left_ack || top_ack)
                    $fatal(1, "upstream ack asserted before consumer acceptance");
            end

            out_ack=1;
            wait (left_ack && top_ack);
            #1;
            left_req=0; top_req=0; out_ack=0;
            wait (out_req === 1'b0);
            wait (!left_ack && !top_ack);
            #1;
            reads = reads + 1;
        end
    endtask

    initial begin
        writes = 0;
        reads = 0;
        #2 reset_n=1;

        // Load the exact byte image emitted by fp4_lut_image.py.
        if (!$value$plusargs("IMAGE=%s", image_filename))
            image_filename = "fp4_logic_image.mem";
        $readmemh(image_filename, logic_image);
        for (i=0; i<128; i=i+1) begin
            if ((^logic_image[i]) === 1'bx)
                $fatal(1, "undefined or missing byte %0d in %0s", i, image_filename);
            write_byte(i, logic_image[i]);
        end

        if (writes != 128)
            $fatal(1, "expected 128 completed SRAM writes, got %0d", writes);
        if (sram_ce_n !== 1'b1 || config_write_req !== 1'b0)
            $fatal(1, "SRAM did not return to idle after programming");

        // Change mode only while all SRAM/request interfaces are idle.
        #1 config_mode=0;
        #1;
        for (a=0; a<16; a=a+1)
            for (b=0; b<16; b=b+1)
                run_pair(a,b);

        if (reads != 256)
            $fatal(1, "expected 256 completed SRAM reads, got %0d", reads);
        $display("PASS: 128 asynchronous SRAM writes then 256 FP4 reads; config/compute phase separation; data stable under backpressure; no clock");
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "timeout: possible SRAM program/read handshake deadlock");
    end
endmodule
