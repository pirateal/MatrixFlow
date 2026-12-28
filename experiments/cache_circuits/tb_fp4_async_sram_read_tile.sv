`timescale 1ns/1ps
module tb_matrixflow_fp4_async_sram_read_tile;
    reg reset_n = 1'b0;
    reg [3:0] left_data = 0, top_data = 0;
    reg left_req = 0, top_req = 0;
    wire left_ack, top_ack;
    wire [6:0] sram_addr;
    wire sram_ce_n, sram_oe_n, sram_we_n;
    reg [7:0] sram_dout = 0;
    reg sram_cycle_done = 0;
    wire [3:0] out_data;
    wire out_req;
    reg out_ack = 0;
    reg [7:0] sram_mem [0:127];
    integer i, a, b, transactions;

    matrixflow_fp4_async_sram_read_tile dut (
        .reset_n(reset_n),
        .left_data(left_data), .left_req(left_req), .left_ack(left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(top_ack),
        .sram_addr(sram_addr),
        .sram_ce_n(sram_ce_n), .sram_oe_n(sram_oe_n), .sram_we_n(sram_we_n),
        .sram_dout(sram_dout), .sram_cycle_done(sram_cycle_done),
        .out_data(out_data), .out_req(out_req), .out_ack(out_ack)
    );

    function [3:0] fp4_nonlinear(input [3:0] x, input [3:0] y);
        begin
            fp4_nonlinear = (x + y + ((x ^ y) >> 1) + 4'd1) & 4'hf;
        end
    endfunction

    // Simulation-only async SRAM. Four time units represent the external
    // access-time/timing-adapter model, not a hardware clock.
    always @(negedge sram_ce_n) begin
        sram_cycle_done = 1'b0;
        #4;
        if (!sram_ce_n && !sram_oe_n && sram_we_n) begin
            sram_dout = sram_mem[sram_addr];
            sram_cycle_done = 1'b1;
        end
    end

    always @(posedge sram_ce_n) begin
        sram_cycle_done = 1'b0;
        sram_dout = 8'h00;
    end

    task automatic run_pair(input integer av, input integer bv);
        integer expected, pause_count, n;
        begin
            left_data = av & 15;
            top_data  = bv & 15;
            if ((av ^ bv) & 1) begin
                left_req=1'b1; #1; top_req=1'b1;
            end else begin
                top_req=1'b1; #1; left_req=1'b1;
            end

            wait (sram_ce_n === 1'b0);
            if (sram_oe_n !== 1'b0 || sram_we_n !== 1'b1)
                $fatal(1, "SRAM read controls invalid");
            if (sram_addr !== (((av << 4) | bv) >> 1))
                $fatal(1, "SRAM byte address mismatch for inputs %0d,%0d", av,bv);

            wait (out_req === 1'b1);
            expected = (av + bv + ((av ^ bv) >> 1) + 1) & 15;
            if (out_data !== expected[3:0])
                $fatal(1, "SRAM nibble mismatch for %0d,%0d: got %0d expected %0d",
                       av,bv,out_data,expected);

            pause_count = ((av + 3*bv) % 5) + 1;
            for (n=0; n<pause_count; n=n+1) begin
                #1;
                if (out_req !== 1'b1 || out_data !== expected[3:0])
                    $fatal(1, "SRAM result changed during downstream stall");
                if (left_ack || top_ack)
                    $fatal(1, "SRAM tile acknowledged before sink acceptance");
            end

            out_ack = 1'b1;
            wait (left_ack && top_ack);
            #1;
            left_req=1'b0; top_req=1'b0; out_ack=1'b0;
            wait (out_req === 1'b0);
            wait (!left_ack && !top_ack);
            #1;
            transactions = transactions + 1;
        end
    endtask

    initial begin
        for (i=0; i<128; i=i+1) begin
            sram_mem[i][3:0] = fp4_nonlinear((2*i) >> 4, (2*i) & 15);
            sram_mem[i][7:4] = fp4_nonlinear((2*i+1) >> 4, (2*i+1) & 15);
        end
        transactions = 0;
        #2 reset_n=1'b1;
        for (a=0; a<16; a=a+1)
            for (b=0; b<16; b=b+1)
                run_pair(a,b);

        if (transactions != 256)
            $fatal(1, "transaction count mismatch: %0d", transactions);
        $display("PASS: 256 FP4 pairs read from 128x8 async SRAM model; nibble select; delayed completion; backpressure; no clock");
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "timeout: possible asynchronous SRAM read deadlock");
    end
endmodule
