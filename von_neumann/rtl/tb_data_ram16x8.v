`timescale 1ns/1ps
module tb_data_ram16x8;
    reg clk = 0;
    reg write_enable = 0;
    reg [3:0] address = 0;
    reg [7:0] write_data = 0;
    wire [7:0] conventional_read;
    wire [7:0] matrixflow_read;
    wire [7:0] decoded_read;
    reg [7:0] expected [0:15];
    integer i, cycle;
    reg [31:0] rng = 32'h4D465241;

    conventional_data_ram16x8 conventional(
        .clk(clk), .write_enable(write_enable), .address(address),
        .write_data(write_data), .read_data(conventional_read));
    matrixflow_data_ram16x8 matrixflow(
        .clk(clk), .write_enable(write_enable), .address(address),
        .write_data(write_data), .read_data(matrixflow_read));
    matrixflow_data_ram16x8_decoded decoded(
        .clk(clk), .write_enable(write_enable), .address(address),
        .write_data(write_data), .read_data(decoded_read));

    function [31:0] next_random(input [31:0] x);
        reg [31:0] y;
        begin
            y = x ^ (x << 13);
            y = y ^ (y >> 17);
            y = y ^ (y << 5);
            next_random = y;
        end
    endfunction

    task write_and_check(input [3:0] a, input [7:0] d);
        begin
            address = a;
            write_data = d;
            write_enable = 1;
            #2;
            clk = 1; #1;
            expected[a] = d;
            if (conventional_read !== d || matrixflow_read !== d || decoded_read !== d)
                $fatal(1, "write/read-through mismatch addr=%0d expected=%02x conventional=%02x matrixflow=%02x", a, d, conventional_read, matrixflow_read);
            clk = 0; #1;
            write_enable = 0;
        end
    endtask

    task check_address(input [3:0] a);
        begin
            address = a; #1;
            if (conventional_read !== expected[a] || matrixflow_read !== expected[a] || decoded_read !== expected[a])
                $fatal(1, "read mismatch addr=%0d expected=%02x conventional=%02x matrixflow=%02x", a, expected[a], conventional_read, matrixflow_read);
        end
    endtask

    initial begin
        // Initialize every location through the public write interface.
        for (i = 0; i < 16; i = i + 1)
            write_and_check(i[3:0], 8'h00);

        // Walking-bit and complementary patterns across all addresses.
        for (i = 0; i < 8; i = i + 1) begin
            for (cycle = 0; cycle < 16; cycle = cycle + 1)
                write_and_check(cycle[3:0], (8'h01 << i));
            for (cycle = 0; cycle < 16; cycle = cycle + 1)
                write_and_check(cycle[3:0], ~(8'h01 << i));
        end

        // Deterministic pseudo-random writes and address reads.
        for (cycle = 0; cycle < 10000; cycle = cycle + 1) begin
            rng = next_random(rng);
            write_and_check(rng[3:0], rng[15:8]);
            rng = next_random(rng);
            check_address(rng[3:0]);
            rng = next_random(rng);
            check_address(rng[3:0]);
        end

        for (i = 0; i < 16; i = i + 1)
            check_address(i[3:0]);

        $display("PASS: conventional, dynamic bit-plane, and decoded bit-plane 16x8 RAMs matched for initialization, bit patterns, and 10000 randomized writes");
        $finish;
    end
endmodule
