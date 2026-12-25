`timescale 1ns/1ps
module tb_matrixflow_regfile8x8;
    reg clk = 0;
    reg reset = 0;
    reg write_enable = 0;
    reg [2:0] write_address = 0;
    reg [7:0] write_data = 0;
    reg [2:0] read_address_a = 0;
    reg [2:0] read_address_b = 0;
    wire [7:0] read_data_a, read_data_b;
    wire [7:0] conventional_read_a, conventional_read_b;
    reg [7:0] expected [0:7];
    integer i, j, k, cycle;
    reg [31:0] seed;

    matrixflow_regfile8x8 dut (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(read_data_a), .read_data_b(read_data_b)
    );

    conventional_regfile8x8 baseline (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(conventional_read_a), .read_data_b(conventional_read_b)
    );

    task tick;
        begin
            #5 clk = 1;
            #1;
            #4 clk = 0;
        end
    endtask

    task check_reads;
        integer ra, rb;
        begin
            for (ra = 0; ra < 8; ra = ra + 1) begin
                for (rb = 0; rb < 8; rb = rb + 1) begin
                    read_address_a = ra[2:0];
                    read_address_b = rb[2:0];
                    #1;
                    if (read_data_a !== expected[ra] || read_data_b !== expected[rb] ||
                        conventional_read_a !== expected[ra] || conventional_read_b !== expected[rb] ||
                        read_data_a !== conventional_read_a || read_data_b !== conventional_read_b) begin
                        $display("FAIL read a=%0d b=%0d MF=%02x,%02x conventional=%02x,%02x expected=%02x,%02x",
                            ra, rb, read_data_a, read_data_b, conventional_read_a, conventional_read_b, expected[ra], expected[rb]);
                        $fatal(1);
                    end
                end
            end
        end
    endtask

    initial begin
        for (i = 0; i < 8; i = i + 1) expected[i] = 0;
        reset = 1; tick(); reset = 0;
        check_reads();

        // Every writable address, with walking-bit and contrasting patterns.
        for (i = 1; i < 8; i = i + 1) begin
            for (j = 0; j < 8; j = j + 1) begin
                write_enable = 1;
                write_address = i[2:0];
                write_data = (8'b1 << j);
                tick();
                expected[i] = write_data;
                check_reads();
            end
            write_data = 8'hA5 ^ i;
            tick();
            expected[i] = write_data;
            check_reads();
        end

        // A write to register zero must have no effect.
        write_address = 0; write_data = 8'hFF; write_enable = 1; tick();
        expected[0] = 0; check_reads();

        // Deterministic pseudo-random state transitions.
        seed = 32'h4D465246;
        for (cycle = 0; cycle < 2000; cycle = cycle + 1) begin
            seed = seed * 32'd1664525 + 32'd1013904223;
            write_address = seed[2:0];
            write_data = seed[15:8];
            write_enable = seed[20];
            tick();
            if (write_enable && write_address != 0)
                expected[write_address] = write_data;
            check_reads();
        end

        // Synchronous reset clears all storage regardless of write enable.
        reset = 1; tick(); reset = 0;
        for (i = 0; i < 8; i = i + 1) expected[i] = 0;
        check_reads();

        $display("PASS: MatrixFlow bit-plane and conventional 8x8 register files are equivalent");
        $finish;
    end
endmodule
