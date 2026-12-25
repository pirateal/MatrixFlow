`timescale 1ns/1ps
module tb_von_neumann_cpu16_register_file;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    reg write_enable = 1'b0;
    reg [2:0] write_address = 3'd0;
    reg [15:0] write_data = 16'h0000;
    reg [2:0] read_address_a = 3'd0;
    reg [2:0] read_address_b = 3'd0;
    wire [15:0] word_a, word_b, plane_a, plane_b, onehot_a, onehot_b, wordhot_a, wordhot_b;
    wire [127:0] debug_word, debug_plane, debug_onehot, debug_wordhot;
    integer seed = 32'h16F04A21;
    integer i, j;
    reg [15:0] pattern;
    reg [31:0] random_value;

    von_neumann_cpu16_register_file #(.LAYOUT(0)) conventional (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(word_a), .read_data_b(word_b),
        .debug_registers(debug_word)
    );
    von_neumann_cpu16_register_file #(.LAYOUT(1)) matrixflow (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(plane_a), .read_data_b(plane_b),
        .debug_registers(debug_plane)
    );

    von_neumann_cpu16_register_file #(.LAYOUT(2)) matrixflow_onehot (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(onehot_a), .read_data_b(onehot_b),
        .debug_registers(debug_onehot)
    );

    von_neumann_cpu16_register_file #(.LAYOUT(3)) word_major_onehot (
        .clk(clk), .reset(reset), .write_enable(write_enable),
        .write_address(write_address), .write_data(write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(wordhot_a), .read_data_b(wordhot_b),
        .debug_registers(debug_wordhot)
    );

    task compare_all_reads;
        integer a, b;
        begin
            for (a = 0; a < 8; a = a + 1) begin
                for (b = 0; b < 8; b = b + 1) begin
                    read_address_a = a[2:0];
                    read_address_b = b[2:0];
                    #1;
                    if (word_a !== plane_a || word_b !== plane_b ||
                        word_a !== onehot_a || word_b !== onehot_b ||
                        word_a !== wordhot_a || word_b !== wordhot_b ||
                        debug_word !== debug_plane || debug_word !== debug_onehot ||
                        debug_word !== debug_wordhot)
                        $fatal(1, "register-file mismatch at read addresses %0d/%0d: word=%h/%h plane=%h/%h onehot=%h/%h",
                            a, b, word_a, word_b, plane_a, plane_b, onehot_a, onehot_b);
                end
            end
        end
    endtask

    task write_register;
        input [2:0] address;
        input [15:0] value;
        begin
            @(negedge clk);
            write_enable = 1'b1;
            write_address = address;
            write_data = value;
            @(posedge clk);
            #1;
            write_enable = 1'b0;
            compare_all_reads;
        end
    endtask

    initial begin
        repeat (2) @(negedge clk);
        reset = 1'b0;
        compare_all_reads;

        // Directed walking-one and walking-zero coverage for every writable word.
        for (i = 1; i < 8; i = i + 1) begin
            for (j = 0; j < 16; j = j + 1) begin
                pattern = 16'h0001 << j;
                write_register(i[2:0], pattern);
                write_register(i[2:0], ~pattern);
            end
        end

        // R0 is immutable even when the write port targets it.
        write_register(3'd0, 16'hFFFF);
        compare_all_reads;

        // Deterministic randomized write traffic, checking all 64 read-port pairs.
        for (i = 0; i < 3000; i = i + 1) begin
            random_value = $random(seed);
            write_register(random_value[2:0], random_value[31:16]);
        end

        $display("PASS: conventional, mux bit-plane, one-hot bit-plane and word-major one-hot 8x16 register files equivalent; directed patterns and 3000 randomized writes verified");
        $finish;
    end
endmodule
