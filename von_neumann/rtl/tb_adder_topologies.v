`timescale 1ns/1ps
module tb_adder_topologies;
    reg [7:0] a, b;
    reg carry_in;
    wire [7:0] ripple_sum, block_sum, prefix_sum;
    wire ripple_carry, block_carry, prefix_carry;
    reg [8:0] expected;
    integer i, j, k, errors;

    matrixflow_ripple_adder8 ripple (
        .a(a), .b(b), .carry_in(carry_in),
        .sum(ripple_sum), .carry_out(ripple_carry)
    );
    matrixflow_block_cla_adder8 block_cla (
        .a(a), .b(b), .carry_in(carry_in),
        .sum(block_sum), .carry_out(block_carry)
    );
    matrixflow_prefix_adder8 prefix (
        .a(a), .b(b), .carry_in(carry_in),
        .sum(prefix_sum), .carry_out(prefix_carry)
    );

    initial begin
        errors = 0;
        for (i = 0; i < 256; i = i + 1) begin
            for (j = 0; j < 256; j = j + 1) begin
                for (k = 0; k < 2; k = k + 1) begin
                    a = i[7:0];
                    b = j[7:0];
                    carry_in = k[0];
                    expected = i + j + k;
                    #1;
                    if ({ripple_carry, ripple_sum} !== expected ||
                        {block_carry, block_sum} !== expected ||
                        {prefix_carry, prefix_sum} !== expected) begin
                        $display("adder mismatch a=%h b=%h cin=%b exp=%h ripple=%b_%h block=%b_%h prefix=%b_%h",
                                 a, b, carry_in, expected,
                                 ripple_carry, ripple_sum,
                                 block_carry, block_sum,
                                 prefix_carry, prefix_sum);
                        errors = errors + 1;
                    end
                end
            end
        end
        if (errors == 0)
            $display("PASS: ripple, block-CLA and prefix adders agree on all 131072 vectors");
        else
            $display("FAIL: %0d adder mismatches", errors);
        if (errors != 0) $fatal(1);
        $finish;
    end
endmodule
