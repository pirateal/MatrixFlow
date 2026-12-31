`timescale 1ns/1ps
module tb_matrixflow_alu8;
    reg [7:0] a, b;
    reg [1:0] op;
    reg carry_in;
    wire [7:0] result;
    wire carry_out, zero, negative, overflow;
    reg [8:0] expected_add;
    reg expected_overflow;
    integer i, j, k, errors;

    matrixflow_alu8 dut (
        .a(a), .b(b), .op(op), .carry_in(carry_in),
        .result(result), .carry_out(carry_out),
        .zero(zero), .negative(negative), .overflow(overflow)
    );

    initial begin
        errors = 0;
        for (i = 0; i < 256; i = i + 1) begin
            for (j = 0; j < 256; j = j + 1) begin
                for (k = 0; k < 2; k = k + 1) begin
                    a = i[7:0];
                    b = j[7:0];
                    carry_in = k[0];
                    op = 2'b00;
                    expected_add = i + j + k;
                    expected_overflow =
                        (~(a[7] ^ b[7])) & ((expected_add[7]) ^ a[7]);
                    #1;
                    if ({carry_out, result} !== expected_add ||
                        overflow !== expected_overflow ||
                        zero !== (expected_add[7:0] == 0) ||
                        negative !== expected_add[7]) begin
                        $display("ADD mismatch a=%h b=%h cin=%b got=%b_%h expected=%h ov=%b/%b",
                                 a, b, carry_in, carry_out, result,
                                 expected_add, overflow, expected_overflow);
                        errors = errors + 1;
                    end

                    op = 2'b01; #1;
                    if (result !== (a ^ b) || carry_out !== 0 || overflow !== 0)
                        errors = errors + 1;
                    op = 2'b10; #1;
                    if (result !== (a & b) || carry_out !== 0 || overflow !== 0)
                        errors = errors + 1;
                    op = 2'b11; #1;
                    if (result !== (a | b) || carry_out !== 0 || overflow !== 0)
                        errors = errors + 1;
                end
            end
        end

        if (errors == 0)
            $display("PASS: exhaustive 8-bit ALU vectors (add + XOR + AND + OR)");
        else
            $display("FAIL: %0d mismatches", errors);
        if (errors != 0) $fatal(1);
        $finish;
    end
endmodule
