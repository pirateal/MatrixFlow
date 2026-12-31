`timescale 1ns/1ps
module tb_group_prefix16;
    reg [15:0] a, b;
    reg carry_in;
    wire [15:0] sum;
    wire carry_out;
    reg [16:0] expected;
    reg [31:0] state;
    integer i;
    matrixflow_group_prefix_adder16 dut(
        .a(a), .b(b), .carry_in(carry_in), .sum(sum), .carry_out(carry_out)
    );
    initial begin
        state = 32'h6d617472;
        for (i = 0; i < 100000; i = i + 1) begin
            state = state * 32'd1664525 + 32'd1013904223;
            a = state[15:0];
            state = state * 32'd1664525 + 32'd1013904223;
            b = state[15:0];
            carry_in = state[16];
            expected = {1'b0, a} + {1'b0, b} + carry_in;
            #1;
            if ({carry_out, sum} !== expected) begin
                $display("FAIL a=%h b=%h cin=%b expected=%h got=%b_%h",
                    a,b,carry_in,expected,carry_out,sum);
                $fatal(1);
            end
        end
        $display("PASS: 16-bit four-block group-prefix adder, 100000 deterministic vectors");
        $finish;
    end
endmodule
