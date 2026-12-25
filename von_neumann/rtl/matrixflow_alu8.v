// 8-bit ALU built from two composable 4-bit MatrixFlow carry cells.
// op: 00 add, 01 XOR, 10 AND, 11 OR.
module matrixflow_alu8 (
    input  wire [7:0] a,
    input  wire [7:0] b,
    input  wire [1:0] op,
    input  wire       carry_in,
    output reg  [7:0] result,
    output reg        carry_out,
    output wire       zero,
    output wire       negative,
    output reg        overflow
);
    wire [3:0] low_sum;
    wire [3:0] high_sum;
    wire low_carry;
    wire high_carry;
    wire low_gp, low_gg, high_gp, high_gg;
    wire [7:0] add_result;

    matrixflow_cla4_cell low_cell (
        .a(a[3:0]), .b(b[3:0]), .carry_in(carry_in),
        .sum(low_sum), .carry_out(low_carry),
        .group_propagate(low_gp), .group_generate(low_gg)
    );

    matrixflow_cla4_cell high_cell (
        .a(a[7:4]), .b(b[7:4]), .carry_in(low_carry),
        .sum(high_sum), .carry_out(high_carry),
        .group_propagate(high_gp), .group_generate(high_gg)
    );

    assign add_result = {high_sum, low_sum};
    assign zero = (result == 8'h00);
    assign negative = result[7];

    always @* begin
        result = 8'h00;
        carry_out = 1'b0;
        overflow = 1'b0;
        case (op)
            2'b00: begin
                result = add_result;
                carry_out = high_carry;
                overflow = (~(a[7] ^ b[7])) & (result[7] ^ a[7]);
            end
            2'b01: result = a ^ b;
            2'b10: result = a & b;
            2'b11: result = a | b;
        endcase
    end
endmodule
