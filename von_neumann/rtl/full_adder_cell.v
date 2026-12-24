// MatrixFlow local full-adder cell: 3 inputs -> sum and carry.
// This is a conventional Boolean implementation used as the RTL baseline.
module matrixflow_full_adder_cell (
    input  wire a,
    input  wire b,
    input  wire carry_in,
    output wire sum,
    output wire carry_out
);
    wire propagate;
    wire generate_bit;

    assign propagate = a ^ b;
    assign generate_bit = a & b;
    assign sum = propagate ^ carry_in;
    assign carry_out = generate_bit | (propagate & carry_in);
endmodule
