// 16-bit hierarchical carry-lookahead built from four 4-bit MatrixFlow CLA cells.
module matrixflow_group_prefix_adder16 (
    input wire [15:0] a, b,
    input wire carry_in,
    output wire [15:0] sum,
    output wire carry_out
);
    wire [3:0] gp, gg;
    wire [3:0] c;
    wire [3:0] s0, s1, s2, s3;

    assign c[0] = carry_in;
    assign c[1] = gg[0] | (gp[0] & carry_in);
    assign c[2] = gg[1] | (gp[1] & gg[0]) |
                  (gp[1] & gp[0] & carry_in);
    assign c[3] = gg[2] | (gp[2] & gg[1]) |
                  (gp[2] & gp[1] & gg[0]) |
                  (gp[2] & gp[1] & gp[0] & carry_in);
    assign carry_out = gg[3] | (gp[3] & gg[2]) |
                       (gp[3] & gp[2] & gg[1]) |
                       (gp[3] & gp[2] & gp[1] & gg[0]) |
                       (gp[3] & gp[2] & gp[1] & gp[0] & carry_in);

    matrixflow_cla4_cell b0(.a(a[3:0]), .b(b[3:0]), .carry_in(c[0]),
        .sum(s0), .carry_out(), .group_propagate(gp[0]), .group_generate(gg[0]));
    matrixflow_cla4_cell b1(.a(a[7:4]), .b(b[7:4]), .carry_in(c[1]),
        .sum(s1), .carry_out(), .group_propagate(gp[1]), .group_generate(gg[1]));
    matrixflow_cla4_cell b2(.a(a[11:8]), .b(b[11:8]), .carry_in(c[2]),
        .sum(s2), .carry_out(), .group_propagate(gp[2]), .group_generate(gg[2]));
    matrixflow_cla4_cell b3(.a(a[15:12]), .b(b[15:12]), .carry_in(c[3]),
        .sum(s3), .carry_out(), .group_propagate(gp[3]), .group_generate(gg[3]));

    assign sum = {s3, s2, s1, s0};
endmodule
