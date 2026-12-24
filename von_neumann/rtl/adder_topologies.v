// Identical 8-bit adder interfaces for structural comparison.
// matrixflow_prefix_adder8 is an expanded sum-of-products lookahead network.
// It is deliberately NOT described as a balanced prefix tree.

module matrixflow_ripple_adder8 (
    input wire [7:0] a, b,
    input wire carry_in,
    output wire [7:0] sum,
    output wire carry_out
);
    wire [8:0] carry;
    assign carry[0] = carry_in;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin: bit_cells
            matrixflow_full_adder_cell fa (
                .a(a[i]), .b(b[i]), .carry_in(carry[i]),
                .sum(sum[i]), .carry_out(carry[i+1])
            );
        end
    endgenerate
    assign carry_out = carry[8];
endmodule

module matrixflow_block_cla_adder8 (
    input wire [7:0] a, b,
    input wire carry_in,
    output wire [7:0] sum,
    output wire carry_out
);
    wire [3:0] low_sum, high_sum;
    wire low_carry;
    wire low_gp, low_gg, high_gp, high_gg;
    matrixflow_cla4_cell low (
        .a(a[3:0]), .b(b[3:0]), .carry_in(carry_in),
        .sum(low_sum), .carry_out(low_carry),
        .group_propagate(low_gp), .group_generate(low_gg)
    );
    matrixflow_cla4_cell high (
        .a(a[7:4]), .b(b[7:4]), .carry_in(low_carry),
        .sum(high_sum), .carry_out(carry_out),
        .group_propagate(high_gp), .group_generate(high_gg)
    );
    assign sum = {high_sum, low_sum};
endmodule

// Expanded flat carry equations: useful as a high-fan-in lookahead reference.
module matrixflow_prefix_adder8 (
    input wire [7:0] a, b,
    input wire carry_in,
    output wire [7:0] sum,
    output wire carry_out
);
    wire [7:0] p = a ^ b;
    wire [7:0] g = a & b;
    wire c1, c2, c3, c4, c5, c6, c7, c8;
    assign c1 = g[0] | (p[0] & carry_in);
    assign c2 = g[1] | (p[1] & g[0]) | (p[1] & p[0] & carry_in);
    assign c3 = g[2] | (p[2] & g[1]) | (p[2] & p[1] & g[0]) |
                (p[2] & p[1] & p[0] & carry_in);
    assign c4 = g[3] | (p[3] & g[2]) | (p[3] & p[2] & g[1]) |
                (p[3] & p[2] & p[1] & g[0]) |
                (p[3] & p[2] & p[1] & p[0] & carry_in);
    assign c5 = g[4] | (p[4] & g[3]) | (p[4] & p[3] & g[2]) |
                (p[4] & p[3] & p[2] & g[1]) |
                (p[4] & p[3] & p[2] & p[1] & g[0]) |
                (p[4] & p[3] & p[2] & p[1] & p[0] & carry_in);
    assign c6 = g[5] | (p[5] & g[4]) | (p[5] & p[4] & g[3]) |
                (p[5] & p[4] & p[3] & g[2]) |
                (p[5] & p[4] & p[3] & p[2] & g[1]) |
                (p[5] & p[4] & p[3] & p[2] & p[1] & g[0]) |
                (p[5] & p[4] & p[3] & p[2] & p[1] & p[0] & carry_in);
    assign c7 = g[6] | (p[6] & g[5]) | (p[6] & p[5] & g[4]) |
                (p[6] & p[5] & p[4] & g[3]) |
                (p[6] & p[5] & p[4] & p[3] & g[2]) |
                (p[6] & p[5] & p[4] & p[3] & p[2] & g[1]) |
                (p[6] & p[5] & p[4] & p[3] & p[2] & p[1] & g[0]) |
                (p[6] & p[5] & p[4] & p[3] & p[2] & p[1] & p[0] & carry_in);
    assign c8 = g[7] | (p[7] & g[6]) | (p[7] & p[6] & g[5]) |
                (p[7] & p[6] & p[5] & g[4]) |
                (p[7] & p[6] & p[5] & p[4] & g[3]) |
                (p[7] & p[6] & p[5] & p[4] & p[3] & g[2]) |
                (p[7] & p[6] & p[5] & p[4] & p[3] & p[2] & g[1]) |
                (p[7] & p[6] & p[5] & p[4] & p[3] & p[2] & p[1] & g[0]) |
                (p[7] & p[6] & p[5] & p[4] & p[3] & p[2] & p[1] & p[0] & carry_in);
    assign sum = p ^ {c7, c6, c5, c4, c3, c2, c1, carry_in};
    assign carry_out = c8;
endmodule

// Hierarchical 2/4/8-bit group-prefix network.
// Group (P,G) pairs are combined with G_hi:lo = G_hi | P_hi & G_lo.
module matrixflow_hierarchical_prefix_adder8 (
    input wire [7:0] a, b,
    input wire carry_in,
    output wire [7:0] sum,
    output wire carry_out
);
    wire [7:0] p = a ^ b;
    wire [7:0] g = a & b;

    wire p10, g10, p32, g32, p54, g54, p76, g76;
    wire p30, g30, p74, g74, p70, g70;
    wire c1, c2, c3, c4, c5, c6, c7, c8;

    assign p10 = p[1] & p[0];
    assign g10 = g[1] | (p[1] & g[0]);
    assign p32 = p[3] & p[2];
    assign g32 = g[3] | (p[3] & g[2]);
    assign p54 = p[5] & p[4];
    assign g54 = g[5] | (p[5] & g[4]);
    assign p76 = p[7] & p[6];
    assign g76 = g[7] | (p[7] & g[6]);

    assign p30 = p32 & p10;
    assign g30 = g32 | (p32 & g10);
    assign p74 = p76 & p54;
    assign g74 = g76 | (p76 & g54);
    assign p70 = p74 & p30;
    assign g70 = g74 | (p74 & g30);

    assign c1 = g[0] | (p[0] & carry_in);
    assign c2 = g10 | (p10 & carry_in);
    assign c3 = g[2] | (p[2] & c2);
    assign c4 = g30 | (p30 & carry_in);
    assign c5 = g[4] | (p[4] & c4);
    assign c6 = g54 | (p54 & c4);
    assign c7 = g[6] | (p[6] & c6);
    assign c8 = g70 | (p70 & carry_in);

    assign sum = p ^ {c7, c6, c5, c4, c3, c2, c1, carry_in};
    assign carry_out = c8;
endmodule
