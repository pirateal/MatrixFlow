// Four-bit carry-lookahead cell.
// Group propagate/generate are exposed so cells can be composed hierarchically.
module matrixflow_cla4_cell (
    input  wire [3:0] a,
    input  wire [3:0] b,
    input  wire       carry_in,
    output wire [3:0] sum,
    output wire       carry_out,
    output wire       group_propagate,
    output wire       group_generate
);
    wire [3:0] p;
    wire [3:0] g;
    wire c1, c2, c3;

    assign p = a ^ b;
    assign g = a & b;

    assign c1 = g[0] | (p[0] & carry_in);
    assign c2 = g[1] | (p[1] & g[0]) |
                (p[1] & p[0] & carry_in);
    assign c3 = g[2] | (p[2] & g[1]) |
                (p[2] & p[1] & g[0]) |
                (p[2] & p[1] & p[0] & carry_in);
    assign carry_out = g[3] | (p[3] & g[2]) |
                       (p[3] & p[2] & g[1]) |
                       (p[3] & p[2] & p[1] & g[0]) |
                       (p[3] & p[2] & p[1] & p[0] & carry_in);

    assign sum = p ^ {carry_out, c3, c2, c1};
    assign group_propagate = &p;
    assign group_generate = g[3] | (p[3] & g[2]) |
                            (p[3] & p[2] & g[1]) |
                            (p[3] & p[2] & p[1] & g[0]);
endmodule
