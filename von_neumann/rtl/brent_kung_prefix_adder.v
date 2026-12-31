// Brent-Kung-style prefix network over 4-bit local arithmetic lanes.
// WIDTH must be a multiple of four and contain a power-of-two number of lanes.
module matrixflow_brent_kung_adder #(
    parameter WIDTH = 32,
    parameter BLOCKS = WIDTH / 4,
    parameter STAGES = $clog2(BLOCKS),
    parameter TOTAL_STAGES = (2 * STAGES) - 1
) (
    input wire [WIDTH-1:0] a,
    input wire [WIDTH-1:0] b,
    input wire carry_in,
    output wire [WIDTH-1:0] sum,
    output wire carry_out
);
    wire [BLOCKS-1:0] block_p, block_g;
    wire [BLOCKS-1:0] p_stage [0:TOTAL_STAGES];
    wire [BLOCKS-1:0] g_stage [0:TOTAL_STAGES];
    wire [BLOCKS:0] block_carry;

    genvar k, s, i;
    generate
        for (k = 0; k < BLOCKS; k = k + 1) begin: lanes
            wire [3:0] unused_sum;
            wire unused_carry;
            matrixflow_cla4_cell summary_cell (
                .a(a[k*4 +: 4]), .b(b[k*4 +: 4]), .carry_in(1'b0),
                .sum(unused_sum), .carry_out(unused_carry),
                .group_propagate(block_p[k]), .group_generate(block_g[k])
            );

            if (k == 0) begin: first_lane
                assign block_carry[k] = carry_in;
            end else begin: later_lane
                assign block_carry[k] =
                    g_stage[TOTAL_STAGES][k-1] |
                    (p_stage[TOTAL_STAGES][k-1] & carry_in);
            end

            wire [3:0] lane_sum;
            wire lane_carry, lane_gp, lane_gg;
            matrixflow_cla4_cell result_cell (
                .a(a[k*4 +: 4]), .b(b[k*4 +: 4]),
                .carry_in(block_carry[k]), .sum(lane_sum),
                .carry_out(lane_carry),
                .group_propagate(lane_gp), .group_generate(lane_gg)
            );
            assign sum[k*4 +: 4] = lane_sum;
            if (k == BLOCKS-1) begin: final_lane
                assign carry_out = lane_carry;
            end
        end

        for (i = 0; i < BLOCKS; i = i + 1) begin: prefix_seed
            assign p_stage[0][i] = block_p[i];
            assign g_stage[0][i] = block_g[i];
        end

        // Up-sweep: construct summaries at power-of-two boundaries.
        for (s = 0; s < STAGES; s = s + 1) begin: upsweep
            for (i = 0; i < BLOCKS; i = i + 1) begin: nodes
                if (((i + 1) % (1 << (s + 1))) == 0) begin: combine
                    assign p_stage[s+1][i] =
                        p_stage[s][i] & p_stage[s][i-(1 << s)];
                    assign g_stage[s+1][i] =
                        g_stage[s][i] |
                        (p_stage[s][i] & g_stage[s][i-(1 << s)]);
                end else begin: pass_value
                    assign p_stage[s+1][i] = p_stage[s][i];
                    assign g_stage[s+1][i] = g_stage[s][i];
                end
            end
        end

        // Down-sweep: fill the intervening prefixes with fewer nodes than
        // a dense Kogge-Stone network.
        for (s = 0; s < STAGES-1; s = s + 1) begin: downsweep
            localparam integer DIST = 1 << (STAGES - 2 - s);
            localparam integer FIRST = (3 * DIST) - 1;
            localparam integer STRIDE = 2 * DIST;
            for (i = 0; i < BLOCKS; i = i + 1) begin: nodes
                if ((i >= FIRST) && (((i - FIRST) % STRIDE) == 0)) begin: combine
                    assign p_stage[STAGES+s+1][i] =
                        p_stage[STAGES+s][i] &
                        p_stage[STAGES+s][i-DIST];
                    assign g_stage[STAGES+s+1][i] =
                        g_stage[STAGES+s][i] |
                        (p_stage[STAGES+s][i] & g_stage[STAGES+s][i-DIST]);
                end else begin: pass_value
                    assign p_stage[STAGES+s+1][i] = p_stage[STAGES+s][i];
                    assign g_stage[STAGES+s+1][i] = g_stage[STAGES+s][i];
                end
            end
        end
    endgenerate
endmodule

module matrixflow_brent_kung_adder32 (
    input wire [31:0] a, b, input wire carry_in,
    output wire [31:0] sum, output wire carry_out
);
    matrixflow_brent_kung_adder #(.WIDTH(32)) core(
        .a(a), .b(b), .carry_in(carry_in), .sum(sum), .carry_out(carry_out)
    );
endmodule

module matrixflow_brent_kung_adder64 (
    input wire [63:0] a, b, input wire carry_in,
    output wire [63:0] sum, output wire carry_out
);
    matrixflow_brent_kung_adder #(.WIDTH(64)) core(
        .a(a), .b(b), .carry_in(carry_in), .sum(sum), .carry_out(carry_out)
    );
endmodule
