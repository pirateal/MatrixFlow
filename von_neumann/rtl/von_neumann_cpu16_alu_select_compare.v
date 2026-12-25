// Experimental duplicate: isolates selector topology from ALU carry topology.
// SELECT_LAYOUT=0 priority mux; SELECT_LAYOUT=1 shared masked-OR.
// 16-bit ALU reference and MatrixFlow 4x4 carry-lattice candidate.
// ALU_LAYOUT=0 uses native RTL arithmetic.
// ALU_LAYOUT=1 forms four 4-bit groups with local ripple equations and
// group generate/propagate carry lookahead across the four groups.
module von_neumann_cpu16_alu_select_compare #(
    parameter ALU_LAYOUT = 0,
    parameter SELECT_LAYOUT = 1
) (
    input wire [3:0] opcode,
    input wire [15:0] operand_a,
    input wire [15:0] operand_b,
    output wire [15:0] result,
    output wire carry_out
);
    // Shared one-hot opcode decode; each layout uses the same output selection form.
    wire select_add = (opcode == 4'h2);
    wire select_xor = (opcode == 4'h3);
    wire select_and = (opcode == 4'h4);
    wire select_or  = (opcode == 4'h5);
    // XOR, AND and OR share the same two disjoint bit planes:
    // OR(A,B) = (A XOR B) OR (A AND B).
    wire select_xor_or = select_xor | select_or;
    wire select_and_or = select_and | select_or;
    wire [15:0] bitwise_p = operand_a ^ operand_b;
    wire [15:0] bitwise_g = operand_a & operand_b;

    generate
        if (ALU_LAYOUT == 0) begin : reference_alu
            wire [16:0] add_result = {1'b0, operand_a} + {1'b0, operand_b};
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? add_result[15:0] :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & add_result[15:0]) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & add_result[16];
        end else if (ALU_LAYOUT == 1) begin : matrixflow_4x4_lattice
            wire [15:0] p = bitwise_p;
            wire [15:0] g = bitwise_g;
            wire [3:0] group_p;
            wire [3:0] group_g;
            wire [4:0] group_carry;
            assign group_carry[0] = 1'b0;

            genvar group_index;
            for (group_index = 0; group_index < 4; group_index = group_index + 1) begin : groups
                wire [4:0] local_carry;
                assign local_carry[0] = 1'b0;
                assign local_carry[1] = g[group_index*4+0] |
                    (p[group_index*4+0] & local_carry[0]);
                assign local_carry[2] = g[group_index*4+1] |
                    (p[group_index*4+1] & local_carry[1]);
                assign local_carry[3] = g[group_index*4+2] |
                    (p[group_index*4+2] & local_carry[2]);
                assign local_carry[4] = g[group_index*4+3] |
                    (p[group_index*4+3] & local_carry[3]);
                assign group_p[group_index] =
                    &p[group_index*4 +: 4];
                assign group_g[group_index] = local_carry[4];
            end

            // Parallel group carry equations: four groups, explicit lookahead.
            assign group_carry[1] = group_g[0];
            assign group_carry[2] = group_g[1] | (group_p[1] & group_g[0]);
            assign group_carry[3] = group_g[2] | (group_p[2] & group_g[1]) |
                (group_p[2] & group_p[1] & group_g[0]);
            assign group_carry[4] = group_g[3] | (group_p[3] & group_g[2]) |
                (group_p[3] & group_p[2] & group_g[1]) |
                (group_p[3] & group_p[2] & group_p[1] & group_g[0]);

            // Recompute each 4-bit group's sum with its incoming group carry.
            wire [15:0] lattice_sum;
            genvar bit_index;
            for (bit_index = 0; bit_index < 16; bit_index = bit_index + 1) begin : sum_plane
                wire c0, c1, c2, c3;
                assign c0 = group_carry[bit_index/4];
                assign c1 = g[bit_index/4*4] |
                    (p[bit_index/4*4] & c0);
                assign c2 = g[bit_index/4*4+1] |
                    (p[bit_index/4*4+1] & c1);
                assign c3 = g[bit_index/4*4+2] |
                    (p[bit_index/4*4+2] & c2);
                if ((bit_index % 4) == 0) begin
                    assign lattice_sum[bit_index] = p[bit_index] ^ c0;
                end else if ((bit_index % 4) == 1) begin
                    assign lattice_sum[bit_index] = p[bit_index] ^ c1;
                end else if ((bit_index % 4) == 2) begin
                    assign lattice_sum[bit_index] = p[bit_index] ^ c2;
                end else begin
                    assign lattice_sum[bit_index] = p[bit_index] ^ c3;
                end
            end

            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? lattice_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & lattice_sum) |
                ({16{select_xor_or}} & p) |
                ({16{select_and_or}} & g);
            end
            assign carry_out = select_add & group_carry[4];
        end else if (ALU_LAYOUT == 2) begin : matrixflow_prefix16
            wire [15:0] p0 = bitwise_p;
            wire [15:0] g0 = bitwise_g;
            wire [15:0] p1, g1, p2, g2, p3, g3, p4, g4;
            genvar i1, i2, i3, i4;
            // Four prefix stages combine ranges of 1, 2, 4 and 8 bits.
            for (i1 = 0; i1 < 16; i1 = i1 + 1) begin : prefix_stage1
                if (i1 >= 1) begin
                    assign g1[i1] = g0[i1] | (p0[i1] & g0[i1-1]);
                    assign p1[i1] = p0[i1] & p0[i1-1];
                end else begin assign g1[i1] = g0[i1]; assign p1[i1] = p0[i1]; end
            end
            for (i2 = 0; i2 < 16; i2 = i2 + 1) begin : prefix_stage2
                if (i2 >= 2) begin
                    assign g2[i2] = g1[i2] | (p1[i2] & g1[i2-2]);
                    assign p2[i2] = p1[i2] & p1[i2-2];
                end else begin assign g2[i2] = g1[i2]; assign p2[i2] = p1[i2]; end
            end
            for (i3 = 0; i3 < 16; i3 = i3 + 1) begin : prefix_stage3
                if (i3 >= 4) begin
                    assign g3[i3] = g2[i3] | (p2[i3] & g2[i3-4]);
                    assign p3[i3] = p2[i3] & p2[i3-4];
                end else begin assign g3[i3] = g2[i3]; assign p3[i3] = p2[i3]; end
            end
            for (i4 = 0; i4 < 16; i4 = i4 + 1) begin : prefix_stage4
                if (i4 >= 8) begin
                    assign g4[i4] = g3[i4] | (p3[i4] & g3[i4-8]);
                    assign p4[i4] = p3[i4] & p3[i4-8];
                end else begin assign g4[i4] = g3[i4]; assign p4[i4] = p3[i4]; end
            end
            wire [15:0] prefix_sum;
            assign prefix_sum[0] = p0[0];
            genvar bit_pos;
            for (bit_pos = 1; bit_pos < 16; bit_pos = bit_pos + 1) begin : prefix_sum_bits
                assign prefix_sum[bit_pos] = p0[bit_pos] ^ g4[bit_pos-1];
            end
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? prefix_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & prefix_sum) |
                ({16{select_xor_or}} & p0) |
                ({16{select_and_or}} & g0);
            end
            assign carry_out = select_add & g4[15];
        end else if (ALU_LAYOUT == 3) begin : matrixflow_brent_kung16
            wire [15:0] prefix_sum;
            wire prefix_carry;
            matrixflow_brent_kung_adder #(.WIDTH(16)) prefix_adder (
                .a(operand_a), .b(operand_b), .carry_in(1'b0),
                .sum(prefix_sum), .carry_out(prefix_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? prefix_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & prefix_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & prefix_carry;
        end else if (ALU_LAYOUT == 4) begin : matrixflow_4x4_local_lookahead
            wire [15:0] p = bitwise_p;
            wire [15:0] g = bitwise_g;
            wire [3:0] group_p;
            wire [3:0] group_g;
            wire [4:0] group_carry;
            wire [15:0] lookahead_sum;
            assign group_carry[0] = 1'b0;

            genvar group_index;
            for (group_index = 0; group_index < 4; group_index = group_index + 1) begin : groups
                wire p0, p1, p2, p3;
                wire g0, g1, g2, g3;
                wire c0, c1, c2, c3, c4;
                assign p0 = p[group_index*4+0];
                assign p1 = p[group_index*4+1];
                assign p2 = p[group_index*4+2];
                assign p3 = p[group_index*4+3];
                assign g0 = g[group_index*4+0];
                assign g1 = g[group_index*4+1];
                assign g2 = g[group_index*4+2];
                assign g3 = g[group_index*4+3];

                assign group_p[group_index] = p0 & p1 & p2 & p3;
                // Closed-form local group generate; no ripple chain is used.
                assign group_g[group_index] =
                    g3 | (p3 & g2) | (p3 & p2 & g1) |
                    (p3 & p2 & p1 & g0);

                assign c0 = group_carry[group_index];
                assign c1 = g0 | (p0 & c0);
                assign c2 = g1 | (p1 & g0) | (p1 & p0 & c0);
                assign c3 = g2 | (p2 & g1) | (p2 & p1 & g0) |
                    (p2 & p1 & p0 & c0);
                assign c4 = group_g[group_index] |
                    (group_p[group_index] & c0);

                assign lookahead_sum[group_index*4+0] = p0 ^ c0;
                assign lookahead_sum[group_index*4+1] = p1 ^ c1;
                assign lookahead_sum[group_index*4+2] = p2 ^ c2;
                assign lookahead_sum[group_index*4+3] = p3 ^ c3;
                assign group_carry[group_index+1] = c4;
            end

            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? lookahead_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & lookahead_sum) |
                ({16{select_xor_or}} & p) |
                ({16{select_and_or}} & g);
            end
            assign carry_out = select_add & group_carry[4];
        end else if (ALU_LAYOUT == 10) begin : matrixflow_hierarchical_2x2_group_prefix
            wire [15:0] hierarchy_sum;
            wire hierarchy_carry;
            matrixflow_hierarchical_4x4_prefix16 hierarchy_adder (
                .a(operand_a), .b(operand_b),
                .sum(hierarchy_sum), .carry_out(hierarchy_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? hierarchy_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & hierarchy_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & hierarchy_carry;
        end else if (ALU_LAYOUT == 9) begin : matrixflow_direct_local_parallel_group_prefix
            wire [15:0] hybrid_sum;
            wire hybrid_carry;
            matrixflow_hybrid_4x4_prefix16 hybrid_adder (
                .a(operand_a), .b(operand_b),
                .sum(hybrid_sum), .carry_out(hybrid_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? hybrid_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & hybrid_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & hybrid_carry;
        end else if (ALU_LAYOUT == 8) begin : matrixflow_sparse_8x2_prefix_lattice
            wire [15:0] sparse_sum;
            wire sparse_carry;
            matrixflow_sparse_partitioned16 sparse_adder (
                .a(operand_a), .b(operand_b),
                .sum(sparse_sum), .carry_out(sparse_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? sparse_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & sparse_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & sparse_carry;
        end else if (ALU_LAYOUT == 7) begin : matrixflow_balanced_8x2_lattice
            wire [15:0] balanced_sum;
            wire balanced_carry;
            matrixflow_balanced_partitioned16 balanced_adder (
                .a(operand_a), .b(operand_b),
                .sum(balanced_sum), .carry_out(balanced_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? balanced_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & balanced_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & balanced_carry;
        end else begin : matrixflow_partitioned_lattice_candidate
            wire [15:0] partition_sum;
            wire partition_carry;
            localparam GROUP_SIZE = (ALU_LAYOUT == 5) ? 2 : 8;
            matrixflow_partitioned_lookahead16 #(.GROUP_SIZE(GROUP_SIZE)) partitioned_adder (
                .a(operand_a), .b(operand_b), .sum(partition_sum), .carry_out(partition_carry)
            );
            if (SELECT_LAYOUT == 0) begin : priority_mux
                assign result =
                select_add ? partition_sum :
                select_xor ? bitwise_p :
                select_and ? bitwise_g :
                select_or ? (bitwise_p | bitwise_g) : 16'h0000;
            end else begin : masked_or
                assign result =
                ({16{select_add}} & partition_sum) |
                ({16{select_xor_or}} & bitwise_p) |
                ({16{select_and_or}} & bitwise_g);
            end
            assign carry_out = select_add & partition_carry;
        end
    endgenerate
endmodule

// Experimental regular partitioned carry lattice. GROUP_SIZE=2 gives 8x2;
// GROUP_SIZE=8 gives 2x8. Each group exports propagate/generate summaries.
module matrixflow_partitioned_lookahead16 #(
    parameter GROUP_SIZE = 2
) (
    input wire [15:0] a,
    input wire [15:0] b,
    output wire [15:0] sum,
    output wire carry_out
);
    localparam GROUPS = 16 / GROUP_SIZE;
    wire [15:0] p = a ^ b;
    wire [15:0] g = a & b;
    wire [GROUPS-1:0] group_p, group_g;
    wire [GROUPS:0] group_carry;
    assign group_carry[0] = 1'b0;
    genvar group_index, bit_index;
    generate
      for (group_index=0; group_index<GROUPS; group_index=group_index+1) begin: group_lanes
        wire [GROUP_SIZE:0] gen_carry;
        wire [GROUP_SIZE:0] sum_carry;
        assign gen_carry[0] = 1'b0;
        assign sum_carry[0] = group_carry[group_index];
        assign group_p[group_index] = &p[group_index*GROUP_SIZE +: GROUP_SIZE];
        for (bit_index=0; bit_index<GROUP_SIZE; bit_index=bit_index+1) begin: local_bits
          assign gen_carry[bit_index+1] = g[group_index*GROUP_SIZE+bit_index] |
              (p[group_index*GROUP_SIZE+bit_index] & gen_carry[bit_index]);
          assign sum_carry[bit_index+1] = g[group_index*GROUP_SIZE+bit_index] |
              (p[group_index*GROUP_SIZE+bit_index] & sum_carry[bit_index]);
          assign sum[group_index*GROUP_SIZE+bit_index] =
              p[group_index*GROUP_SIZE+bit_index] ^ sum_carry[bit_index];
        end
        assign group_g[group_index] = gen_carry[GROUP_SIZE];
        assign group_carry[group_index+1] = group_g[group_index] |
            (group_p[group_index] & group_carry[group_index]);
      end
    endgenerate
    assign carry_out = group_carry[GROUPS];
endmodule


// Experimental 8x2 carry lattice with a balanced three-stage prefix network
// across the eight 2-bit lane summaries. Each lane computes local P/G;
// Kogge-Stone-style summary stages combine distances 1, 2 and 4.
module matrixflow_balanced_partitioned16 (
    input wire [15:0] a,
    input wire [15:0] b,
    output wire [15:0] sum,
    output wire carry_out
);
    wire [15:0] p = a ^ b;
    wire [15:0] g = a & b;
    wire [7:0] lane_p, lane_g;
    wire [7:0] p1, g1, p2, g2, p4, g4;
    wire [8:0] lane_carry;
    genvar lane;

    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : lanes
            wire c0;
            wire c1;
            assign lane_p[lane] = p[lane*2] & p[lane*2+1];
            assign lane_g[lane] = g[lane*2+1] |
                (p[lane*2+1] & g[lane*2]);
            assign c0 = lane_carry[lane];
            assign c1 = g[lane*2] | (p[lane*2] & c0);
            assign sum[lane*2] = p[lane*2] ^ c0;
            assign sum[lane*2+1] = p[lane*2+1] ^ c1;
        end
    endgenerate

    // Prefix stage 1: combine adjacent 2-bit lane summaries.
    genvar i1, i2, i4;
    generate
        for (i1 = 0; i1 < 8; i1 = i1 + 1) begin : prefix_1
            if (i1 >= 1) begin
                assign g1[i1] = lane_g[i1] | (lane_p[i1] & lane_g[i1-1]);
                assign p1[i1] = lane_p[i1] & lane_p[i1-1];
            end else begin
                assign g1[i1] = lane_g[i1];
                assign p1[i1] = lane_p[i1];
            end
        end
        // Prefix stage 2: combine summaries two lanes apart.
        for (i2 = 0; i2 < 8; i2 = i2 + 1) begin : prefix_2
            if (i2 >= 2) begin
                assign g2[i2] = g1[i2] | (p1[i2] & g1[i2-2]);
                assign p2[i2] = p1[i2] & p1[i2-2];
            end else begin
                assign g2[i2] = g1[i2];
                assign p2[i2] = p1[i2];
            end
        end
        // Prefix stage 3: combine summaries four lanes apart.
        for (i4 = 0; i4 < 8; i4 = i4 + 1) begin : prefix_4
            if (i4 >= 4) begin
                assign g4[i4] = g2[i4] | (p2[i4] & g2[i4-4]);
                assign p4[i4] = p2[i4] & p2[i4-4];
            end else begin
                assign g4[i4] = g2[i4];
                assign p4[i4] = p2[i4];
            end
        end
    endgenerate

    assign lane_carry[0] = 1'b0;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : prefix_carries
            assign lane_carry[lane+1] = g4[lane];
        end
    endgenerate
    assign carry_out = lane_carry[8];
endmodule


// Experimental sparse hierarchical prefix over eight 2-bit lanes.
// Four lane pairs form two 4-lane summaries, then an 8-lane summary.
// A downsweep derives the intermediate lane carries with fewer prefix nodes
// than the dense distance-1/2/4 network in matrixflow_balanced_partitioned16.
module matrixflow_sparse_partitioned16 (
    input wire [15:0] a,
    input wire [15:0] b,
    output wire [15:0] sum,
    output wire carry_out
);
    wire [15:0] p = a ^ b;
    wire [15:0] g = a & b;
    wire [7:0] lane_p, lane_g;
    wire [3:0] pair_p, pair_g;
    wire [1:0] quad_p, quad_g;
    wire [8:0] lane_carry;
    genvar lane;

    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : lanes
            wire carry_bit1;
            assign lane_p[lane] = p[lane*2] & p[lane*2+1];
            assign lane_g[lane] = g[lane*2+1] |
                (p[lane*2+1] & g[lane*2]);
            assign carry_bit1 = g[lane*2] |
                (p[lane*2] & lane_carry[lane]);
            assign sum[lane*2] = p[lane*2] ^ lane_carry[lane];
            assign sum[lane*2+1] = p[lane*2+1] ^ carry_bit1;
        end
    endgenerate

    // Upsweep level 1: four adjacent lane-pair summaries.
    genvar pair_index;
    generate
        for (pair_index = 0; pair_index < 4; pair_index = pair_index + 1) begin : pairs
            assign pair_p[pair_index] =
                lane_p[pair_index*2] & lane_p[pair_index*2+1];
            assign pair_g[pair_index] =
                lane_g[pair_index*2+1] |
                (lane_p[pair_index*2+1] & lane_g[pair_index*2]);
        end
    endgenerate

    // Upsweep level 2: two four-lane summaries.
    genvar quad_index;
    generate
        for (quad_index = 0; quad_index < 2; quad_index = quad_index + 1) begin : quads
            assign quad_p[quad_index] =
                pair_p[quad_index*2] & pair_p[quad_index*2+1];
            assign quad_g[quad_index] =
                pair_g[quad_index*2+1] |
                (pair_p[quad_index*2+1] & pair_g[quad_index*2]);
        end
    endgenerate

    // Downsweep: prefix carries at every two-bit lane boundary.
    assign lane_carry[0] = 1'b0;
    assign lane_carry[1] = lane_g[0];
    assign lane_carry[2] = pair_g[0];
    assign lane_carry[3] = lane_g[2] | (lane_p[2] & pair_g[0]);
    assign lane_carry[4] = quad_g[0];
    assign lane_carry[5] = lane_g[4] | (lane_p[4] & quad_g[0]);
    assign lane_carry[6] = pair_g[2] | (pair_p[2] & quad_g[0]);
    assign lane_carry[7] = lane_g[6] | (lane_p[6] & lane_carry[6]);
    assign lane_carry[8] = quad_g[1] | (quad_p[1] & quad_g[0]);
    assign carry_out = lane_carry[8];
endmodule


// Hybrid 4x4 candidate: direct local carry equations within each lane,
// plus parallel lookahead equations across the four lane summaries.
module matrixflow_hybrid_4x4_prefix16 (
    input wire [15:0] a,
    input wire [15:0] b,
    output wire [15:0] sum,
    output wire carry_out
);
    wire [15:0] p = a ^ b;
    wire [15:0] g = a & b;
    wire [3:0] group_p, group_g;
    wire [4:0] group_carry;
    genvar group_index;

    generate
        for (group_index = 0; group_index < 4; group_index = group_index + 1) begin : groups
            wire p0, p1, p2, p3;
            wire g0, g1, g2, g3;
            wire c0, c1, c2, c3;
            assign p0 = p[group_index*4+0];
            assign p1 = p[group_index*4+1];
            assign p2 = p[group_index*4+2];
            assign p3 = p[group_index*4+3];
            assign g0 = g[group_index*4+0];
            assign g1 = g[group_index*4+1];
            assign g2 = g[group_index*4+2];
            assign g3 = g[group_index*4+3];

            assign group_p[group_index] = p0 & p1 & p2 & p3;
            assign group_g[group_index] =
                g3 | (p3 & g2) | (p3 & p2 & g1) |
                (p3 & p2 & p1 & g0);

            assign c0 = group_carry[group_index];
            assign c1 = g0 | (p0 & c0);
            assign c2 = g1 | (p1 & g0) | (p1 & p0 & c0);
            assign c3 = g2 | (p2 & g1) | (p2 & p1 & g0) |
                (p2 & p1 & p0 & c0);
            assign sum[group_index*4+0] = p0 ^ c0;
            assign sum[group_index*4+1] = p1 ^ c1;
            assign sum[group_index*4+2] = p2 ^ c2;
            assign sum[group_index*4+3] = p3 ^ c3;
        end
    endgenerate

    // Explicit four-group lookahead; group carries are not serially chained.
    assign group_carry[0] = 1'b0;
    assign group_carry[1] = group_g[0];
    assign group_carry[2] = group_g[1] | (group_p[1] & group_g[0]);
    assign group_carry[3] = group_g[2] |
        (group_p[2] & group_g[1]) |
        (group_p[2] & group_p[1] & group_g[0]);
    assign group_carry[4] = group_g[3] |
        (group_p[3] & group_g[2]) |
        (group_p[3] & group_p[2] & group_g[1]) |
        (group_p[3] & group_p[2] & group_p[1] & group_g[0]);
    assign carry_out = group_carry[4];
endmodule


// Experimental 2x2 hierarchy over four 4-bit groups.
// Each local lane uses direct carry equations; the inter-lane network first
// forms two pair summaries, then joins the pair summaries for carry-out.
module matrixflow_hierarchical_4x4_prefix16 (
    input wire [15:0] a,
    input wire [15:0] b,
    output wire [15:0] sum,
    output wire carry_out
);
    wire [15:0] p = a ^ b;
    wire [15:0] g = a & b;
    wire [3:0] group_p, group_g;
    wire [1:0] pair_p, pair_g;
    wire [4:0] group_carry;
    genvar group_index;

    generate
        for (group_index = 0; group_index < 4; group_index = group_index + 1) begin : groups
            wire p0, p1, p2, p3;
            wire g0, g1, g2, g3;
            wire c0, c1, c2, c3;
            assign p0 = p[group_index*4+0];
            assign p1 = p[group_index*4+1];
            assign p2 = p[group_index*4+2];
            assign p3 = p[group_index*4+3];
            assign g0 = g[group_index*4+0];
            assign g1 = g[group_index*4+1];
            assign g2 = g[group_index*4+2];
            assign g3 = g[group_index*4+3];

            assign group_p[group_index] = p0 & p1 & p2 & p3;
            assign group_g[group_index] =
                g3 | (p3 & g2) | (p3 & p2 & g1) |
                (p3 & p2 & p1 & g0);

            assign c0 = group_carry[group_index];
            assign c1 = g0 | (p0 & c0);
            assign c2 = g1 | (p1 & g0) | (p1 & p0 & c0);
            assign c3 = g2 | (p2 & g1) | (p2 & p1 & g0) |
                (p2 & p1 & p0 & c0);
            assign sum[group_index*4+0] = p0 ^ c0;
            assign sum[group_index*4+1] = p1 ^ c1;
            assign sum[group_index*4+2] = p2 ^ c2;
            assign sum[group_index*4+3] = p3 ^ c3;
        end
    endgenerate

    // Build four-group summaries as two adjacent 2-group pairs.
    assign pair_p[0] = group_p[0] & group_p[1];
    assign pair_g[0] = group_g[1] | (group_p[1] & group_g[0]);
    assign pair_p[1] = group_p[2] & group_p[3];
    assign pair_g[1] = group_g[3] | (group_p[3] & group_g[2]);

    assign group_carry[0] = 1'b0;
    assign group_carry[1] = group_g[0];
    assign group_carry[2] = pair_g[0];
    assign group_carry[3] = group_g[2] | (group_p[2] & pair_g[0]);
    assign group_carry[4] = pair_g[1] | (pair_p[1] & pair_g[0]);
    assign carry_out = group_carry[4];
endmodule
