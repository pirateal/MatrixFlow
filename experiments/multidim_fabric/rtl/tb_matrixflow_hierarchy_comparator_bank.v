module tb_matrixflow_hierarchy_comparator_bank;
    reg [3:0] pattern_valid;
    reg [23:0] pattern_mask;
    reg [191:0] pattern_values;
    reg [31:0] pattern_payloads;
    reg [47:0] query_coordinate;
    wire hit;
    wire ambiguous;
    wire [7:0] payload;
    wire [2:0] comparisons;
    wire [2:0] matching_patterns;

    matrixflow_hierarchy_comparator_bank #(
        .CANDIDATES(4), .AXIS_WIDTH(8), .PAYLOAD_WIDTH(8)
    ) dut (
        .pattern_valid(pattern_valid),
        .pattern_mask(pattern_mask),
        .pattern_values(pattern_values),
        .pattern_payloads(pattern_payloads),
        .query_coordinate(query_coordinate),
        .hit(hit),
        .ambiguous(ambiguous),
        .payload(payload),
        .comparisons(comparisons),
        .matching_patterns(matching_patterns)
    );

    integer axis;
    initial begin
        pattern_valid = 4'b1111;
        pattern_mask = 24'b0;
        pattern_values = 192'b0;
        pattern_payloads = 32'b0;
        query_coordinate = 48'b0;

        // Slot 0: X=1, general answer 0x11.
        pattern_mask[0*6+0] = 1'b1;
        pattern_values[(0*6+0)*8 +: 8] = 8'd1;
        pattern_payloads[0*8 +: 8] = 8'h11;

        // Slot 1: X=1,Y=2, more-specific answer 0x22.
        pattern_mask[1*6+0] = 1'b1;
        pattern_mask[1*6+1] = 1'b1;
        pattern_values[(1*6+0)*8 +: 8] = 8'd1;
        pattern_values[(1*6+1)*8 +: 8] = 8'd2;
        pattern_payloads[1*8 +: 8] = 8'h22;

        // Slot 2: X=3, unrelated answer 0x33.
        pattern_mask[2*6+0] = 1'b1;
        pattern_values[(2*6+0)*8 +: 8] = 8'd3;
        pattern_payloads[2*8 +: 8] = 8'h33;

        // Slot 3: X=1,Z=4, equal-specificity conflicting answer 0x44.
        pattern_mask[3*6+0] = 1'b1;
        pattern_mask[3*6+2] = 1'b1;
        pattern_values[(3*6+0)*8 +: 8] = 8'd1;
        pattern_values[(3*6+2)*8 +: 8] = 8'd4;
        pattern_payloads[3*8 +: 8] = 8'h44;

        // Most-specific match wins over the general X=1 pattern.
        query_coordinate[0*8 +: 8] = 8'd1;
        query_coordinate[1*8 +: 8] = 8'd2;
        query_coordinate[2*8 +: 8] = 8'd0;
        #1;
        if (!hit || ambiguous || payload !== 8'h22 ||
            comparisons !== 3'd4 || matching_patterns !== 3'd2) begin
            $display("FAIL specificity: hit=%b ambiguous=%b payload=%h comparisons=%d matches=%d",
                     hit, ambiguous, payload, comparisons, matching_patterns);
            $fatal(1);
        end

        // Two different equal-specificity answers must report ambiguity.
        query_coordinate[2*8 +: 8] = 8'd4;
        #1;
        if (hit || !ambiguous || payload !== 8'h00 ||
            matching_patterns !== 3'd3) begin
            $display("FAIL ambiguity: hit=%b ambiguous=%b payload=%h matches=%d",
                     hit, ambiguous, payload, matching_patterns);
            $fatal(1);
        end

        // No matching candidate must be an explicit miss.
        query_coordinate[0*8 +: 8] = 8'd9;
        query_coordinate[1*8 +: 8] = 8'd9;
        query_coordinate[2*8 +: 8] = 8'd9;
        #1;
        if (hit || ambiguous || matching_patterns !== 3'd0) begin
            $display("FAIL miss: hit=%b ambiguous=%b matches=%d",
                     hit, ambiguous, matching_patterns);
            $fatal(1);
        end

        $display("PASS: parallel hierarchy comparator bank");
        $finish;
    end
endmodule
