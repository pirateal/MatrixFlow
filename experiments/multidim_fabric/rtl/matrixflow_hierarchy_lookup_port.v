// Ready/valid request-response wrapper around the six-axis comparator bank.
// Candidate selection is upstream; this block guarantees atomic capture and
// stable response data while the consumer applies back-pressure.
module matrixflow_hierarchy_lookup_port #(
    parameter CANDIDATES = 4,
    parameter AXIS_WIDTH = 8,
    parameter PAYLOAD_WIDTH = 8,
    parameter COUNT_WIDTH = (CANDIDATES < 2) ? 1 : $clog2(CANDIDATES + 1)
) (
    input wire clk,
    input wire rst,
    input wire req_valid,
    output wire req_ready,
    input wire [CANDIDATES-1:0] req_pattern_valid,
    input wire [CANDIDATES*6-1:0] req_pattern_mask,
    input wire [CANDIDATES*6*AXIS_WIDTH-1:0] req_pattern_values,
    input wire [CANDIDATES*PAYLOAD_WIDTH-1:0] req_pattern_payloads,
    input wire [6*AXIS_WIDTH-1:0] req_query_coordinate,
    output reg resp_valid,
    input wire resp_ready,
    output wire resp_hit,
    output wire resp_ambiguous,
    output wire [PAYLOAD_WIDTH-1:0] resp_payload,
    output wire [COUNT_WIDTH-1:0] resp_comparisons,
    output wire [COUNT_WIDTH-1:0] resp_matching_patterns
);
    reg [CANDIDATES-1:0] pattern_valid_q;
    reg [CANDIDATES*6-1:0] pattern_mask_q;
    reg [CANDIDATES*6*AXIS_WIDTH-1:0] pattern_values_q;
    reg [CANDIDATES*PAYLOAD_WIDTH-1:0] pattern_payloads_q;
    reg [6*AXIS_WIDTH-1:0] query_coordinate_q;

    wire lookup_hit;
    wire lookup_ambiguous;
    wire [PAYLOAD_WIDTH-1:0] lookup_payload;
    wire [COUNT_WIDTH-1:0] lookup_comparisons;
    wire [COUNT_WIDTH-1:0] lookup_matching_patterns;

    assign req_ready = !resp_valid || resp_ready;
    assign resp_hit = lookup_hit;
    assign resp_ambiguous = lookup_ambiguous;
    assign resp_payload = lookup_payload;
    assign resp_comparisons = lookup_comparisons;
    assign resp_matching_patterns = lookup_matching_patterns;

    matrixflow_hierarchy_comparator_bank #(
        .CANDIDATES(CANDIDATES),
        .AXIS_WIDTH(AXIS_WIDTH),
        .PAYLOAD_WIDTH(PAYLOAD_WIDTH)
    ) comparator (
        .pattern_valid(pattern_valid_q),
        .pattern_mask(pattern_mask_q),
        .pattern_values(pattern_values_q),
        .pattern_payloads(pattern_payloads_q),
        .query_coordinate(query_coordinate_q),
        .hit(lookup_hit),
        .ambiguous(lookup_ambiguous),
        .payload(lookup_payload),
        .comparisons(lookup_comparisons),
        .matching_patterns(lookup_matching_patterns)
    );

    always @(posedge clk) begin
        if (rst) begin
            resp_valid <= 1'b0;
            pattern_valid_q <= {CANDIDATES{1'b0}};
            pattern_mask_q <= {(CANDIDATES*6){1'b0}};
            pattern_values_q <= {(CANDIDATES*6*AXIS_WIDTH){1'b0}};
            pattern_payloads_q <= {(CANDIDATES*PAYLOAD_WIDTH){1'b0}};
            query_coordinate_q <= {(6*AXIS_WIDTH){1'b0}};
        end else if (req_ready) begin
            if (req_valid) begin
                pattern_valid_q <= req_pattern_valid;
                pattern_mask_q <= req_pattern_mask;
                pattern_values_q <= req_pattern_values;
                pattern_payloads_q <= req_pattern_payloads;
                query_coordinate_q <= req_query_coordinate;
                resp_valid <= 1'b1;
            end else begin
                resp_valid <= 1'b0;
            end
        end
    end
endmodule
