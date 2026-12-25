// Two-stage registered request/response pipeline around the six-axis lookup engine.
// Stage 1 captures a complete bucket-result bundle, pattern-store image and query.
// Stage 2 evaluates that captured bundle and registers the response.
// This validates pipeline protocol; it is not yet a physical SRAM/BRAM interface.
module matrixflow_six_axis_lookup_pipeline #(
    parameter BUCKET_DEPTH = 4,
    parameter CANDIDATE_LIMIT = 16,
    parameter PATTERN_STORE_SIZE = 256,
    parameter ID_WIDTH = 8,
    parameter AXIS_WIDTH = 8,
    parameter PAYLOAD_WIDTH = 8,
    parameter COUNT_WIDTH = (CANDIDATE_LIMIT < 2) ? 1 : $clog2(CANDIDATE_LIMIT + 1)
) (
    input wire clk,
    input wire rst,
    input wire req_valid,
    output wire req_ready,
    input wire [6*BUCKET_DEPTH-1:0] req_bucket_valid,
    input wire [6*BUCKET_DEPTH*ID_WIDTH-1:0] req_bucket_candidate_ids,
    input wire [5:0] req_bucket_overflow,
    input wire [PATTERN_STORE_SIZE-1:0] req_store_valid,
    input wire [PATTERN_STORE_SIZE*6-1:0] req_store_masks,
    input wire [PATTERN_STORE_SIZE*6*AXIS_WIDTH-1:0] req_store_values,
    input wire [PATTERN_STORE_SIZE*PAYLOAD_WIDTH-1:0] req_store_payloads,
    input wire [6*AXIS_WIDTH-1:0] req_query_coordinate,
    output reg resp_valid,
    input wire resp_ready,
    output reg resp_hit,
    output reg resp_ambiguous,
    output reg resp_overflow,
    output reg [PAYLOAD_WIDTH-1:0] resp_payload,
    output reg [COUNT_WIDTH-1:0] resp_comparisons,
    output reg [COUNT_WIDTH-1:0] resp_matching_patterns,
    output reg [COUNT_WIDTH-1:0] resp_candidate_count
);
    reg stage_valid;
    reg [6*BUCKET_DEPTH-1:0] bucket_valid_q;
    reg [6*BUCKET_DEPTH*ID_WIDTH-1:0] bucket_candidate_ids_q;
    reg [5:0] bucket_overflow_q;
    reg [PATTERN_STORE_SIZE-1:0] store_valid_q;
    reg [PATTERN_STORE_SIZE*6-1:0] store_masks_q;
    reg [PATTERN_STORE_SIZE*6*AXIS_WIDTH-1:0] store_values_q;
    reg [PATTERN_STORE_SIZE*PAYLOAD_WIDTH-1:0] store_payloads_q;
    reg [6*AXIS_WIDTH-1:0] query_coordinate_q;

    wire lookup_hit, lookup_ambiguous, lookup_overflow;
    wire [PAYLOAD_WIDTH-1:0] lookup_payload;
    wire [COUNT_WIDTH-1:0] lookup_comparisons, lookup_matches, lookup_candidates;

    // A response can retire and be replaced on the same edge.
    wire stage_advance = !resp_valid || resp_ready;
    assign req_ready = !stage_valid || stage_advance;

    matrixflow_six_axis_lookup_engine #(
        .BUCKET_DEPTH(BUCKET_DEPTH),
        .CANDIDATE_LIMIT(CANDIDATE_LIMIT),
        .PATTERN_STORE_SIZE(PATTERN_STORE_SIZE),
        .ID_WIDTH(ID_WIDTH),
        .AXIS_WIDTH(AXIS_WIDTH),
        .PAYLOAD_WIDTH(PAYLOAD_WIDTH),
        .COUNT_WIDTH(COUNT_WIDTH)
    ) engine (
        .bucket_valid(bucket_valid_q),
        .bucket_candidate_ids(bucket_candidate_ids_q),
        .bucket_overflow(bucket_overflow_q),
        .store_valid(store_valid_q),
        .store_masks(store_masks_q),
        .store_values(store_values_q),
        .store_payloads(store_payloads_q),
        .query_coordinate(query_coordinate_q),
        .hit(lookup_hit),
        .ambiguous(lookup_ambiguous),
        .payload(lookup_payload),
        .comparisons(lookup_comparisons),
        .matching_patterns(lookup_matches),
        .candidate_count(lookup_candidates),
        .overflow(lookup_overflow)
    );

    always @(posedge clk) begin
        if (rst) begin
            stage_valid <= 1'b0;
            resp_valid <= 1'b0;
            bucket_valid_q <= 0;
            bucket_candidate_ids_q <= 0;
            bucket_overflow_q <= 0;
            store_valid_q <= 0;
            store_masks_q <= 0;
            store_values_q <= 0;
            store_payloads_q <= 0;
            query_coordinate_q <= 0;
            resp_hit <= 1'b0;
            resp_ambiguous <= 1'b0;
            resp_overflow <= 1'b0;
            resp_payload <= 0;
            resp_comparisons <= 0;
            resp_matching_patterns <= 0;
            resp_candidate_count <= 0;
        end else begin
            if (stage_advance) begin
                resp_valid <= stage_valid;
                if (stage_valid) begin
                    resp_hit <= lookup_hit;
                    resp_ambiguous <= lookup_ambiguous;
                    resp_overflow <= lookup_overflow;
                    resp_payload <= lookup_payload;
                    resp_comparisons <= lookup_comparisons;
                    resp_matching_patterns <= lookup_matches;
                    resp_candidate_count <= lookup_candidates;
                end
            end
            if (req_ready) begin
                stage_valid <= req_valid;
                if (req_valid) begin
                    bucket_valid_q <= req_bucket_valid;
                    bucket_candidate_ids_q <= req_bucket_candidate_ids;
                    bucket_overflow_q <= req_bucket_overflow;
                    store_valid_q <= req_store_valid;
                    store_masks_q <= req_store_masks;
                    store_values_q <= req_store_values;
                    store_payloads_q <= req_store_payloads;
                    query_coordinate_q <= req_query_coordinate;
                end
            end
        end
    end
endmodule
