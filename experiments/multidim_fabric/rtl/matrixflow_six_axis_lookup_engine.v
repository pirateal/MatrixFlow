// Combinational six-axis lookup datapath: bucket union -> pattern fetch -> compare.
// Bucket storage/address decoding is upstream. IDs address a flat pattern store.
module matrixflow_six_axis_lookup_engine #(
    parameter BUCKET_DEPTH = 4,
    parameter CANDIDATE_LIMIT = 16,
    parameter PATTERN_STORE_SIZE = 256,
    parameter ID_WIDTH = 8,
    parameter AXIS_WIDTH = 8,
    parameter PAYLOAD_WIDTH = 8,
    parameter COUNT_WIDTH = (CANDIDATE_LIMIT < 2) ? 1 : $clog2(CANDIDATE_LIMIT + 1)
) (
    input wire [6*BUCKET_DEPTH-1:0] bucket_valid,
    input wire [6*BUCKET_DEPTH*ID_WIDTH-1:0] bucket_candidate_ids,
    input wire [5:0] bucket_overflow,
    input wire [PATTERN_STORE_SIZE-1:0] store_valid,
    input wire [PATTERN_STORE_SIZE*6-1:0] store_masks,
    input wire [PATTERN_STORE_SIZE*6*AXIS_WIDTH-1:0] store_values,
    input wire [PATTERN_STORE_SIZE*PAYLOAD_WIDTH-1:0] store_payloads,
    input wire [6*AXIS_WIDTH-1:0] query_coordinate,
    output wire hit,
    output wire ambiguous,
    output wire [PAYLOAD_WIDTH-1:0] payload,
    output wire [COUNT_WIDTH-1:0] comparisons,
    output wire [COUNT_WIDTH-1:0] matching_patterns,
    output wire [COUNT_WIDTH-1:0] candidate_count,
    output wire overflow
);
    wire [CANDIDATE_LIMIT-1:0] gathered_valid;
    wire [CANDIDATE_LIMIT*ID_WIDTH-1:0] gathered_ids;
    wire gather_overflow;
    reg [CANDIDATE_LIMIT-1:0] fetched_valid;
    reg [CANDIDATE_LIMIT*6-1:0] fetched_masks;
    reg [CANDIDATE_LIMIT*6*AXIS_WIDTH-1:0] fetched_values;
    reg [CANDIDATE_LIMIT*PAYLOAD_WIDTH-1:0] fetched_payloads;
    reg fetch_overflow;
    integer i;
    integer pattern_index;

    matrixflow_six_axis_candidate_gather #(
        .BUCKET_DEPTH(BUCKET_DEPTH), .CANDIDATE_LIMIT(CANDIDATE_LIMIT),
        .ID_WIDTH(ID_WIDTH), .COUNT_WIDTH(COUNT_WIDTH)
    ) gather (
        .bucket_valid(bucket_valid), .bucket_candidate_ids(bucket_candidate_ids),
        .bucket_overflow(bucket_overflow), .candidate_valid(gathered_valid),
        .candidate_ids(gathered_ids), .candidate_count(candidate_count),
        .overflow(gather_overflow)
    );

    always @* begin
        fetched_valid = {CANDIDATE_LIMIT{1'b0}};
        fetched_masks = {(CANDIDATE_LIMIT*6){1'b0}};
        fetched_values = {(CANDIDATE_LIMIT*6*AXIS_WIDTH){1'b0}};
        fetched_payloads = {(CANDIDATE_LIMIT*PAYLOAD_WIDTH){1'b0}};
        fetch_overflow = 1'b0;
        pattern_index = 0;
        for (i = 0; i < CANDIDATE_LIMIT; i = i + 1) begin
            if (gathered_valid[i]) begin
                pattern_index = gathered_ids[i*ID_WIDTH +: ID_WIDTH];
                if (pattern_index >= PATTERN_STORE_SIZE) begin
                    fetch_overflow = 1'b1;
                end else if (store_valid[pattern_index]) begin
                    fetched_valid[i] = 1'b1;
                    fetched_masks[i*6 +: 6] = store_masks[pattern_index*6 +: 6];
                    fetched_values[i*6*AXIS_WIDTH +: 6*AXIS_WIDTH] =
                        store_values[pattern_index*6*AXIS_WIDTH +: 6*AXIS_WIDTH];
                    fetched_payloads[i*PAYLOAD_WIDTH +: PAYLOAD_WIDTH] =
                        store_payloads[pattern_index*PAYLOAD_WIDTH +: PAYLOAD_WIDTH];
                end else begin
                    // An index entry pointing at an invalid record is corruption.
                    fetch_overflow = 1'b1;
                end
            end
        end
    end

    wire comparator_hit;
    wire comparator_ambiguous;
    wire [PAYLOAD_WIDTH-1:0] comparator_payload;
    wire [COUNT_WIDTH-1:0] comparator_comparisons;
    wire [COUNT_WIDTH-1:0] comparator_matches;
    matrixflow_hierarchy_comparator_bank #(
        .CANDIDATES(CANDIDATE_LIMIT), .AXIS_WIDTH(AXIS_WIDTH),
        .PAYLOAD_WIDTH(PAYLOAD_WIDTH), .COUNT_WIDTH(COUNT_WIDTH)
    ) compare (
        .pattern_valid(fetched_valid), .pattern_mask(fetched_masks),
        .pattern_values(fetched_values), .pattern_payloads(fetched_payloads),
        .query_coordinate(query_coordinate), .hit(comparator_hit),
        .ambiguous(comparator_ambiguous), .payload(comparator_payload),
        .comparisons(comparator_comparisons), .matching_patterns(comparator_matches)
    );

    assign overflow = gather_overflow | fetch_overflow;
    assign hit = comparator_hit & ~overflow;
    assign ambiguous = comparator_ambiguous & ~overflow;
    assign payload = overflow ? {PAYLOAD_WIDTH{1'b0}} : comparator_payload;
    assign comparisons = comparator_comparisons;
    assign matching_patterns = comparator_matches;
endmodule
