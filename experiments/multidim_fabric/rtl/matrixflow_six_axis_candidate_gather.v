// Lossless-until-explicit-overflow gather stage for six anchor-axis buckets.
// Each bucket is supplied by an upstream bank read. IDs are deduplicated so a
// pattern indexed under multiple anchors is compared only once. If the unique
// set exceeds CANDIDATE_LIMIT, overflow is asserted; consumers MUST reject the
// result rather than treating the partial list as complete.
module matrixflow_six_axis_candidate_gather #(
    parameter BUCKET_DEPTH = 4,
    parameter CANDIDATE_LIMIT = 16,
    parameter ID_WIDTH = 8,
    parameter COUNT_WIDTH = (CANDIDATE_LIMIT < 2) ? 1 : $clog2(CANDIDATE_LIMIT + 1)
) (
    input wire [6*BUCKET_DEPTH-1:0] bucket_valid,
    input wire [6*BUCKET_DEPTH*ID_WIDTH-1:0] bucket_candidate_ids,
    input wire [5:0] bucket_overflow,
    output reg [CANDIDATE_LIMIT-1:0] candidate_valid,
    output reg [CANDIDATE_LIMIT*ID_WIDTH-1:0] candidate_ids,
    output reg [COUNT_WIDTH-1:0] candidate_count,
    output reg overflow
);
    integer axis;
    integer slot;
    integer out_index;
    integer scan_index;
    reg duplicate;
    reg [ID_WIDTH-1:0] candidate_id;

    always @* begin
        candidate_valid = {CANDIDATE_LIMIT{1'b0}};
        candidate_ids = {(CANDIDATE_LIMIT*ID_WIDTH){1'b0}};
        candidate_count = {COUNT_WIDTH{1'b0}};
        overflow = |bucket_overflow;
        duplicate = 1'b0;
        candidate_id = {ID_WIDTH{1'b0}};
        out_index = 0;
        scan_index = 0;

        for (axis = 0; axis < 6; axis = axis + 1) begin
            for (slot = 0; slot < BUCKET_DEPTH; slot = slot + 1) begin
                if (bucket_valid[axis*BUCKET_DEPTH + slot]) begin
                    candidate_id = bucket_candidate_ids[
                        (axis*BUCKET_DEPTH + slot)*ID_WIDTH +: ID_WIDTH];
                    duplicate = 1'b0;
                    for (scan_index = 0; scan_index < CANDIDATE_LIMIT; scan_index = scan_index + 1) begin
                        if (candidate_valid[scan_index] &&
                            candidate_ids[scan_index*ID_WIDTH +: ID_WIDTH] == candidate_id)
                            duplicate = 1'b1;
                    end
                    if (!duplicate) begin
                        if (out_index < CANDIDATE_LIMIT) begin
                            candidate_valid[out_index] = 1'b1;
                            candidate_ids[out_index*ID_WIDTH +: ID_WIDTH] = candidate_id;
                            out_index = out_index + 1;
                            candidate_count = candidate_count + 1'b1;
                        end else begin
                            overflow = 1'b1;
                        end
                    end
                end
            end
        end
    end
endmodule
