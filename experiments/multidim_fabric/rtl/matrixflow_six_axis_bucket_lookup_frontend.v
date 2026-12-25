// Synchronous six-axis bucket memory followed by bounded candidate gather.
// response_valid aligns the combinational deduplicated candidate set with the
// registered bucket-memory response. Overflow must be treated as incomplete.
module matrixflow_six_axis_bucket_lookup_frontend #(
    parameter AXIS_WIDTH = 8,
    parameter AXIS_CARDINALITY = (1 << AXIS_WIDTH),
    parameter BUCKET_DEPTH = 4,
    parameter CANDIDATE_LIMIT = 16,
    parameter ID_WIDTH = 8,
    parameter SLOT_WIDTH = (BUCKET_DEPTH < 2) ? 1 : $clog2(BUCKET_DEPTH),
    parameter COUNT_WIDTH = (CANDIDATE_LIMIT < 2) ? 1 : $clog2(CANDIDATE_LIMIT + 1)
) (
    input wire clk,
    input wire rst,
    input wire req_valid,
    input wire [6*AXIS_WIDTH-1:0] req_coordinate,
    output wire response_valid,
    output wire [CANDIDATE_LIMIT-1:0] candidate_valid,
    output wire [CANDIDATE_LIMIT*ID_WIDTH-1:0] candidate_ids,
    output wire [COUNT_WIDTH-1:0] candidate_count,
    output wire overflow,

    input wire [5:0] write_enable,
    input wire [5:0] clear_enable,
    input wire [6*AXIS_WIDTH-1:0] write_coordinate,
    input wire [6*SLOT_WIDTH-1:0] write_slot,
    input wire [6*ID_WIDTH-1:0] write_candidate_id,
    input wire [5:0] write_bucket_overflow
);
    wire [6*BUCKET_DEPTH-1:0] bucket_valid;
    wire [6*BUCKET_DEPTH*ID_WIDTH-1:0] bucket_candidate_ids;
    wire [5:0] bucket_overflow;

    matrixflow_six_axis_bucket_memory #(
        .AXIS_WIDTH(AXIS_WIDTH),
        .AXIS_CARDINALITY(AXIS_CARDINALITY),
        .BUCKET_DEPTH(BUCKET_DEPTH),
        .ID_WIDTH(ID_WIDTH),
        .SLOT_WIDTH(SLOT_WIDTH)
    ) directory (
        .clk(clk), .rst(rst),
        .lookup_valid(req_valid), .lookup_coordinate(req_coordinate),
        .read_valid(response_valid), .read_bucket_valid(bucket_valid),
        .read_candidate_ids(bucket_candidate_ids),
        .read_bucket_overflow(bucket_overflow),
        .write_enable(write_enable), .clear_enable(clear_enable),
        .write_coordinate(write_coordinate), .write_slot(write_slot),
        .write_candidate_id(write_candidate_id),
        .write_bucket_overflow(write_bucket_overflow)
    );

    matrixflow_six_axis_candidate_gather #(
        .BUCKET_DEPTH(BUCKET_DEPTH),
        .CANDIDATE_LIMIT(CANDIDATE_LIMIT),
        .ID_WIDTH(ID_WIDTH),
        .COUNT_WIDTH(COUNT_WIDTH)
    ) gather (
        .bucket_valid(bucket_valid),
        .bucket_candidate_ids(bucket_candidate_ids),
        .bucket_overflow(bucket_overflow),
        .candidate_valid(candidate_valid),
        .candidate_ids(candidate_ids),
        .candidate_count(candidate_count),
        .overflow(overflow)
    );
endmodule
