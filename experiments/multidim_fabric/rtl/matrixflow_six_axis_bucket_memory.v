// Six independent anchor-axis bucket banks with synchronous read ports.
// One lookup reads one coordinate bucket from each of the six banks per cycle.
// Writes are independently enabled per axis; clear has priority over write.
// Read-during-write is read-first (the read observes the pre-edge contents).
module matrixflow_six_axis_bucket_memory #(
    parameter AXIS_WIDTH = 8,
    parameter AXIS_CARDINALITY = (1 << AXIS_WIDTH),
    parameter BUCKET_DEPTH = 4,
    parameter ID_WIDTH = 8,
    parameter SLOT_WIDTH = (BUCKET_DEPTH < 2) ? 1 : $clog2(BUCKET_DEPTH)
) (
    input wire clk,
    input wire rst,
    input wire lookup_valid,
    input wire [6*AXIS_WIDTH-1:0] lookup_coordinate,
    output reg read_valid,
    output reg [6*BUCKET_DEPTH-1:0] read_bucket_valid,
    output reg [6*BUCKET_DEPTH*ID_WIDTH-1:0] read_candidate_ids,
    output reg [5:0] read_bucket_overflow,

    input wire [5:0] write_enable,
    input wire [5:0] clear_enable,
    input wire [6*AXIS_WIDTH-1:0] write_coordinate,
    input wire [6*SLOT_WIDTH-1:0] write_slot,
    input wire [6*ID_WIDTH-1:0] write_candidate_id,
    input wire [5:0] write_bucket_overflow
);
    localparam TOTAL_BUCKETS = 6 * AXIS_CARDINALITY;
    localparam TOTAL_ENTRIES = TOTAL_BUCKETS * BUCKET_DEPTH;

    reg [ID_WIDTH-1:0] candidate_mem [0:TOTAL_ENTRIES-1];
    reg valid_mem [0:TOTAL_ENTRIES-1];
    reg overflow_mem [0:TOTAL_BUCKETS-1];

    integer axis;
    integer slot;
    integer bucket_address;
    integer entry_address;
    integer read_axis;
    integer read_slot;
    integer read_bucket_address;
    integer read_entry_address;

    always @(posedge clk) begin
        if (rst) begin
            read_valid <= 1'b0;
            read_bucket_valid <= 0;
            read_candidate_ids <= 0;
            read_bucket_overflow <= 0;
        end else begin
            read_valid <= lookup_valid;
            if (lookup_valid) begin
                for (read_axis = 0; read_axis < 6; read_axis = read_axis + 1) begin
                    read_bucket_address = read_axis * AXIS_CARDINALITY +
                        lookup_coordinate[read_axis*AXIS_WIDTH +: AXIS_WIDTH];
                    read_bucket_overflow[read_axis] <= overflow_mem[read_bucket_address];
                    for (read_slot = 0; read_slot < BUCKET_DEPTH; read_slot = read_slot + 1) begin
                        read_entry_address = read_bucket_address * BUCKET_DEPTH + read_slot;
                        read_bucket_valid[read_axis*BUCKET_DEPTH + read_slot] <=
                            valid_mem[read_entry_address];
                        read_candidate_ids[(read_axis*BUCKET_DEPTH + read_slot)*ID_WIDTH +: ID_WIDTH] <=
                            candidate_mem[read_entry_address];
                    end
                end
            end else begin
                read_bucket_valid <= 0;
                read_candidate_ids <= 0;
                read_bucket_overflow <= 0;
            end
        end
    end

    // Independent write port for each axis bank.
    always @(posedge clk) begin
        if (!rst) begin
            for (axis = 0; axis < 6; axis = axis + 1) begin
                bucket_address = axis * AXIS_CARDINALITY +
                    write_coordinate[axis*AXIS_WIDTH +: AXIS_WIDTH];
                if (clear_enable[axis]) begin
                    overflow_mem[bucket_address] <= 1'b0;
                    for (slot = 0; slot < BUCKET_DEPTH; slot = slot + 1)
                        valid_mem[bucket_address*BUCKET_DEPTH + slot] <= 1'b0;
                end else if (write_enable[axis]) begin
                    entry_address = bucket_address * BUCKET_DEPTH +
                        write_slot[axis*SLOT_WIDTH +: SLOT_WIDTH];
                    if (write_slot[axis*SLOT_WIDTH +: SLOT_WIDTH] < BUCKET_DEPTH) begin
                        candidate_mem[entry_address] <= write_candidate_id[axis*ID_WIDTH +: ID_WIDTH];
                        valid_mem[entry_address] <= 1'b1;
                        overflow_mem[bucket_address] <= write_bucket_overflow[axis];
                    end
                end
            end
        end
    end
endmodule
