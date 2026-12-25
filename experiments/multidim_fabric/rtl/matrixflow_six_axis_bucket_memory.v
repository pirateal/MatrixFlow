// Six independent anchor-axis bucket banks with synchronous, bank-local ports.
// Each axis is a separate packed-word memory: one synchronous read and one write
// per bank. A read returns the complete bucket word, valid bitmap and overflow.
// Nonblocking assignments provide read-first behaviour on a same-edge write.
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
    integer axis;

    always @(posedge clk) begin
        if (rst) begin
            read_valid <= 1'b0;
            read_bucket_valid <= 0;
            read_candidate_ids <= 0;
            read_bucket_overflow <= 0;
        end else begin
            read_valid <= lookup_valid;
            if (!lookup_valid) begin
                read_bucket_valid <= 0;
                read_candidate_ids <= 0;
                read_bucket_overflow <= 0;
            end
        end
    end

    genvar g;
    generate
        for (g = 0; g < 6; g = g + 1) begin: axis_bank
            // One packed word per coordinate keeps each axis as a simple
            // synchronous 1-read/1-write memory rather than a multiport flat RAM.
            reg [BUCKET_DEPTH*ID_WIDTH-1:0] candidate_mem [0:AXIS_CARDINALITY-1];
            reg [BUCKET_DEPTH-1:0] valid_mem [0:AXIS_CARDINALITY-1];
            reg overflow_mem [0:AXIS_CARDINALITY-1];

            wire [AXIS_WIDTH-1:0] read_address =
                lookup_coordinate[g*AXIS_WIDTH +: AXIS_WIDTH];
            wire [AXIS_WIDTH-1:0] write_address =
                write_coordinate[g*AXIS_WIDTH +: AXIS_WIDTH];
            wire [SLOT_WIDTH-1:0] slot_address =
                write_slot[g*SLOT_WIDTH +: SLOT_WIDTH];

            integer s;
            always @(posedge clk) begin
                if (rst) begin
                    read_bucket_valid[g*BUCKET_DEPTH +: BUCKET_DEPTH] <= 0;
                    read_candidate_ids[g*BUCKET_DEPTH*ID_WIDTH +: BUCKET_DEPTH*ID_WIDTH] <= 0;
                    read_bucket_overflow[g] <= 1'b0;
                end else begin
                    if (lookup_valid) begin
                        read_bucket_valid[g*BUCKET_DEPTH +: BUCKET_DEPTH] <= valid_mem[read_address];
                        read_candidate_ids[g*BUCKET_DEPTH*ID_WIDTH +: BUCKET_DEPTH*ID_WIDTH] <= candidate_mem[read_address];
                        read_bucket_overflow[g] <= overflow_mem[read_address];
                    end else begin
                        read_bucket_valid[g*BUCKET_DEPTH +: BUCKET_DEPTH] <= 0;
                        read_candidate_ids[g*BUCKET_DEPTH*ID_WIDTH +: BUCKET_DEPTH*ID_WIDTH] <= 0;
                        read_bucket_overflow[g] <= 1'b0;
                    end

                    if (clear_enable[g]) begin
                        valid_mem[write_address] <= 0;
                        overflow_mem[write_address] <= 1'b0;
                    end else if (write_enable[g] && (slot_address < BUCKET_DEPTH)) begin
                        candidate_mem[write_address][slot_address*ID_WIDTH +: ID_WIDTH] <=
                            write_candidate_id[g*ID_WIDTH +: ID_WIDTH];
                        valid_mem[write_address][slot_address] <= 1'b1;
                        overflow_mem[write_address] <= write_bucket_overflow[g];
                    end
                end
            end
        end
    endgenerate
endmodule
