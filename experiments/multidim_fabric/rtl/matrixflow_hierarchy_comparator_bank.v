// Six-axis parallel wildcard-pattern comparator bank.
// Patterns are supplied as a preselected candidate set by an upstream bank decoder.
module matrixflow_hierarchy_comparator_bank #(
    parameter CANDIDATES = 4,
    parameter AXIS_WIDTH = 8,
    parameter PAYLOAD_WIDTH = 8,
    parameter COUNT_WIDTH = (CANDIDATES < 2) ? 1 : $clog2(CANDIDATES + 1)
) (
    input  wire [CANDIDATES-1:0] pattern_valid,
    input  wire [CANDIDATES*6-1:0] pattern_mask,
    input  wire [CANDIDATES*6*AXIS_WIDTH-1:0] pattern_values,
    input  wire [CANDIDATES*PAYLOAD_WIDTH-1:0] pattern_payloads,
    input  wire [6*AXIS_WIDTH-1:0] query_coordinate,
    output reg hit,
    output reg ambiguous,
    output reg [PAYLOAD_WIDTH-1:0] payload,
    output reg [COUNT_WIDTH-1:0] comparisons,
    output reg [COUNT_WIDTH-1:0] matching_patterns
);
    integer i;
    integer axis;
    integer specificity;
    integer best_specificity;
    reg pattern_matches;
    reg [PAYLOAD_WIDTH-1:0] candidate_payload;

    always @* begin
        hit = 1'b0;
        ambiguous = 1'b0;
        payload = {PAYLOAD_WIDTH{1'b0}};
        comparisons = {COUNT_WIDTH{1'b0}};
        matching_patterns = {COUNT_WIDTH{1'b0}};
        best_specificity = -1;
        specificity = 0;
        pattern_matches = 1'b0;
        candidate_payload = {PAYLOAD_WIDTH{1'b0}};

        for (i = 0; i < CANDIDATES; i = i + 1) begin
            if (pattern_valid[i]) begin
                comparisons = comparisons + 1'b1;
                pattern_matches = 1'b1;
                specificity = 0;
                candidate_payload =
                    pattern_payloads[i*PAYLOAD_WIDTH +: PAYLOAD_WIDTH];

                for (axis = 0; axis < 6; axis = axis + 1) begin
                    if (pattern_mask[i*6 + axis]) begin
                        specificity = specificity + 1;
                        if (pattern_values[(i*6 + axis)*AXIS_WIDTH +: AXIS_WIDTH] !=
                            query_coordinate[axis*AXIS_WIDTH +: AXIS_WIDTH]) begin
                            pattern_matches = 1'b0;
                        end
                    end
                end

                if (pattern_matches) begin
                    matching_patterns = matching_patterns + 1'b1;
                    if (specificity > best_specificity) begin
                        best_specificity = specificity;
                        payload = candidate_payload;
                        hit = 1'b1;
                        ambiguous = 1'b0;
                    end else if (specificity == best_specificity &&
                                 candidate_payload != payload) begin
                        ambiguous = 1'b1;
                    end
                end
            end
        end

        if (ambiguous) begin
            hit = 1'b0;
            payload = {PAYLOAD_WIDTH{1'b0}};
        end
    end
endmodule
