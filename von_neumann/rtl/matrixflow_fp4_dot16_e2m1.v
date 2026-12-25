// 16-lane E2M1 FP4 dot-product unit.
// Products are accumulated exactly in signed integer units of 1/4.
// FP4 rounding is performed once, after the full dot product.
module matrixflow_fp4_dot16_e2m1 #(
    parameter integer LANES = 16
) (
    input  wire [4*LANES-1:0] activations,
    input  wire [4*LANES-1:0] weights,
    output reg signed [15:0]  accum_q2,
    output reg [3:0]          fp4_result,
    output reg                overflow,
    output reg                inexact,
    output reg                underflow
);

    reg signed [4:0] decoded_a;
    reg signed [4:0] decoded_b;
    reg signed [8:0] product;
    reg signed [15:0] accumulator;

    reg [15:0] magnitude;
    reg [3:0] candidate_q;
    reg [4:0] candidate_scaled;
    reg [15:0] candidate_distance;
    reg [15:0] best_distance;
    reg [3:0] best_q;
    reg [2:0] best_index;
    integer lane_index;
    integer round_index;

    function signed [4:0] decode_e2m1;
        input [3:0] code;
        reg [3:0] magnitude_q;
        begin
            if (code[2:1] == 2'b00)
                magnitude_q = {3'b000, code[0]};
            else
                magnitude_q = (4'd2 + {3'b000, code[0]}) << (code[2:1] - 1'b1);

            if (code[3])
                decode_e2m1 = -$signed({1'b0, magnitude_q});
            else
                decode_e2m1 = $signed({1'b0, magnitude_q});
        end
    endfunction

    function [3:0] candidate_from_index;
        input [2:0] index;
        begin
            case (index)
                3'd0: candidate_from_index = 4'd0;
                3'd1: candidate_from_index = 4'd1;
                3'd2: candidate_from_index = 4'd2;
                3'd3: candidate_from_index = 4'd3;
                3'd4: candidate_from_index = 4'd4;
                3'd5: candidate_from_index = 4'd6;
                3'd6: candidate_from_index = 4'd8;
                3'd7: candidate_from_index = 4'd12;
                default: candidate_from_index = 4'd0;
            endcase
        end
    endfunction

    function [3:0] encode_e2m1;
        input [3:0] magnitude_code;
        input sign;
        reg [3:0] positive_code;
        begin
            case (magnitude_code)
                4'd0: positive_code = 4'h0;
                4'd1: positive_code = 4'h1;
                4'd2: positive_code = 4'h2;
                4'd3: positive_code = 4'h3;
                4'd4: positive_code = 4'h4;
                4'd6: positive_code = 4'h5;
                4'd8: positive_code = 4'h6;
                4'd12: positive_code = 4'h7;
                default: positive_code = 4'h0;
            endcase
            // Canonicalize exact zero to positive zero.
            if (magnitude_code == 4'd0)
                encode_e2m1 = 4'h0;
            else
                encode_e2m1 = {sign, positive_code[2:0]};
        end
    endfunction

    always @* begin
        accumulator = 16'sd0;
        decoded_a = 5'sd0;
        decoded_b = 5'sd0;
        product = 9'sd0;

        for (lane_index = 0; lane_index < LANES; lane_index = lane_index + 1) begin
            decoded_a = decode_e2m1(activations[4*lane_index +: 4]);
            decoded_b = decode_e2m1(weights[4*lane_index +: 4]);

            // Explicitly widen operands before multiplication. Each decoded
            // value is a signed integer in half-unit steps, so qA*qB is the
            // exact product in quarter-unit accumulator scale.
            product = $signed({{4{decoded_a[4]}}, decoded_a}) *
                      $signed({{4{decoded_b[4]}}, decoded_b});
            accumulator = accumulator + {{7{product[8]}}, product};
        end

        accum_q2 = accumulator;

        if (accumulator[15])
            magnitude = (~accumulator) + 16'd1;
        else
            magnitude = accumulator;

        best_distance = 16'hffff;
        best_q = 4'd0;
        best_index = 3'd0;
        candidate_q = 4'd0;
        candidate_scaled = 5'd0;
        candidate_distance = 16'hffff;

        // E2M1 representable magnitudes, in units of 1/2:
        // 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        // The accumulator is in units of 1/4, so multiply each candidate
        // q by two before finding the nearest representable value.
        // Ties select an even significand: indices 0,2,4,6.
        for (round_index = 0; round_index < 8; round_index = round_index + 1) begin
            candidate_q = candidate_from_index(round_index[2:0]);
            candidate_scaled = {candidate_q, 1'b0};

            if (magnitude >= {11'd0, candidate_scaled})
                candidate_distance = magnitude - {11'd0, candidate_scaled};
            else
                candidate_distance = {11'd0, candidate_scaled} - magnitude;

            if ((candidate_distance < best_distance) ||
                ((candidate_distance == best_distance) &&
                 (round_index[0] == 1'b0) && (best_index[0] == 1'b1))) begin
                best_distance = candidate_distance;
                best_q = candidate_q;
                best_index = round_index[2:0];
            end
        end

        fp4_result = encode_e2m1(best_q, accumulator[15]);
        inexact = (best_distance != 16'd0);
        overflow = (magnitude > 16'd24);
        underflow = (magnitude != 16'd0) && (best_q == 4'd0);
    end

    initial begin
        if (LANES < 1 || LANES > 128)
            $error("LANES must be between 1 and 128 for the 16-bit exact accumulator");
    end
endmodule
