// Digital MatrixFlow holographic-page controller.
// FP4 symbols are 4-bit control/address values, not IEEE floating-point values.
// This is RTL for page selection/state management, not an optical field model.
module mf_holo_read_head (
    input  logic [15:0] address,
    input  logic [15:0] target_address,
    input  logic [3:0]  current_state,
    input  logic [3:0]  event_code,
    output logic        address_match,
    output logic [3:0]  next_state
);
    logic [15:0] mismatch;
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_lut2_compare
            // MatrixFlow LUT2 descriptor 0x6 is XOR: y = a ^ b.
            assign mismatch[i] = (4'h6 >> {address[i], target_address[i]}) & 1'b1;
        end
    endgenerate
    always_comb begin
        address_match = ~(|mismatch);
        next_state = current_state;
        case (event_code)
            4'd0: next_state = current_state; // HOLD
            4'd1: next_state = (current_state == 4'd0) ? 4'd1 : 4'd5; // WRITE_OK
            4'd2: next_state = ((current_state == 4'd1) ||
                                (current_state == 4'd2) ||
                                (current_state == 4'd4)) ? 4'd2 : 4'd5; // READ_OK
            4'd3: next_state = ((current_state == 4'd1) ||
                                (current_state == 4'd2) ||
                                (current_state == 4'd3) ||
                                (current_state == 4'd4)) ? 4'd3 : 4'd5; // READ_CORRECTED
            4'd4: next_state = (current_state == 4'd6) ? 4'd6 : 4'd4; // RETRY
            4'd5: next_state = (current_state == 4'd6) ? 4'd6 : 4'd5; // UNCORRECTABLE
            4'd6: next_state = 4'd6; // RETIRE
            default: next_state = 4'd5;
        endcase
        if (current_state > 4'd6)
            next_state = 4'd5;
    end
endmodule
