// Two-layer recurrent FP4 neural lattice: 2 x 4x4 processing cells.
// Both layers read the same old-state snapshot. Both inactive banks are
// written in COMPUTE; both active-bank selectors change only after the
// all-32-cells completion event is accepted.
module matrixflow_two_layer_recurrent_fp4_4x4 (
    input  wire         clk,
    input  wire         reset,
    input  wire         start,
    input  wire [8:0]   step_count,
    input  wire [127:0] initial_state,
    output reg          busy,
    output reg          done,
    output reg          error,
    output wire         step_event_valid,
    input  wire         step_event_ready,
    output wire [31:0]  cell_done_mask,
    output reg  [8:0]   steps_completed,
    output wire [127:0] result_state,
    output reg          active_bank_debug
);
    localparam [1:0] IDLE = 2'd0, COMPUTE = 2'd1, WAIT_EVENT = 2'd2;
    reg [1:0] state;
    reg [8:0] remaining_steps;
    reg [3:0] a_bank0 [0:15];
    reg [3:0] a_bank1 [0:15];
    reg [3:0] b_bank0 [0:15];
    reg [3:0] b_bank1 [0:15];

    wire [127:0] computed_results;
    assign step_event_valid = (state == WAIT_EVENT);
    assign cell_done_mask = (state == WAIT_EVENT) ? 32'hffffffff : 32'h00000000;

    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_cell
            localparam integer X = i % 4;
            localparam integer Y = i / 4;
            wire [3:0] ac, al, ar, au, ad;
            wire [3:0] bc, bl, br, bu, bd;
            wire [63:0] a_lanes, b_lanes;
            wire [3:0] a_result, b_result;
            wire signed [15:0] a_accum, b_accum;

            assign ac = active_bank_debug ? a_bank1[i] : a_bank0[i];
            assign bc = active_bank_debug ? b_bank1[i] : b_bank0[i];

            if (X == 0) begin
                assign al = ac; assign bl = bc;
            end else begin
                assign al = active_bank_debug ? a_bank1[i-1] : a_bank0[i-1];
                assign bl = active_bank_debug ? b_bank1[i-1] : b_bank0[i-1];
            end
            if (X == 3) begin
                assign ar = ac; assign br = bc;
            end else begin
                assign ar = active_bank_debug ? a_bank1[i+1] : a_bank0[i+1];
                assign br = active_bank_debug ? b_bank1[i+1] : b_bank0[i+1];
            end
            if (Y == 0) begin
                assign au = ac; assign bu = bc;
            end else begin
                assign au = active_bank_debug ? a_bank1[i-4] : a_bank0[i-4];
                assign bu = active_bank_debug ? b_bank1[i-4] : b_bank0[i-4];
            end
            if (Y == 3) begin
                assign ad = ac; assign bd = bc;
            end else begin
                assign ad = active_bank_debug ? a_bank1[i+4] : a_bank0[i+4];
                assign bd = active_bank_debug ? b_bank1[i+4] : b_bank0[i+4];
            end

            // Lane order: own centre/L/R/U/D, other-layer centre/L/R/U/D.
            assign a_lanes = {24'b0, bd, bu, br, bl, bc, ad, au, ar, al, ac};
            assign b_lanes = {24'b0, ad, au, ar, al, ac, bd, bu, br, bl, bc};

            // Layer A: own [1,-.5,+.5,-.5,+.5], feedback [.5,-.5,+1,+.5,-.5].
            matrixflow_fp4_dot16_e2m1 layer_a_dot (
                .activations(a_lanes),
                .weights(64'h0000009129119192),
                .accum_q2(a_accum),
                .fp4_result(a_result),
                .overflow(), .inexact(), .underflow()
            );

            // Layer B uses a distinct orientation and cross-layer transform.
            matrixflow_fp4_dot16_e2m1 layer_b_dot (
                .activations(b_lanes),
                .weights(64'h0000001912991912),
                .accum_q2(b_accum),
                .fp4_result(b_result),
                .overflow(), .inexact(), .underflow()
            );

            assign computed_results[4*i +: 4] = a_result;
            assign computed_results[64 + 4*i +: 4] = b_result;
            assign result_state[4*i +: 4] =
                active_bank_debug ? a_bank1[i] : a_bank0[i];
            assign result_state[64 + 4*i +: 4] =
                active_bank_debug ? b_bank1[i] : b_bank0[i];
        end
    endgenerate

    integer cell_index;
    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            remaining_steps <= 9'd0;
            steps_completed <= 9'd0;
            active_bank_debug <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1) begin
                a_bank0[cell_index] <= 4'h0;
                a_bank1[cell_index] <= 4'h0;
                b_bank0[cell_index] <= 4'h0;
                b_bank1[cell_index] <= 4'h0;
            end
        end else begin
            case (state)
                IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        done <= 1'b0;
                        error <= 1'b0;
                        steps_completed <= 9'd0;
                        if (step_count == 0 || step_count > 9'd256) begin
                            error <= 1'b1;
                        end else begin
                            for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1) begin
                                a_bank0[cell_index] <= initial_state[4*cell_index +: 4];
                                b_bank0[cell_index] <= initial_state[64 + 4*cell_index +: 4];
                            end
                            active_bank_debug <= 1'b0;
                            remaining_steps <= step_count;
                            busy <= 1'b1;
                            state <= COMPUTE;
                        end
                    end
                end
                COMPUTE: begin
                    if (!active_bank_debug) begin
                        for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1) begin
                            a_bank1[cell_index] <= computed_results[4*cell_index +: 4];
                            b_bank1[cell_index] <= computed_results[64 + 4*cell_index +: 4];
                        end
                    end else begin
                        for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1) begin
                            a_bank0[cell_index] <= computed_results[4*cell_index +: 4];
                            b_bank0[cell_index] <= computed_results[64 + 4*cell_index +: 4];
                        end
                    end
                    state <= WAIT_EVENT;
                end
                WAIT_EVENT: begin
                    if (step_event_ready) begin
                        active_bank_debug <= ~active_bank_debug;
                        steps_completed <= steps_completed + 1'b1;
                        if (remaining_steps == 1) begin
                            remaining_steps <= 9'd0;
                            busy <= 1'b0;
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            remaining_steps <= remaining_steps - 1'b1;
                            state <= COMPUTE;
                        end
                    end
                end
                default: begin
                    state <= IDLE;
                    busy <= 1'b0;
                    error <= 1'b1;
                end
            endcase
        end
    end
endmodule
