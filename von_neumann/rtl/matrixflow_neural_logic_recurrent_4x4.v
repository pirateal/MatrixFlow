// 4x4 recurrent FP4 neural-logic lattice.
// All cells read the active bank and write the inactive bank. The bank swap
// occurs only after the all-cells-complete event is accepted.
module matrixflow_neural_logic_recurrent_4x4 (
    input  wire        clk,
    input  wire        reset,
    input  wire        start,
    input  wire [8:0]  step_count,
    input  wire [63:0] initial_state,
    output reg         busy,
    output reg         done,
    output reg         error,
    output wire        step_event_valid,
    input  wire        step_event_ready,
    output wire [15:0] cell_done_mask,
    output reg  [8:0]  steps_completed,
    output wire [63:0] result_state,
    output reg         active_bank_debug
);
    localparam [1:0] IDLE       = 2'd0;
    localparam [1:0] COMPUTE    = 2'd1;
    localparam [1:0] WAIT_EVENT = 2'd2;

    reg [1:0] state;
    reg [8:0] remaining_steps;
    reg [3:0] bank0 [0:15];
    reg [3:0] bank1 [0:15];

    wire [63:0] activation_lanes [0:15];
    wire [63:0] fp4_results;
    wire [255:0] unused_accumulators;

    assign step_event_valid = (state == WAIT_EVENT);
    assign cell_done_mask = (state == WAIT_EVENT) ? 16'hffff : 16'h0000;

    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_cell
            localparam integer X = i % 4;
            localparam integer Y = i / 4;
            wire [3:0] centre;
            wire [3:0] left_value;
            wire [3:0] right_value;
            wire [3:0] up_value;
            wire [3:0] down_value;
            wire [3:0] fp4_result_cell;
            wire signed [15:0] accum_cell;

            assign centre = active_bank_debug ? bank1[i] : bank0[i];

            if (X == 0) begin : gen_left_edge
                assign left_value = centre;
            end else begin : gen_left_inner
                assign left_value = active_bank_debug ? bank1[i-1] : bank0[i-1];
            end

            if (X == 3) begin : gen_right_edge
                assign right_value = centre;
            end else begin : gen_right_inner
                assign right_value = active_bank_debug ? bank1[i+1] : bank0[i+1];
            end

            if (Y == 0) begin : gen_top_edge
                assign up_value = centre;
            end else begin : gen_top_inner
                assign up_value = active_bank_debug ? bank1[i-4] : bank0[i-4];
            end

            if (Y == 3) begin : gen_bottom_edge
                assign down_value = centre;
            end else begin : gen_bottom_inner
                assign down_value = active_bank_debug ? bank1[i+4] : bank0[i+4];
            end

            // Lane order, least significant first: centre, left, right, up, down.
            assign activation_lanes[i] = {44'b0, down_value, up_value,
                                          right_value, left_value, centre};

            matrixflow_fp4_dot16_e2m1 dot (
                .activations(activation_lanes[i]),
                .weights(64'h0000000000019192),
                .accum_q2(accum_cell),
                .fp4_result(fp4_result_cell),
                .overflow(),
                .inexact(),
                .underflow()
            );

            assign unused_accumulators[16*i +: 16] = accum_cell;
            assign fp4_results[4*i +: 4] = fp4_result_cell;

            assign result_state[4*i +: 4] =
                active_bank_debug ? bank1[i] : bank0[i];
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
                bank0[cell_index] <= 4'h0;
                bank1[cell_index] <= 4'h0;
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
                            for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1)
                                bank0[cell_index] <= initial_state[4*cell_index +: 4];
                            active_bank_debug <= 1'b0;
                            remaining_steps <= step_count;
                            busy <= 1'b1;
                            state <= COMPUTE;
                        end
                    end
                end

                COMPUTE: begin
                    if (active_bank_debug == 1'b0) begin
                        for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1)
                            bank1[cell_index] <= fp4_results[4*cell_index +: 4];
                    end else begin
                        for (cell_index = 0; cell_index < 16; cell_index = cell_index + 1)
                            bank0[cell_index] <= fp4_results[4*cell_index +: 4];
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
