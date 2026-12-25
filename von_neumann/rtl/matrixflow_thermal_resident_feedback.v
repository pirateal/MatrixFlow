// Resident 4x3 thermal feedback engine.
// State banks use signed Q2 bytes (real value = q2/4), not 4-bit FP4 codes.
// This is required because the existing workload starts at 12.0, outside FP4's
// +/-6 range. Every PE input is quantized to E2M1 exactly as the Python oracle;
// each dot16 output is rounded once to E2M1, then stored losslessly in Q2.
module matrixflow_thermal_resident_feedback (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [95:0]  initial_state_q2,
    input  wire [5:0]   step_count,
    output reg          busy,
    output reg          done,
    output reg          error,
    output reg          step_event_valid,
    input  wire         step_event_ready,
    output reg  [5:0]   steps_completed,
    output wire [95:0]  result_state_q2,
    output reg  [11:0]  cell_done_mask,
    output reg          active_bank_debug
);
    localparam [1:0] IDLE=2'd0, COMPUTE=2'd1, WAIT_EVENT=2'd2;
    reg [1:0] state;
    reg [95:0] bank_a, bank_b;
    reg active_bank;
    reg [5:0] steps_remaining;

    wire [95:0] source_bank = active_bank ? bank_b : bank_a;
    wire [47:0] computed_codes;

    assign result_state_q2 = active_bank ? bank_b : bank_a;
    assign active_bank_debug = active_bank;

    function signed [5:0] decode_e2m1;
        input [3:0] code;
        reg [3:0] mag;
        begin
            if (code[2:1] == 2'b00) mag = {3'b000,code[0]};
            else mag = (4'd2 + {3'b000,code[0]}) << (code[2:1]-1'b1);
            decode_e2m1 = code[3] ? -$signed({2'b00,mag}) : $signed({2'b00,mag});
        end
    endfunction

    function [3:0] encode_scaled_q2;
        input [7:0] raw_q2;
        input integer divisor;
        reg [8:0] magnitude;
        reg [8:0] distance;
        reg [8:0] best_distance;
        reg [3:0] best_code;
        reg [3:0] candidate_code;
        integer k;
        integer candidate_q;
        integer target;
        begin
            magnitude = raw_q2[7] ? -$signed({raw_q2[7],raw_q2}) : raw_q2;
            best_distance = 9'h1ff;
            best_code = 4'h0;
            candidate_code = 4'h0;
            candidate_q = 0;
            target = 0;
            for (k=0;k<8;k=k+1) begin
                case(k)
                    0: candidate_q=0;
                    1: candidate_q=1;
                    2: candidate_q=2;
                    3: candidate_q=3;
                    4: candidate_q=4;
                    5: candidate_q=6;
                    6: candidate_q=8;
                    default: candidate_q=12;
                endcase
                target = candidate_q * 2 * divisor;
                distance = (magnitude >= target) ? magnitude-target : target-magnitude;
                if ((distance < best_distance) ||
                    ((distance == best_distance) && ((k % 2)==0) && (best_code[0] == 1'b1))) begin
                    best_distance = distance;
                    case(k)
                        0: candidate_code=4'h0;
                        1: candidate_code=4'h1;
                        2: candidate_code=4'h2;
                        3: candidate_code=4'h3;
                        4: candidate_code=4'h4;
                        5: candidate_code=4'h5;
                        6: candidate_code=4'h6;
                        default: candidate_code=4'h7;
                    endcase
                    best_code = candidate_code;
                end
            end
            if (best_code[2:0] == 3'd0) encode_scaled_q2 = 4'h0;
            else encode_scaled_q2 = {raw_q2[7],best_code[2:0]};
        end
    endfunction

    function [7:0] fp4_to_q2;
        input [3:0] code;
        reg signed [5:0] q;
        begin
            q = decode_e2m1(code);
            fp4_to_q2 = q * 2;
        end
    endfunction

    function [63:0] make_activations;
        input [95:0] bank;
        input integer cell_index;
        integer x,y,n,lane;
        reg [7:0] raw;
        reg [3:0] encoded;
        begin
            x = cell_index % 4;
            y = cell_index / 4;
            make_activations = 64'd0;
            for (lane=0;lane<5;lane=lane+1) begin
                case(lane)
                    0: n = cell_index;
                    1: n = y*4 + ((x==0)?0:x-1);
                    2: n = y*4 + ((x==3)?3:x+1);
                    3: n = ((y==0)?0:y-1)*4 + x;
                    default: n = ((y==2)?2:y+1)*4 + x;
                endcase
                raw = bank[8*n +: 8];
                encoded = encode_scaled_q2(raw,(lane==0)?2:4);
                make_activations[4*lane +: 4] = encoded;
            end
        end
    endfunction

    function [63:0] make_weights;
        integer lane;
        begin
            make_weights = 64'd0;
            make_weights[3:0] = 4'h2; // centre coefficient 1.0
            for (lane=1;lane<5;lane=lane+1)
                make_weights[4*lane +: 4] = 4'h1; // neighbour coefficient 0.5
        end
    endfunction

    genvar cell_id;
    generate
        for (cell_id=0;cell_id<12;cell_id=cell_id+1) begin : gen_thermal_pe
            wire [63:0] acts = make_activations(source_bank,cell_id);
            wire [63:0] weights = make_weights();
            wire signed [15:0] accum_q2;
            wire [3:0] fp4_result;
            wire overflow, inexact, underflow;
            matrixflow_fp4_dot16_e2m1 #(.LANES(16)) dot (
                .activations(acts), .weights(weights),
                .accum_q2(accum_q2), .fp4_result(fp4_result),
                .overflow(overflow), .inexact(inexact), .underflow(underflow)
            );
            assign computed_codes[4*cell_id +: 4] = fp4_result;
        end
    endgenerate

    integer c;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            bank_a <= 96'd0;
            bank_b <= 96'd0;
            active_bank <= 1'b0;
            steps_remaining <= 6'd0;
            steps_completed <= 6'd0;
            busy <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            step_event_valid <= 1'b0;
            cell_done_mask <= 12'd0;
        end else begin
            case(state)
                IDLE: begin
                    if (start) begin
                        done <= 1'b0;
                        error <= 1'b0;
                        if ((step_count == 0) || (step_count > 32)) begin
                            error <= 1'b1;
                        end else begin
                            bank_a <= initial_state_q2;
                            bank_b <= 96'd0;
                            active_bank <= 1'b0;
                            steps_remaining <= step_count;
                            steps_completed <= 6'd0;
                            cell_done_mask <= 12'd0;
                            step_event_valid <= 1'b0;
                            busy <= 1'b1;
                            state <= COMPUTE;
                        end
                    end
                end
                COMPUTE: begin
                    if (!active_bank) begin
                        for (c=0;c<12;c=c+1)
                            bank_b[8*c +: 8] <= fp4_to_q2(computed_codes[4*c +: 4]);
                    end else begin
                        for (c=0;c<12;c=c+1)
                            bank_a[8*c +: 8] <= fp4_to_q2(computed_codes[4*c +: 4]);
                    end
                    cell_done_mask <= 12'hfff;
                    step_event_valid <= 1'b1;
                    state <= WAIT_EVENT;
                end
                WAIT_EVENT: begin
                    if (step_event_valid && step_event_ready) begin
                        step_event_valid <= 1'b0;
                        cell_done_mask <= 12'd0;
                        active_bank <= ~active_bank;
                        steps_completed <= steps_completed + 1'b1;
                        if (steps_remaining == 1) begin
                            steps_remaining <= 0;
                            busy <= 1'b0;
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            steps_remaining <= steps_remaining - 1'b1;
                            state <= COMPUTE;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
