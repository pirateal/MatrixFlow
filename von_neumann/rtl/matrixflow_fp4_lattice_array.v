// Parameterized rectangular array of independent FP4 dot16 processing elements.
// Numerical result buses remain separate from symbolic lattice-control state.
module matrixflow_fp4_lattice_array #(
    parameter integer GRID_W = 2,
    parameter integer GRID_H = 2,
    parameter integer PE_COUNT = GRID_W * GRID_H
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire [PE_COUNT-1:0]     req_valid,
    output wire [PE_COUNT-1:0]     req_ready,
    input  wire [64*PE_COUNT-1:0]  activations,
    input  wire [64*PE_COUNT-1:0]  weights,
    output reg  [PE_COUNT-1:0]     done_valid,
    input  wire [PE_COUNT-1:0]    done_ready,
    output reg  [16*PE_COUNT-1:0] accum_q2,
    output reg  [4*PE_COUNT-1:0]  fp4_result,
    output reg  [PE_COUNT-1:0]    overflow,
    output reg  [PE_COUNT-1:0]    inexact,
    output reg  [PE_COUNT-1:0]    underflow,
    output reg                    event_valid,
    input  wire                   event_ready
);
    wire [16*PE_COUNT-1:0] comb_accum;
    wire [4*PE_COUNT-1:0] comb_fp4;
    wire [PE_COUNT-1:0] comb_overflow, comb_inexact, comb_underflow;
    genvar pe;

    generate
        for (pe = 0; pe < PE_COUNT; pe = pe + 1) begin : gen_fp4_pe
            wire signed [15:0] dot_accum;
            wire [3:0] dot_fp4;
            wire dot_overflow, dot_inexact, dot_underflow;

            assign req_ready[pe] = ~done_valid[pe] | done_ready[pe];
            assign comb_accum[16*pe +: 16] = dot_accum;
            assign comb_fp4[4*pe +: 4] = dot_fp4;
            assign comb_overflow[pe] = dot_overflow;
            assign comb_inexact[pe] = dot_inexact;
            assign comb_underflow[pe] = dot_underflow;

            matrixflow_fp4_dot16_e2m1 #(.LANES(16)) dot (
                .activations(activations[64*pe +: 64]),
                .weights(weights[64*pe +: 64]),
                .accum_q2(dot_accum),
                .fp4_result(dot_fp4),
                .overflow(dot_overflow),
                .inexact(dot_inexact),
                .underflow(dot_underflow)
            );
        end
    endgenerate

    integer i;
    wire all_pe_done = &done_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_valid <= {PE_COUNT{1'b0}};
            accum_q2 <= {(16*PE_COUNT){1'b0}};
            fp4_result <= {(4*PE_COUNT){1'b0}};
            overflow <= {PE_COUNT{1'b0}};
            inexact <= {PE_COUNT{1'b0}};
            underflow <= {PE_COUNT{1'b0}};
            event_valid <= 1'b0;
        end else begin
            for (i = 0; i < PE_COUNT; i = i + 1) begin
                if (req_ready[i]) begin
                    done_valid[i] <= req_valid[i];
                    if (req_valid[i]) begin
                        accum_q2[16*i +: 16] <= comb_accum[16*i +: 16];
                        fp4_result[4*i +: 4] <= comb_fp4[4*i +: 4];
                        overflow[i] <= comb_overflow[i];
                        inexact[i] <= comb_inexact[i];
                        underflow[i] <= comb_underflow[i];
                    end
                end
            end

            // Parent event is asserted only after every PE has a resident
            // result, then held until the consumer accepts the event.
            if (event_valid && event_ready)
                event_valid <= 1'b0;
            else if (all_pe_done && !event_valid)
                event_valid <= 1'b1;
        end
    end

    initial begin
        if (GRID_W < 1 || GRID_H < 1)
            $error("GRID_W and GRID_H must be positive");
        if (PE_COUNT != GRID_W * GRID_H)
            $error("PE_COUNT must equal GRID_W * GRID_H");
        if (PE_COUNT > 16)
            $error("v1 FP4 compute array supports at most 16 processing elements");
    end
endmodule
