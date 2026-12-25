// Four-PE MatrixFlow FP4 compute array with a separate coarse completion event.
// Numerical result buses are independent of the symbolic lattice-state encoding.
module matrixflow_fp4_array_2x2 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [3:0]   req_valid,
    output wire [3:0]   req_ready,
    input  wire [255:0] activations,
    input  wire [255:0] weights,
    output reg  [3:0]   done_valid,
    input  wire [3:0]   done_ready,
    output reg  [63:0]  accum_q2,
    output reg  [15:0]  fp4_result,
    output reg  [3:0]   overflow,
    output reg  [3:0]   inexact,
    output reg  [3:0]   underflow,
    output reg          event_valid,
    input  wire         event_ready
);
    wire [15:0] comb_result [0:3];
    wire [3:0] comb_fp4 [0:3];
    wire [2:0] comb_flags [0:3];
    wire [3:0] comb_overflow;
    wire [3:0] comb_inexact;
    wire [3:0] comb_underflow;
    genvar pe;

    generate
        for (pe = 0; pe < 4; pe = pe + 1) begin : gen_fp4_pe
            wire signed [15:0] dot_accum;
            wire [3:0] dot_fp4;
            wire dot_overflow, dot_inexact, dot_underflow;
            assign req_ready[pe] = ~done_valid[pe] | done_ready[pe];
            assign comb_result[pe] = dot_accum;
            assign comb_fp4[pe] = dot_fp4;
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
            done_valid <= 4'b0000;
            accum_q2 <= 64'd0;
            fp4_result <= 16'd0;
            overflow <= 4'd0;
            inexact <= 4'd0;
            underflow <= 4'd0;
            event_valid <= 1'b0;
        end else begin
            for (i = 0; i < 4; i = i + 1) begin
                if (req_ready[i]) begin
                    done_valid[i] <= req_valid[i];
                    if (req_valid[i]) begin
                        accum_q2[16*i +: 16] <= comb_result[i];
                        fp4_result[4*i +: 4] <= comb_fp4[i];
                        overflow[i] <= comb_overflow[i];
                        inexact[i] <= comb_inexact[i];
                        underflow[i] <= comb_underflow[i];
                    end
                end
            end

            // Coarse parent notification: one event after all four PE results
            // are resident. It is held until accepted by the event consumer.
            if (event_valid && event_ready)
                event_valid <= 1'b0;
            else if (all_pe_done && !event_valid)
                event_valid <= 1'b1;
        end
    end
endmodule
