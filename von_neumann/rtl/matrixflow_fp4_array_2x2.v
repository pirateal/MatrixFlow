// Backwards-compatible 2x2 instance of the parameterized FP4 lattice array.
module matrixflow_fp4_array_2x2 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [3:0]   req_valid,
    output wire [3:0]   req_ready,
    input  wire [255:0] activations,
    input  wire [255:0] weights,
    output wire [3:0]   done_valid,
    input  wire [3:0]   done_ready,
    output wire [63:0]  accum_q2,
    output wire [15:0]  fp4_result,
    output wire [3:0]   overflow,
    output wire [3:0]   inexact,
    output wire [3:0]   underflow,
    output wire         event_valid,
    input  wire         event_ready
);
    matrixflow_fp4_lattice_array #(.GRID_W(2), .GRID_H(2)) core (
        .clk(clk), .rst_n(rst_n), .req_valid(req_valid), .req_ready(req_ready),
        .activations(activations), .weights(weights),
        .done_valid(done_valid), .done_ready(done_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .event_valid(event_valid), .event_ready(event_ready)
    );
endmodule
