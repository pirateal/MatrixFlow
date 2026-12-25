// Backwards-compatible 2x2 wrapper for the parameterized FP4/lattice controller.
module matrixflow_fp4_lattice_controller_2x2 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [3:0]   req_valid,
    output wire [3:0]   req_ready,
    input  wire [255:0] activations,
    input  wire [255:0] weights,
    output wire [3:0]   result_valid,
    input  wire [3:0]   result_ready,
    output wire [63:0]  accum_q2,
    output wire [15:0]  fp4_result,
    output wire [3:0]   overflow,
    output wire [3:0]   inexact,
    output wire [3:0]   underflow,
    output wire         control_valid,
    input  wire         control_ready,
    output wire [2:0]   control_node,
    output wire [3:0]   control_state,
    output wire         batch_done_valid,
    input  wire         batch_done_ready,
    output wire [15:0]  mesh_work_updates
);
    matrixflow_fp4_lattice_controller #(.GRID_W(2), .GRID_H(2)) core (
        .clk(clk), .rst_n(rst_n),
        .req_valid(req_valid), .req_ready(req_ready),
        .activations(activations), .weights(weights),
        .result_valid(result_valid), .result_ready(result_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .control_valid(control_valid), .control_ready(control_ready),
        .control_node(control_node), .control_state(control_state),
        .batch_done_valid(batch_done_valid), .batch_done_ready(batch_done_ready),
        .mesh_work_updates(mesh_work_updates)
    );
endmodule
