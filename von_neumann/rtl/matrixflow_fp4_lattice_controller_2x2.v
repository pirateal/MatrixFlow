// 2x2 FP4 numerical array coordinated by the separate symbolic lattice mesh.
// FP4 results stay on numerical result buses. The mesh receives only a compact
// completion-event token plus the arithmetic status flags, never FP4 data.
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
    output wire        control_valid,
    input  wire        control_ready,
    output wire [2:0]  control_node,
    output wire [3:0]  control_state,
    output wire        batch_done_valid,
    input  wire        batch_done_ready,
    output wire [15:0] mesh_work_updates
);
    wire [3:0] array_req_valid;
    wire [3:0] array_req_ready;
    wire [3:0] array_done_valid;
    wire [3:0] array_done_ready;
    wire array_event_valid;
    wire array_event_ready;
    wire mesh_in_ready;
    wire mesh_busy;
    wire [3:0] mesh_in_value;
    wire mesh_out_valid;
    wire [2:0] mesh_out_node;
    wire [3:0] mesh_out_value;
    wire [4:0] mesh_work_pending;
    wire [4:0] mesh_notify_pending;
    wire [19:0] mesh_state_debug;

    reg batch_active;
    reg [3:0] dispatched_mask;
    reg [1:0] selected_pe;
    reg have_dispatch;
    reg [3:0] dispatch_token;
    integer scan;

    always @* begin
        have_dispatch = 1'b0;
        selected_pe = 2'd0;
        for (scan=0; scan<4; scan=scan+1) begin
            if (!have_dispatch && array_done_valid[scan] && !dispatched_mask[scan]) begin
                have_dispatch = 1'b1;
                selected_pe = scan[1:0];
            end
        end
        dispatch_token = {1'b1,
                          overflow[selected_pe],
                          inexact[selected_pe],
                          underflow[selected_pe]};
    end

    // This controller deliberately accepts complete 2x2 batches: all four
    // PEs launch together. Partial batches are not a supported v1 transaction.
    assign req_ready = (!batch_active && (req_valid == 4'hf)) ? 4'hf : 4'h0;
    assign array_req_valid = (req_valid == 4'hf && !batch_active) ? 4'hf : 4'h0;

    assign array_done_ready = result_ready & dispatched_mask;
    assign result_valid = array_done_valid;
    assign mesh_in_value = dispatch_token;

    wire dispatch_fire = have_dispatch && mesh_in_ready;
    wire [3:0] dispatch_fire_mask = dispatch_fire ? (4'b0001 << selected_pe) : 4'b0000;
    assign array_event_ready = array_event_valid &&
                               (&(dispatched_mask | dispatch_fire_mask));

    assign control_valid = mesh_out_valid;
    assign control_node = mesh_out_node;
    assign control_state = mesh_out_value;

    assign batch_done_valid = batch_active &&
                              (dispatched_mask == 4'hf) &&
                              (array_done_valid == 4'h0) &&
                              !array_event_valid &&
                              !mesh_busy &&
                              !mesh_out_valid;

    matrixflow_fp4_array_2x2 compute_array (
        .clk(clk), .rst_n(rst_n),
        .req_valid(array_req_valid), .req_ready(array_req_ready),
        .activations(activations), .weights(weights),
        .done_valid(array_done_valid), .done_ready(array_done_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .event_valid(array_event_valid), .event_ready(array_event_ready)
    );

    matrixflow_lattice_mesh_4b #(.GRID_W(2), .GRID_H(2)) control_mesh (
        .clk(clk), .rst_n(rst_n),
        .in_valid(have_dispatch), .in_ready(mesh_in_ready),
        .in_node({1'b0, selected_pe}), .in_value(mesh_in_value),
        .out_valid(mesh_out_valid), .out_ready(control_ready),
        .out_node(mesh_out_node), .out_value(mesh_out_value),
        .busy(mesh_busy),
        .work_pending_debug(mesh_work_pending),
        .notify_pending_debug(mesh_notify_pending),
        .state_debug(mesh_state_debug),
        .work_updates(mesh_work_updates)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            batch_active <= 1'b0;
            dispatched_mask <= 4'h0;
        end else begin
            if (req_valid == 4'hf && req_ready == 4'hf)
                batch_active <= 1'b1;

            if (dispatch_fire)
                dispatched_mask[selected_pe] <= 1'b1;

            if (batch_done_valid && batch_done_ready) begin
                batch_active <= 1'b0;
                dispatched_mask <= 4'h0;
            end
        end
    end
endmodule
