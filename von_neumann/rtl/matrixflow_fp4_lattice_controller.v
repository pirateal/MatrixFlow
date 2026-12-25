// Parameterized rectangular FP4/lattice controller.
// A complete PE batch launches together. Each PE's numerical result remains
// independent; its completion and arithmetic flags are injected as a control
// token into the matching fine node of the symbolic lattice mesh.
module matrixflow_fp4_lattice_controller #(
    parameter integer GRID_W = 2,
    parameter integer GRID_H = 2,
    parameter integer PE_COUNT = GRID_W * GRID_H,
    parameter integer PE_ID_WIDTH = (PE_COUNT <= 2) ? 1 : $clog2(PE_COUNT),
    parameter integer NODE_ID_WIDTH = (PE_COUNT + 1 <= 2) ? 1 : $clog2(PE_COUNT + 1)
) (
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire [PE_COUNT-1:0]       req_valid,
    output wire [PE_COUNT-1:0]       req_ready,
    input  wire [64*PE_COUNT-1:0]    activations,
    input  wire [64*PE_COUNT-1:0]    weights,
    output wire [PE_COUNT-1:0]       result_valid,
    input  wire [PE_COUNT-1:0]       result_ready,
    output wire [16*PE_COUNT-1:0]    accum_q2,
    output wire [4*PE_COUNT-1:0]     fp4_result,
    output wire [PE_COUNT-1:0]       overflow,
    output wire [PE_COUNT-1:0]       inexact,
    output wire [PE_COUNT-1:0]       underflow,
    output wire                      control_valid,
    input  wire                      control_ready,
    output wire [NODE_ID_WIDTH-1:0]  control_node,
    output wire [3:0]                control_state,
    output wire                      batch_done_valid,
    input  wire                      batch_done_ready,
    output wire [15:0]               mesh_work_updates
);
    wire [PE_COUNT-1:0] array_done_valid;
    wire [PE_COUNT-1:0] array_done_ready;
    wire array_event_valid;
    wire array_event_ready;
    wire mesh_in_ready;
    wire mesh_busy;
    wire [3:0] mesh_in_value;
    wire mesh_out_valid;
    wire [NODE_ID_WIDTH-1:0] mesh_out_node;
    wire [3:0] mesh_out_value;
    wire [PE_COUNT:0] mesh_work_pending;
    wire [PE_COUNT:0] mesh_notify_pending;
    wire [4*(PE_COUNT+1)-1:0] mesh_state_debug;

    reg batch_active;
    reg [PE_COUNT-1:0] dispatched_mask;
    reg [PE_ID_WIDTH-1:0] selected_pe;
    reg have_dispatch;
    reg [3:0] dispatch_token;
    integer scan;

    always @* begin
        have_dispatch = 1'b0;
        selected_pe = {PE_ID_WIDTH{1'b0}};
        for (scan=0; scan<PE_COUNT; scan=scan+1) begin
            if (!have_dispatch && array_done_valid[scan] && !dispatched_mask[scan]) begin
                have_dispatch = 1'b1;
                selected_pe = scan;
            end
        end
        dispatch_token = {1'b1,
                          overflow[selected_pe],
                          inexact[selected_pe],
                          underflow[selected_pe]};
    end

    // The v1 controller accepts a full rectangular PE batch at once. This
    // keeps the parent-completion contract explicit and avoids partial batches.
    assign req_ready = (!batch_active && (&req_valid)) ?
                       {PE_COUNT{1'b1}} : {PE_COUNT{1'b0}};
    wire [PE_COUNT-1:0] array_req_valid =
        (!batch_active && (&req_valid)) ? {PE_COUNT{1'b1}} : {PE_COUNT{1'b0}};

    assign array_done_ready = result_ready & dispatched_mask;
    assign result_valid = array_done_valid;
    assign mesh_in_value = dispatch_token;

    wire dispatch_fire = have_dispatch && mesh_in_ready;
    wire [PE_COUNT-1:0] dispatch_fire_mask =
        dispatch_fire ? ({{(PE_COUNT-1){1'b0}},1'b1} << selected_pe) :
                        {PE_COUNT{1'b0}};
    assign array_event_ready = array_event_valid &&
                               (&(dispatched_mask | dispatch_fire_mask));

    assign control_valid = mesh_out_valid;
    assign control_node = mesh_out_node;
    assign control_state = mesh_out_value;

    assign batch_done_valid = batch_active &&
                              (&dispatched_mask) &&
                              (array_done_valid == {PE_COUNT{1'b0}}) &&
                              !array_event_valid &&
                              !mesh_busy &&
                              !mesh_out_valid;

    matrixflow_fp4_lattice_array #(
        .GRID_W(GRID_W), .GRID_H(GRID_H), .PE_COUNT(PE_COUNT)
    ) compute_array (
        .clk(clk), .rst_n(rst_n),
        .req_valid(array_req_valid), .req_ready(),
        .activations(activations), .weights(weights),
        .done_valid(array_done_valid), .done_ready(array_done_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .event_valid(array_event_valid), .event_ready(array_event_ready)
    );

    matrixflow_lattice_mesh_4b #(
        .GRID_W(GRID_W), .GRID_H(GRID_H)
    ) control_mesh (
        .clk(clk), .rst_n(rst_n),
        .in_valid(have_dispatch), .in_ready(mesh_in_ready),
        .in_node({{(NODE_ID_WIDTH-PE_ID_WIDTH){1'b0}}, selected_pe}),
        .in_value(mesh_in_value),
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
            dispatched_mask <= {PE_COUNT{1'b0}};
        end else begin
            if ((&req_valid) && (&req_ready))
                batch_active <= 1'b1;

            if (dispatch_fire)
                dispatched_mask[selected_pe] <= 1'b1;

            if (batch_done_valid && batch_done_ready) begin
                batch_active <= 1'b0;
                dispatched_mask <= {PE_COUNT{1'b0}};
            end
        end
    end

    initial begin
        if (GRID_W < 1 || GRID_H < 1)
            $error("GRID_W and GRID_H must be positive");
        if (PE_COUNT != GRID_W * GRID_H)
            $error("PE_COUNT must equal GRID_W * GRID_H");
        if (PE_COUNT > 15)
            $error("v1 lattice controller supports at most 15 fine PEs plus one parent");
        if (NODE_ID_WIDTH < PE_ID_WIDTH)
            $error("NODE_ID_WIDTH must represent every fine PE node");
    end
endmodule
