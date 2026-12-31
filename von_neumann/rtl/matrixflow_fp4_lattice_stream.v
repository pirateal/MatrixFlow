// Streaming input adapter for the rectangular FP4/lattice compute fabric.
// Activation and weight vectors are staged independently per PE. Once every
// PE has accepted one vector pair, the controller launches a complete batch.
// Numerical result buses and symbolic lattice-control events remain separate.
module matrixflow_fp4_lattice_stream #(
    parameter integer GRID_W = 4,
    parameter integer GRID_H = 3,
    parameter integer PE_COUNT = GRID_W * GRID_H,
    parameter integer PE_ID_WIDTH = (PE_COUNT <= 2) ? 1 : $clog2(PE_COUNT),
    parameter integer NODE_ID_WIDTH = (PE_COUNT + 1 <= 2) ? 1 : $clog2(PE_COUNT + 1)
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     stream_valid,
    output wire                     stream_ready,
    input  wire [PE_ID_WIDTH-1:0]   stream_pe,
    input  wire [63:0]              stream_activations,
    input  wire [63:0]              stream_weights,
    output wire [PE_COUNT-1:0]      result_valid,
    input  wire [PE_COUNT-1:0]      result_ready,
    output wire [16*PE_COUNT-1:0]   accum_q2,
    output wire [4*PE_COUNT-1:0]    fp4_result,
    output wire [PE_COUNT-1:0]     overflow,
    output wire [PE_COUNT-1:0]     inexact,
    output wire [PE_COUNT-1:0]     underflow,
    output wire                    control_valid,
    input  wire                    control_ready,
    output wire [NODE_ID_WIDTH-1:0] control_node,
    output wire [3:0]               control_state,
    output wire                    batch_done_valid,
    input  wire                    batch_done_ready,
    output wire [15:0]              mesh_work_updates,
    output wire [PE_COUNT-1:0]     loaded_mask_debug,
    output wire                    batch_active_debug
);
    reg [64*PE_COUNT-1:0] activation_buffer;
    reg [64*PE_COUNT-1:0] weight_buffer;
    reg [PE_COUNT-1:0] loaded_mask;
    reg batch_active;

    wire [PE_COUNT-1:0] controller_req_valid;
    wire [PE_COUNT-1:0] controller_req_ready;
    wire controller_batch_done;

    assign stream_ready = !batch_active &&
                          (stream_pe < PE_COUNT) &&
                          !loaded_mask[stream_pe];

    assign controller_req_valid =
        (&loaded_mask) ? {PE_COUNT{1'b1}} : {PE_COUNT{1'b0}};

    wire launch_fire = (&loaded_mask) && (&controller_req_ready);

    assign loaded_mask_debug = loaded_mask;
    assign batch_active_debug = batch_active;

    matrixflow_fp4_lattice_controller #(
        .GRID_W(GRID_W), .GRID_H(GRID_H), .PE_COUNT(PE_COUNT),
        .PE_ID_WIDTH(PE_ID_WIDTH), .NODE_ID_WIDTH(NODE_ID_WIDTH)
    ) controller (
        .clk(clk), .rst_n(rst_n),
        .req_valid(controller_req_valid), .req_ready(controller_req_ready),
        .activations(activation_buffer), .weights(weight_buffer),
        .result_valid(result_valid), .result_ready(result_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .control_valid(control_valid), .control_ready(control_ready),
        .control_node(control_node), .control_state(control_state),
        .batch_done_valid(controller_batch_done),
        .batch_done_ready(batch_done_ready),
        .mesh_work_updates(mesh_work_updates)
    );

    assign batch_done_valid = controller_batch_done;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            activation_buffer <= {(64*PE_COUNT){1'b0}};
            weight_buffer <= {(64*PE_COUNT){1'b0}};
            loaded_mask <= {PE_COUNT{1'b0}};
            batch_active <= 1'b0;
        end else begin
            if (stream_valid && stream_ready) begin
                activation_buffer[64*stream_pe +: 64] <= stream_activations;
                weight_buffer[64*stream_pe +: 64] <= stream_weights;
                loaded_mask[stream_pe] <= 1'b1;
            end

            if (launch_fire) begin
                loaded_mask <= {PE_COUNT{1'b0}};
                batch_active <= 1'b1;
            end

            if (controller_batch_done && batch_done_ready)
                batch_active <= 1'b0;
        end
    end

    initial begin
        if (GRID_W < 1 || GRID_H < 1)
            $error("GRID_W and GRID_H must be positive");
        if (PE_COUNT != GRID_W * GRID_H)
            $error("PE_COUNT must equal GRID_W * GRID_H");
        if (PE_COUNT > 15)
            $error("v1 stream adapter supports at most 15 fine PEs plus one parent");
    end
endmodule
