// Memory-facing front end for the streamed FP4/lattice compute fabric.
//
// Protocol v1:
//   * one 64-bit read request may be outstanding at a time;
//   * request addresses are byte addresses and each vector occupies 8 bytes;
//   * activation and weight vectors are stored in separate, contiguous regions;
//   * each PE receives one 16-lane activation vector and one weight vector;
//   * completion is reported only after the compute fabric drains.
// The interface is deliberately simple so it can be tested against a CPU RAM
// model first, then adapted to an FPGA BRAM or a wider system interconnect.
module matrixflow_fp4_lattice_memory #(
    parameter integer GRID_W = 4,
    parameter integer GRID_H = 3,
    parameter integer PE_COUNT = GRID_W * GRID_H,
    parameter integer PE_ID_WIDTH = (PE_COUNT <= 2) ? 1 : $clog2(PE_COUNT),
    parameter integer NODE_ID_WIDTH = (PE_COUNT + 1 <= 2) ? 1 : $clog2(PE_COUNT + 1)
) (
    input  wire                       clk,
    input  wire                       rst_n,

    input  wire                       start_valid,
    output wire                       start_ready,
    input  wire [31:0]                activation_base,
    input  wire [31:0]                weight_base,

    output wire                       mem_req_valid,
    input  wire                       mem_req_ready,
    output wire [31:0]                mem_req_addr,
    input  wire                       mem_rsp_valid,
    output wire                       mem_rsp_ready,
    input  wire [63:0]                mem_rsp_data,
    input  wire                       mem_rsp_error,

    output wire [PE_COUNT-1:0]        result_valid,
    input  wire [PE_COUNT-1:0]        result_ready,
    output wire [16*PE_COUNT-1:0]     accum_q2,
    output wire [4*PE_COUNT-1:0]      fp4_result,
    output wire [PE_COUNT-1:0]        overflow,
    output wire [PE_COUNT-1:0]        inexact,
    output wire [PE_COUNT-1:0]        underflow,

    output wire                       control_valid,
    input  wire                       control_ready,
    output wire [NODE_ID_WIDTH-1:0]   control_node,
    output wire [3:0]                 control_state,

    output wire                       done_valid,
    input  wire                       done_ready,
    output reg                        done_error,
    output wire                       busy
);
    localparam [3:0] ST_IDLE       = 4'd0;
    localparam [3:0] ST_REQ_ACT    = 4'd1;
    localparam [3:0] ST_WAIT_ACT   = 4'd2;
    localparam [3:0] ST_REQ_WEIGHT = 4'd3;
    localparam [3:0] ST_WAIT_WEIGHT= 4'd4;
    localparam [3:0] ST_STREAM     = 4'd5;
    localparam [3:0] ST_WAIT_COMPUTE=4'd6;
    localparam [3:0] ST_DONE       = 4'd7;

    reg [3:0] state;
    reg [PE_ID_WIDTH-1:0] pe_index;
    reg [31:0] current_activation_addr;
    reg [31:0] current_weight_addr;
    reg [63:0] activation_word;
    reg [63:0] weight_word;

    wire fabric_rst_n = rst_n && !(state == ST_DONE && done_error);

    wire stream_valid;
    wire stream_ready;
    wire [PE_ID_WIDTH-1:0] stream_pe;
    wire [PE_COUNT-1:0] fabric_result_valid;
    wire fabric_control_valid;
    wire fabric_batch_done_valid;
    wire [NODE_ID_WIDTH-1:0] fabric_control_node;
    wire [3:0] fabric_control_state;
    wire [15:0] unused_mesh_updates;
    wire [PE_COUNT-1:0] unused_loaded_mask;
    wire unused_batch_active;

    assign start_ready = (state == ST_IDLE);
    assign busy = (state != ST_IDLE);
    assign done_valid = (state == ST_DONE);

    assign mem_req_valid = (state == ST_REQ_ACT) ||
                           (state == ST_REQ_WEIGHT);
    assign mem_req_addr = (state == ST_REQ_WEIGHT) ?
                          current_weight_addr : current_activation_addr;
    assign mem_rsp_ready = (state == ST_WAIT_ACT) ||
                           (state == ST_WAIT_WEIGHT);

    assign stream_valid = (state == ST_STREAM);
    assign stream_pe = pe_index;

    matrixflow_fp4_lattice_stream #(
        .GRID_W(GRID_W), .GRID_H(GRID_H), .PE_COUNT(PE_COUNT),
        .PE_ID_WIDTH(PE_ID_WIDTH), .NODE_ID_WIDTH(NODE_ID_WIDTH)
    ) fabric (
        .clk(clk), .rst_n(fabric_rst_n),
        .stream_valid(stream_valid), .stream_ready(stream_ready),
        .stream_pe(stream_pe),
        .stream_activations(activation_word),
        .stream_weights(weight_word),
        .result_valid(result_valid), .result_ready(result_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .control_valid(control_valid), .control_ready(control_ready),
        .control_node(control_node), .control_state(control_state),
        .batch_done_valid(fabric_batch_done_valid),
        .batch_done_ready(state == ST_WAIT_COMPUTE),
        .mesh_work_updates(unused_mesh_updates),
        .loaded_mask_debug(unused_loaded_mask),
        .batch_active_debug(unused_batch_active)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            pe_index <= {PE_ID_WIDTH{1'b0}};
            current_activation_addr <= 32'b0;
            current_weight_addr <= 32'b0;
            activation_word <= 64'b0;
            weight_word <= 64'b0;
            done_error <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (start_valid && start_ready) begin
                        pe_index <= {PE_ID_WIDTH{1'b0}};
                        current_activation_addr <= activation_base;
                        current_weight_addr <= weight_base;
                        done_error <= 1'b0;
                        state <= ST_REQ_ACT;
                    end
                end

                ST_REQ_ACT: begin
                    if (mem_req_valid && mem_req_ready)
                        state <= ST_WAIT_ACT;
                end

                ST_WAIT_ACT: begin
                    if (mem_rsp_valid && mem_rsp_ready) begin
                        if (mem_rsp_error) begin
                            done_error <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            activation_word <= mem_rsp_data;
                            state <= ST_REQ_WEIGHT;
                        end
                    end
                end

                ST_REQ_WEIGHT: begin
                    if (mem_req_valid && mem_req_ready)
                        state <= ST_WAIT_WEIGHT;
                end

                ST_WAIT_WEIGHT: begin
                    if (mem_rsp_valid && mem_rsp_ready) begin
                        if (mem_rsp_error) begin
                            done_error <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            weight_word <= mem_rsp_data;
                            state <= ST_STREAM;
                        end
                    end
                end

                ST_STREAM: begin
                    if (stream_valid && stream_ready) begin
                        if (pe_index == PE_COUNT-1) begin
                            state <= ST_WAIT_COMPUTE;
                        end else begin
                            pe_index <= pe_index + 1'b1;
                            current_activation_addr <= current_activation_addr + 32'd8;
                            current_weight_addr <= current_weight_addr + 32'd8;
                            state <= ST_REQ_ACT;
                        end
                    end
                end

                ST_WAIT_COMPUTE: begin
                    if (fabric_batch_done_valid) begin
                        done_error <= 1'b0;
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    if (done_valid && done_ready)
                        state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    initial begin
        if (GRID_W < 1 || GRID_H < 1)
            $error("GRID_W and GRID_H must be positive");
        if (PE_COUNT != GRID_W * GRID_H)
            $error("PE_COUNT must equal GRID_W * GRID_H");
        if (PE_COUNT > 15)
            $error("v1 memory front end supports at most 15 fine PEs plus one parent");
        if ((PE_COUNT & (PE_COUNT - 1)) != 0 && PE_ID_WIDTH < $clog2(PE_COUNT))
            $error("PE_ID_WIDTH cannot represent all PE indexes");
    end
endmodule
