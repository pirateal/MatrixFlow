// Complete NPU-side memory path for a 16-bit CPU shared-memory port.
// The loader presents 64-bit vector reads; the bridge converts each read into
// four accepted 16-bit word accesses. The host/SoC supplies the shared-memory
// arbitration and must return ram_req_ready only when this NPU request wins.
module matrixflow_fp4_lattice_memory16 #(
    parameter integer GRID_W = 2,
    parameter integer GRID_H = 2,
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

    output wire                       ram_req_valid,
    input  wire                       ram_req_ready,
    output wire [7:0]                 ram_req_addr,
    input  wire [15:0]                ram_read_data,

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
    output wire                       done_error,
    output wire                       busy
);
    wire npu_read_valid;
    wire npu_read_ready;
    wire [31:0] npu_read_addr;
    wire npu_rsp_valid;
    wire npu_rsp_ready;
    wire [63:0] npu_rsp_data;
    wire npu_rsp_error;

    matrixflow_fp4_lattice_memory #(
        .GRID_W(GRID_W), .GRID_H(GRID_H), .PE_COUNT(PE_COUNT),
        .PE_ID_WIDTH(PE_ID_WIDTH), .NODE_ID_WIDTH(NODE_ID_WIDTH)
    ) loader (
        .clk(clk), .rst_n(rst_n),
        .start_valid(start_valid), .start_ready(start_ready),
        .activation_base(activation_base), .weight_base(weight_base),
        .mem_req_valid(npu_read_valid), .mem_req_ready(npu_read_ready),
        .mem_req_addr(npu_read_addr),
        .mem_rsp_valid(npu_rsp_valid), .mem_rsp_ready(npu_rsp_ready),
        .mem_rsp_data(npu_rsp_data), .mem_rsp_error(npu_rsp_error),
        .result_valid(result_valid), .result_ready(result_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .control_valid(control_valid), .control_ready(control_ready),
        .control_node(control_node), .control_state(control_state),
        .done_valid(done_valid), .done_ready(done_ready),
        .done_error(done_error), .busy(busy)
    );

    matrixflow_memory16_to_npu64_bridge width_bridge (
        .clk(clk), .rst_n(rst_n),
        .req_valid(npu_read_valid), .req_ready(npu_read_ready),
        .req_addr(npu_read_addr),
        .rsp_valid(npu_rsp_valid), .rsp_ready(npu_rsp_ready),
        .rsp_data(npu_rsp_data), .rsp_error(npu_rsp_error),
        .mem_req_valid(ram_req_valid), .mem_req_ready(ram_req_ready),
        .mem_req_addr(ram_req_addr), .mem_read_data(ram_read_data)
    );
endmodule
