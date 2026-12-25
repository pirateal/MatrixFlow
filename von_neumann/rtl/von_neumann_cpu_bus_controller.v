// Single-port von Neumann fetch/execute controller.
// Fetch and execution-unit data requests share one physical memory port.
// The execution unit holds data_valid and its payload until data_ready.
module von_neumann_cpu_bus_controller #(
    parameter PIPELINED_FETCH = 0,
    // 0=nested mux, 1=one-hot masked OR, 2=AUTO by PIPELINED_FETCH.
    parameter FETCH_ADDRESS_LAYOUT = 2,
    parameter ARBITER_ADDRESS_LAYOUT = 2
) (
    input wire clk,
    input wire reset,
    output reg [7:0] pc,
    output reg [15:0] instruction,
    output wire instruction_valid,
    output wire halted,
    input wire execute_done,
    input wire execute_branch,
    input wire [7:0] execute_branch_target,
    input wire execute_halt,
    input wire data_valid,
    input wire data_write_enable,
    input wire [7:0] data_address,
    input wire [15:0] data_write_data,
    output wire data_ready,
    output wire [15:0] data_read_data,
    output wire [7:0] memory_address,
    output wire [15:0] memory_write_data,
    output wire memory_write_enable,
    output wire memory_access_kind,
    output wire memory_valid,
    input wire memory_ready,
    input wire [15:0] memory_read_data
);
    localparam STATE_FETCH = 2'd0;
    localparam STATE_EXECUTE = 2'd1;
    localparam STATE_HALTED = 2'd2;
    localparam STATE_PREFETCH = 2'd3;
    reg [1:0] state;
    // AUTO is a compile-time selection from the measured controller sweep:
    // one-hot address selection for the baseline CPU, nested muxes for fusion.
    // AUTO uses the best measured pair, not one shared layout for both
    // address paths: baseline prefers nested fetch + masked-OR arbiter;
    // fused fetch prefers one-hot fetch + nested-mux arbiter.
    localparam EFFECTIVE_FETCH_ADDRESS_LAYOUT =
        (FETCH_ADDRESS_LAYOUT == 2) ? ((PIPELINED_FETCH != 0) ? 1 : 0) :
        FETCH_ADDRESS_LAYOUT;
    localparam EFFECTIVE_ARBITER_ADDRESS_LAYOUT =
        (ARBITER_ADDRESS_LAYOUT == 2) ? ((PIPELINED_FETCH != 0) ? 0 : 1) :
        ARBITER_ADDRESS_LAYOUT;

    // When enabled, use the otherwise-idle memory port during a completed
    // non-memory instruction to fetch its successor in the same execute cycle.
    // STATE_PREFETCH (the fourth FSM encoding) holds a stalled successor
    // fetch. Reusing the state register avoids a separate pending flag.
    // Only launch the successor fetch once the current instruction has
    // completed. This also keeps the request contract safe if a future
    // non-memory instruction gains a multi-cycle execution phase.
    wire fused_fetch_request = (PIPELINED_FETCH != 0) &&
        (state == STATE_EXECUTE) &&
        execute_done && !data_valid && !execute_halt;
    wire fetch_valid = (state == STATE_FETCH) ||
        (state == STATE_PREFETCH) || fused_fetch_request;
    wire fetch_pc_select =
        (state == STATE_FETCH) || (state == STATE_PREFETCH);
    wire fetch_branch_select =
        (state == STATE_EXECUTE) && execute_branch;
    wire fetch_sequential_select =
        (state == STATE_EXECUTE) && !execute_branch;
    wire [7:0] incremented_pc = pc + 8'd1;
    wire [7:0] fetch_address;
    generate
        if (EFFECTIVE_FETCH_ADDRESS_LAYOUT == 0) begin : nested_fetch_address
            assign fetch_address = fetch_pc_select ? pc :
                (execute_branch ? execute_branch_target : incremented_pc);
        end else begin : onehot_fetch_address
            assign fetch_address =
                (pc & {8{fetch_pc_select}}) |
                (execute_branch_target & {8{fetch_branch_select}}) |
                (incremented_pc & {8{fetch_sequential_select}});
        end
    endgenerate
    wire fetch_ready;
    wire [15:0] fetch_read_data;
    wire arbiter_data_valid = (state == STATE_EXECUTE) && data_valid;
    wire arbiter_data_ready;

    assign instruction_valid = (state == STATE_EXECUTE);
    assign halted = (state == STATE_HALTED);
    assign data_ready = arbiter_data_ready;
    assign data_read_data = memory_read_data;

    von_neumann_memory_arbiter #(
        .EXCLUSIVE_REQUESTS(1),
        .ADDRESS_LAYOUT(EFFECTIVE_ARBITER_ADDRESS_LAYOUT)
    ) arbiter (
        .clk(clk), .reset(reset),
        .fetch_valid(fetch_valid), .fetch_address(fetch_address),
        .fetch_ready(fetch_ready), .fetch_read_data(fetch_read_data),
        .data_valid(arbiter_data_valid),
        .data_write_enable(data_write_enable),
        .data_address(data_address), .data_write_data(data_write_data),
        .data_ready(arbiter_data_ready), .data_read_data(),
        .memory_address(memory_address),
        .memory_write_data(memory_write_data),
        .memory_write_enable(memory_write_enable),
        .memory_access_kind(memory_access_kind),
        .memory_valid(memory_valid), .memory_ready(memory_ready),
        .memory_read_data(memory_read_data)
    );

    // The CPU instantiates the arbiter with EXCLUSIVE_REQUESTS=1.
    // Treat mutual exclusion as a checked controller invariant, not merely
    // an undocumented assumption of the optimized arbiter implementation.
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (!reset && fetch_valid && arbiter_data_valid)
            $fatal(1, "exclusive CPU arbiter received simultaneous fetch and data requests");
    end
`endif

    always @(posedge clk) begin
        if (reset) begin
            state <= STATE_FETCH;
            pc <= 8'h00;
            instruction <= 16'h0000;
        end else begin
            case (state)
                STATE_FETCH: begin
                    if (fetch_ready) begin
                        instruction <= fetch_read_data;
                        state <= STATE_EXECUTE;
                    end
                end
                STATE_EXECUTE: begin
                    if (execute_halt) begin
                        state <= STATE_HALTED;
                    end else if (execute_done && (!data_valid || data_ready)) begin
                        if ((PIPELINED_FETCH != 0) && !data_valid) begin
                            // Retire once and advance PC to the successor fetch.
                            pc <= fetch_address;
                            if (fetch_ready) begin
                                // Capture successor immediately: no separate
                                // FETCH or PREFETCH cycle is needed.
                                instruction <= fetch_read_data;
                            end else begin
                                // Hold the PC address in the PREFETCH state.
                                state <= STATE_PREFETCH;
                            end
                        end else begin
                            // LOAD/STORE retain a separate successor-fetch cycle.
                            pc <= execute_branch ? execute_branch_target : (pc + 8'd1);
                            state <= STATE_FETCH;
                        end
                    end
                end
                STATE_PREFETCH: begin
                    // Current instruction has already retired. Wait for its
                    // held successor fetch without re-executing the instruction.
                    if (fetch_ready) begin
                        instruction <= fetch_read_data;
                        state <= STATE_EXECUTE;
                    end
                end
                STATE_HALTED: state <= STATE_HALTED;
                default: begin
                    state <= STATE_FETCH;
                    pc <= 8'h00;
                end
            endcase
        end
    end
endmodule
