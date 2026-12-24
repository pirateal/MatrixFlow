// Single-port von Neumann fetch/execute controller.
// Fetch and execution-unit data requests share one physical memory port.
// The execution unit holds data_valid and its payload until data_ready.
module von_neumann_cpu_bus_controller #(
    parameter PIPELINED_FETCH = 0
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
    reg [1:0] state;
    // When enabled, use the otherwise-idle memory port during a completed
    // non-memory instruction to fetch its successor in the same execute cycle.
    // If that fetch stalls, prefetch_pending suppresses duplicate execution.
    // The PC itself is advanced to the outstanding fetch address, so no
    // duplicate 8-bit prefetch-address register is required.
    reg prefetch_pending;
    wire fused_fetch_request = (PIPELINED_FETCH != 0) &&
        (state == STATE_EXECUTE) && !prefetch_pending &&
        execute_done && !data_valid && !execute_halt;
    wire fetch_valid = (state == STATE_FETCH) || prefetch_pending || fused_fetch_request;
    wire [7:0] fetch_address =
        ((state == STATE_FETCH) || prefetch_pending) ? pc :
        (execute_branch ? execute_branch_target : (pc + 8'd1));
    wire fetch_ready;
    wire [15:0] fetch_read_data;
    wire arbiter_data_valid = (state == STATE_EXECUTE) && !prefetch_pending && data_valid;
    wire arbiter_data_ready;

    assign instruction_valid = (state == STATE_EXECUTE) && !prefetch_pending;
    assign halted = (state == STATE_HALTED);
    assign data_ready = arbiter_data_ready;
    assign data_read_data = memory_read_data;

    von_neumann_memory_arbiter #(.EXCLUSIVE_REQUESTS(1)) arbiter (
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

    always @(posedge clk) begin
        if (reset) begin
            state <= STATE_FETCH;
            pc <= 8'h00;
            instruction <= 16'h0000;
            prefetch_pending <= 1'b0;
        end else begin
            case (state)
                STATE_FETCH: begin
                    if (fetch_ready) begin
                        instruction <= fetch_read_data;
                        state <= STATE_EXECUTE;
                    end
                end
                STATE_EXECUTE: begin
                    if (prefetch_pending) begin
                        // The current instruction has already committed. Wait
                        // for its held successor fetch without re-executing it.
                        if (fetch_ready) begin
                            instruction <= fetch_read_data;
                            prefetch_pending <= 1'b0;
                        end
                    end else if (execute_halt) begin
                        state <= STATE_HALTED;
                    end else if (execute_done && (!data_valid || data_ready)) begin
                        if ((PIPELINED_FETCH != 0) && !data_valid) begin
                            if (fetch_ready) begin
                                // Retire current op and capture next instruction
                                // at this same edge: no separate FETCH state.
                                pc <= fetch_address;
                                instruction <= fetch_read_data;
                            end else begin
                                // Retire once and advance PC to the outstanding
                                // fetch address. PC then holds that address until
                                // memory accepts the request.
                                pc <= fetch_address;
                                prefetch_pending <= 1'b1;
                            end
                        end else begin
                            // LOAD/STORE still require the shared port, so their
                            // successor fetch remains a separate memory cycle.
                            pc <= execute_branch ? execute_branch_target : (pc + 8'd1);
                            state <= STATE_FETCH;
                        end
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
