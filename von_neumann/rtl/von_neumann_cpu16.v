// Integrated 16-bit stored-program CPU.
// RF_LAYOUT=0 uses conventional word storage; RF_LAYOUT=1 uses MatrixFlow bit planes.
module von_neumann_cpu16 #(
    // 0..3 select explicit layouts; 4=AUTO from the measured fetch policy.
    parameter RF_LAYOUT = 0,
    parameter ALU_LAYOUT = 0,
    parameter PIPELINED_FETCH = 0,
    parameter MEMORY_WAIT_CYCLES = 0,
    parameter FETCH_ADDRESS_LAYOUT = 2,
    parameter ARBITER_ADDRESS_LAYOUT = 2,
    parameter STACK_TOP = 8'hFF,
    parameter STACK_BOTTOM = 8'hE0
) (
    input wire clk, input wire reset,
    output wire [7:0] debug_pc, output wire debug_halted,
    output wire [127:0] debug_registers, output wire debug_zero_flag,
    output wire [7:0] debug_stack_pointer, output wire debug_stack_fault,
    output wire debug_fault
);
    // Current Pareto compromises from the latest full-CPU Nangate45 sweep:
    // RF_LAYOUT=2 without fusion is near-minimum area and much faster than
    // layout 3; RF_LAYOUT=3 with fusion is the smallest fused configuration
    // and is within about 16 ps of the fastest fused layout (RF_LAYOUT=1).
    localparam EFFECTIVE_RF_LAYOUT =
        (RF_LAYOUT == 4) ? ((PIPELINED_FETCH != 0) ? 3 : 2) : RF_LAYOUT;

    wire [15:0] instruction;
    wire instruction_valid;
    wire execute_done, execute_branch, execute_halt;
    wire [7:0] execute_branch_target;
    wire data_valid, data_write_enable;
    wire [7:0] data_address;
    wire [15:0] data_write_data, data_read_data;
    wire data_ready;
    wire [7:0] memory_address;
    wire [15:0] memory_write_data, memory_read_data;
    wire memory_write_enable, memory_access_kind, memory_valid, memory_ready;
    wire memory_ram_ready;
    reg memory_wait_busy;
    reg [31:0] memory_wait_counter;

    // Optional deterministic ready/valid wait-state model. The default zero
    // preserves the original immediate-ready shared-memory behavior.
    assign memory_ready = (MEMORY_WAIT_CYCLES == 0) ? memory_valid :
        (memory_valid && memory_wait_busy && (memory_wait_counter == 0));

    always @(posedge clk) begin
        if (reset) begin
            memory_wait_busy <= 1'b0;
            memory_wait_counter <= 32'd0;
        end else if (MEMORY_WAIT_CYCLES == 0) begin
            memory_wait_busy <= 1'b0;
            memory_wait_counter <= 32'd0;
        end else if (!memory_valid) begin
            memory_wait_busy <= 1'b0;
            memory_wait_counter <= 32'd0;
        end else if (!memory_wait_busy) begin
            memory_wait_busy <= 1'b1;
            memory_wait_counter <= MEMORY_WAIT_CYCLES - 1;
        end else if (memory_wait_counter != 0) begin
            memory_wait_counter <= memory_wait_counter - 1'b1;
        end else if (memory_valid && memory_ready) begin
            memory_wait_busy <= 1'b0;
            memory_wait_counter <= 32'd0;
        end
    end

    von_neumann_cpu_bus_controller #(
        .PIPELINED_FETCH(PIPELINED_FETCH),
        .FETCH_ADDRESS_LAYOUT(FETCH_ADDRESS_LAYOUT),
        .ARBITER_ADDRESS_LAYOUT(ARBITER_ADDRESS_LAYOUT)
    ) controller (
        .clk(clk), .reset(reset), .pc(debug_pc), .instruction(instruction),
        .instruction_valid(instruction_valid), .halted(debug_halted),
        .execute_done(execute_done), .execute_branch(execute_branch),
        .execute_branch_target(execute_branch_target), .execute_halt(execute_halt),
        .data_valid(data_valid), .data_write_enable(data_write_enable),
        .data_address(data_address), .data_write_data(data_write_data),
        .data_ready(data_ready), .data_read_data(data_read_data),
        .memory_address(memory_address), .memory_write_data(memory_write_data),
        .memory_write_enable(memory_write_enable),
        .memory_access_kind(memory_access_kind), .memory_valid(memory_valid),
        .memory_ready(memory_ready), .memory_read_data(memory_read_data)
    );

    von_neumann_cpu16_execution_unit #(.RF_LAYOUT(EFFECTIVE_RF_LAYOUT), .ALU_LAYOUT(ALU_LAYOUT), .STACK_TOP(STACK_TOP), .STACK_BOTTOM(STACK_BOTTOM)) execute (
        .clk(clk), .reset(reset), .instruction_valid(instruction_valid),
        .instruction(instruction), .program_counter(debug_pc),
        .execute_done(execute_done),
        .execute_branch(execute_branch), .execute_branch_target(execute_branch_target),
        .execute_halt(execute_halt), .data_valid(data_valid),
        .data_write_enable(data_write_enable), .data_address(data_address),
        .data_write_data(data_write_data), .data_ready(data_ready),
        .data_read_data(data_read_data), .debug_registers(debug_registers),
        .debug_zero_flag(debug_zero_flag),
        .debug_stack_pointer(debug_stack_pointer),
        .debug_stack_fault(debug_stack_fault), .debug_fault(debug_fault)
    );

    // A synchronous reset aborts any in-flight bus transaction. In
    // particular, do not allow a STORE or CALL stack push to commit on the
    // same rising edge that resets the controller/execution-unit state.
    von_neumann_shared_memory256x16 memory (
        .clk(clk), .valid(memory_valid && memory_ready && !reset), .access_kind(memory_access_kind),
        .write_enable(memory_write_enable), .address(memory_address),
        .write_data(memory_write_data), .read_data(memory_read_data),
        .ready(memory_ram_ready)
    );
endmodule
