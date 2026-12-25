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
    parameter STACK_BOTTOM = 8'hE0,
    // 0=internal inferred 256x16 memory, 1=external valid/ready backend.
    parameter USE_EXTERNAL_MEMORY = 0
) (
    input wire clk, input wire reset,
    output wire [7:0] debug_pc, output wire debug_halted,
    output wire [127:0] debug_registers, output wire debug_zero_flag,
    output wire [7:0] debug_stack_pointer, output wire debug_stack_fault,
    output wire debug_fault,
    // Unified-memory backend request/response interface. These ports are
    // observable in internal-memory mode and active when USE_EXTERNAL_MEMORY=1.
    output wire mem_req_valid,
    output wire mem_req_access_kind,
    output wire mem_req_write_enable,
    output wire [7:0] mem_req_address,
    output wire [15:0] mem_req_write_data,
    input wire mem_req_ready,
    input wire [15:0] mem_rsp_read_data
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
    wire memory_backend_ready;
    wire [15:0] memory_backend_read_data;
    wire memory_delay_ready;
    reg memory_wait_busy;
    reg [31:0] memory_wait_counter;

    // Optional deterministic ready/valid wait-state model. The default zero
    // preserves the original immediate-ready shared-memory behavior.
    // The deterministic delay model is placed before the backend request.
    // Once the configured delay expires, the backend sees a stable valid
    // request until its own ready signal accepts it.
    assign memory_delay_ready = (MEMORY_WAIT_CYCLES == 0) ? 1'b1 :
        (memory_wait_busy && (memory_wait_counter == 0));
    assign mem_req_valid = memory_valid && memory_delay_ready && !reset;
    assign mem_req_access_kind = memory_access_kind;
    assign mem_req_write_enable = memory_write_enable;
    assign mem_req_address = memory_address;
    assign mem_req_write_data = memory_write_data;

    // CPU-side acceptance requires both the optional test delay and a real
    // backend ready response. Reset suppresses acceptance as well as request.
    assign memory_ready = memory_valid && memory_delay_ready &&
        memory_backend_ready && !reset;
    assign memory_read_data = memory_backend_read_data;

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

    wire internal_memory_ready;
    wire [15:0] internal_memory_read_data;

    // Keep the original top-level memory instance name and hierarchy so
    // existing simulation benches can inspect or load dut.memory.mem[].
    // In external mode this inferred array is disabled and its outputs are
    // not selected; synthesis can remove the unused backend.
    von_neumann_shared_memory256x16 memory (
        .clk(clk), .valid((USE_EXTERNAL_MEMORY == 0) ? mem_req_valid : 1'b0),
        .access_kind(mem_req_access_kind), .write_enable(mem_req_write_enable),
        .address(mem_req_address), .write_data(mem_req_write_data),
        .read_data(internal_memory_read_data), .ready(internal_memory_ready)
    );

    generate
        if (USE_EXTERNAL_MEMORY != 0) begin : external_memory_backend
            // External SRAM/BRAM/controller must honor valid/ready and keep
            // read_data valid for the acceptance edge. The CPU holds request
            // fields until mem_req_ready; reset withdraws mem_req_valid.
            assign memory_backend_ready = mem_req_ready;
            assign memory_backend_read_data = mem_rsp_read_data;
        end else begin : internal_memory_backend_select
            assign memory_backend_ready = internal_memory_ready;
            assign memory_backend_read_data = internal_memory_read_data;
        end
    endgenerate
endmodule
