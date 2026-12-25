`timescale 1ns/1ps
module tb_von_neumann_cpu16_reference_diff #(
    parameter integer EXPECTED_STEPS = 1,
    parameter integer MEMORY_WAIT_CYCLES = 0,
    parameter integer RF_LAYOUT = 0,
    parameter [7:0] STACK_TOP = 8'hFF,
    parameter [7:0] STACK_BOTTOM = 8'hE0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] debug_pc;
    wire debug_halted;
    wire [127:0] debug_registers;
    wire debug_zero_flag;
    wire [7:0] debug_stack_pointer;
    wire debug_stack_fault;
    wire debug_fault;

    reg [15:0] initial_memory [0:255];
    reg [7:0] expected_pc [0:EXPECTED_STEPS-1];
    reg expected_halted [0:EXPECTED_STEPS-1];
    reg [127:0] expected_registers [0:EXPECTED_STEPS-1];
    reg expected_zero_flag [0:EXPECTED_STEPS-1];
    reg [7:0] expected_stack_pointer [0:EXPECTED_STEPS-1];
    reg expected_stack_fault [0:EXPECTED_STEPS-1];
    reg expected_fault [0:EXPECTED_STEPS-1];
    reg [15:0] expected_memory [0:EXPECTED_STEPS*256-1];

    integer i;
    integer memory_index;
    integer trace_index = 0;
    integer cycles = 0;
    reg retirement_event = 1'b0;

    von_neumann_cpu16 #(
        .RF_LAYOUT(RF_LAYOUT),
        .ALU_LAYOUT(0),
        .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(STACK_TOP),
        .STACK_BOTTOM(STACK_BOTTOM)
    ) dut (
        .clk(clk),
        .reset(reset),
        .debug_pc(debug_pc),
        .debug_halted(debug_halted),
        .debug_registers(debug_registers),
        .debug_zero_flag(debug_zero_flag),
        .debug_stack_pointer(debug_stack_pointer),
        .debug_stack_fault(debug_stack_fault),
        .debug_fault(debug_fault)
    );

    // Capture the pre-edge retirement handshake, then compare the committed
    // post-edge architectural state against the Python reference trace.
    always @(posedge clk) begin
        if (reset) begin
            retirement_event = 1'b0;
        end else begin
            retirement_event = dut.instruction_valid && dut.execute_done;
            if (retirement_event) begin
                #1;
                if (trace_index >= EXPECTED_STEPS)
                    $fatal(1, "RTL retired more instructions than the reference trace");
                if (debug_pc !== expected_pc[trace_index])
                    $fatal(1, "PC mismatch at reference step %0d: RTL=%02x expected=%02x",
                        trace_index, debug_pc, expected_pc[trace_index]);
                if (debug_halted !== expected_halted[trace_index])
                    $fatal(1, "HALT mismatch at reference step %0d", trace_index);
                if (debug_registers !== expected_registers[trace_index])
                    $fatal(1, "register mismatch at reference step %0d: RTL=%032x expected=%032x",
                        trace_index, debug_registers, expected_registers[trace_index]);
                if (debug_zero_flag !== expected_zero_flag[trace_index])
                    $fatal(1, "zero-flag mismatch at reference step %0d", trace_index);
                if (debug_stack_pointer !== expected_stack_pointer[trace_index])
                    $fatal(1, "stack-pointer mismatch at reference step %0d", trace_index);
                if (debug_stack_fault !== expected_stack_fault[trace_index])
                    $fatal(1, "stack-fault mismatch at reference step %0d", trace_index);
                if (debug_fault !== expected_fault[trace_index])
                    $fatal(1, "illegal-instruction fault mismatch at reference step %0d", trace_index);
                for (memory_index = 0; memory_index < 256; memory_index = memory_index + 1) begin
                    if (dut.memory.mem[memory_index] !==
                        expected_memory[trace_index*256 + memory_index])
                        $fatal(1, "memory mismatch at reference step %0d address %02x: RTL=%04x expected=%04x",
                            trace_index, memory_index,
                            dut.memory.mem[memory_index],
                            expected_memory[trace_index*256 + memory_index]);
                end
                trace_index = trace_index + 1;
            end
        end
    end

    initial begin
        $readmemh("initial_memory.hex", initial_memory);
        $readmemh("expected_pc.hex", expected_pc);
        $readmemh("expected_halted.hex", expected_halted);
        $readmemh("expected_registers.hex", expected_registers);
        $readmemh("expected_zero_flag.hex", expected_zero_flag);
        $readmemh("expected_stack_pointer.hex", expected_stack_pointer);
        $readmemh("expected_stack_fault.hex", expected_stack_fault);
        $readmemh("expected_fault.hex", expected_fault);
        $readmemh("expected_memory.hex", expected_memory);

        for (i = 0; i < 256; i = i + 1)
            dut.memory.mem[i] = initial_memory[i];

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while (!debug_halted && cycles < 100000) begin
            @(posedge clk);
            #3;
            cycles = cycles + 1;
        end

        if (!debug_halted)
            $fatal(1, "CPU did not halt within simulation cycle limit");
        if (trace_index != EXPECTED_STEPS)
            $fatal(1, "retirement trace length mismatch: RTL=%0d expected=%0d",
                trace_index, EXPECTED_STEPS);

        $display("PASS: CPU16 RTL matches Python architectural trace; layout=%0d wait=%0d steps=%0d cycles=%0d",
            RF_LAYOUT, MEMORY_WAIT_CYCLES, EXPECTED_STEPS, cycles);
        $finish;
    end
endmodule
