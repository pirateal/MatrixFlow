`timescale 1ns/1ps
module tb_von_neumann_cpu16_reset_recovery #(
    parameter integer MEMORY_WAIT_CYCLES = 3,
    parameter integer TEST_KIND = 0 // 0=reset during STORE back-pressure, 1=illegal-fault reset, 2=stack-fault reset
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    wire [7:0] pc;
    wire halted;
    wire [127:0] registers;
    wire zero_flag;
    wire [7:0] stack_pointer;
    wire stack_fault;
    wire debug_fault;
    integer i;
    integer cycles = 0;
    reg [15:0] sentinel = 16'hABCD;

    von_neumann_cpu16 #(
        .RF_LAYOUT(2),
        .ALU_LAYOUT(4),
        .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF),
        .STACK_BOTTOM(8'hE0)
    ) dut (
        .clk(clk), .reset(reset),
        .debug_pc(pc), .debug_halted(halted),
        .debug_registers(registers), .debug_zero_flag(zero_flag),
        .debug_stack_pointer(stack_pointer),
        .debug_stack_fault(stack_fault), .debug_fault(debug_fault)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1)
            dut.memory.mem[i] = 16'h0000;

        if (TEST_KIND == 0) begin
            // LDI R1,0x2A; STORE R1,[0x80]; HALT.
            dut.memory.mem[0] = 16'h122A;
            dut.memory.mem[1] = 16'h7280;
            dut.memory.mem[2] = 16'hF000;
            dut.memory.mem[8'h80] = sentinel;
        end else if (TEST_KIND == 1) begin
            // Illegal extended sub-opcode faults; reset replaces it with NOP.
            dut.memory.mem[0] = 16'hE004;
            dut.memory.mem[1] = 16'hF000;
        end else begin
            // Empty-stack RET faults; reset replaces it with NOP.
            dut.memory.mem[0] = 16'hD000;
            dut.memory.mem[1] = 16'hF000;
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;

        if (TEST_KIND == 0) begin
            // Reset while STORE is genuinely stalled, before it is accepted.
            wait (dut.instruction_valid && dut.instruction[15:12] == 4'h7 &&
                  dut.data_valid && dut.memory_wait_busy &&
                  (dut.memory_wait_counter > 0) && !dut.memory_ready);
            @(negedge clk);
            if (!dut.data_valid || dut.memory_ready)
                $fatal(1, "STORE was not still back-pressured at reset point");
            reset = 1'b1;
            @(posedge clk);
            #1;
            if (dut.memory.mem[8'h80] !== sentinel)
                $fatal(1, "stalled STORE changed memory during reset");
            if (pc !== 8'h00 || halted || stack_pointer !== 8'hFF ||
                dut.memory_wait_busy || dut.memory_wait_counter !== 0 || dut.data_valid)
                $fatal(1, "reset during back-pressure did not restore clean CPU state");

            @(negedge clk);
            reset = 1'b0;
            wait (halted);
            #1;
            if (dut.memory.mem[8'h80] !== 16'h002A)
                $fatal(1, "CPU failed to restart and complete STORE after reset recovery");
            if (stack_fault || debug_fault || stack_pointer !== 8'hFF)
                $fatal(1, "unexpected fault or stack state after reset recovery");
            $display("PASS: reset during STORE back-pressure aborts request and restarts CPU, wait=%0d",
                MEMORY_WAIT_CYCLES);
        end else begin
            if (TEST_KIND == 1)
                wait (halted && debug_fault);
            else
                wait (halted && stack_fault);

            @(negedge clk);
            // Make the reset vector a valid NOP; memory itself must survive reset.
            dut.memory.mem[0] = 16'h0000;
            reset = 1'b1;
            @(posedge clk);
            #1;
            if (pc !== 8'h00 || halted || debug_fault || stack_fault ||
                stack_pointer !== 8'hFF || !zero_flag)
                $fatal(1, "reset did not clear fault and restore architectural state");
            if (dut.memory.mem[0] !== 16'h0000 || dut.memory.mem[1] !== 16'hF000)
                $fatal(1, "reset unexpectedly cleared or corrupted unified memory");

            @(negedge clk);
            reset = 1'b0;
            wait (halted);
            #1;
            if (pc !== 8'h01 || debug_fault || stack_fault || stack_pointer !== 8'hFF)
                $fatal(1, "CPU did not recover and run valid program after fault reset");
            $display("PASS: %s fault clears on reset and CPU resumes, wait=%0d",
                (TEST_KIND == 1) ? "illegal-instruction" : "stack-underflow",
                MEMORY_WAIT_CYCLES);
        end
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "reset recovery test timeout");
    end
endmodule
