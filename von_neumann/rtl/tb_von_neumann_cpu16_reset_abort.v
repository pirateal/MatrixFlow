`timescale 1ns/1ps
module tb_von_neumann_cpu16_reset_abort #(
    parameter integer MEMORY_WAIT_CYCLES = 3,
    parameter integer TEST_KIND = 0 // 0=STORE, 1=CALL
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
    integer cycles = 0;
    reg [15:0] sentinel;

    von_neumann_cpu16 #(
        .RF_LAYOUT(0),
        .ALU_LAYOUT(0),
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
        for (integer i = 0; i < 256; i = i + 1)
            dut.memory.mem[i] = 16'h0000;

        if (TEST_KIND == 0) begin
            // LDI R1,0x2A; STORE R1,[0x80]; HALT.
            dut.memory.mem[0] = 16'h122A;
            dut.memory.mem[1] = 16'h7280;
            sentinel = 16'hABCD;
            dut.memory.mem[8'h80] = sentinel;
        end else begin
            // CALL 4; HALT. A CALL tries to push return PC 1 to MEM[0xFF].
            dut.memory.mem[0] = 16'hC004;
            dut.memory.mem[1] = 16'hF000;
            dut.memory.mem[4] = 16'hD000;
            sentinel = 16'hBEEF;
            dut.memory.mem[8'hFF] = sentinel;
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;

        // Wait until the data request is being accepted. Assert synchronous
        // reset at the falling edge immediately before the acceptance edge.
        if (TEST_KIND == 0) begin
            wait (dut.instruction_valid &&
                  dut.instruction[15:12] == 4'h7 &&
                  dut.data_valid && dut.memory_ready);
        end else begin
            wait (dut.instruction_valid &&
                  dut.instruction[15:12] == 4'hC &&
                  dut.data_valid && dut.memory_ready);
        end
        @(negedge clk);
        if (!dut.memory_valid || !dut.memory_ready)
            $fatal(1, "test did not reach a valid, ready memory handshake");
        reset = 1'b1;
        @(posedge clk);
        #1;

        if (TEST_KIND == 0 && dut.memory.mem[8'h80] !== sentinel)
            $fatal(1, "STORE committed on reset edge: memory[80]=%04x expected=%04x",
                dut.memory.mem[8'h80], sentinel);
        if (TEST_KIND == 1 && dut.memory.mem[8'hFF] !== sentinel)
            $fatal(1, "CALL stack write committed on reset edge: memory[FF]=%04x expected=%04x",
                dut.memory.mem[8'hFF], sentinel);
        if (pc !== 8'h00 || halted || stack_pointer !== 8'hFF ||
            stack_fault || debug_fault)
            $fatal(1, "CPU architectural reset state is incorrect");

        $display("PASS: reset abort prevents in-flight %s write, wait=%0d",
            (TEST_KIND == 0) ? "STORE" : "CALL", MEMORY_WAIT_CYCLES);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "reset-abort test timeout");
    end
endmodule
