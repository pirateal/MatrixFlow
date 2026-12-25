\`timescale 1ns/1ps
module tb_von_neumann_cpu16_reset_bus_phase #(
    parameter integer MEMORY_WAIT_CYCLES = 3,
    parameter integer TEST_KIND = 0 // 0=FETCH, 1=PREFETCH, 2=CALL, 3=RET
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
    reg [15:0] stack_sentinel = 16'hBEEF;

    von_neumann_cpu16 #(
        .RF_LAYOUT(2),
        .ALU_LAYOUT(4),
        .PIPELINED_FETCH((TEST_KIND == 1) ? 1 : 0),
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

        if (TEST_KIND == 0 || TEST_KIND == 1) begin
            // LDI R1,0x22; HALT. Kind 1 resets a fused successor prefetch.
            dut.memory.mem[0] = 16'h1222;
            dut.memory.mem[1] = 16'hF000;
        end else begin
            // CALL 4; HALT; ...; RET. CALL pushes return PC 1 at MEM[FF].
            dut.memory.mem[0] = 16'hC004;
            dut.memory.mem[1] = 16'hF000;
            dut.memory.mem[4] = 16'hD000;
            if (TEST_KIND == 2)
                dut.memory.mem[8'hFF] = stack_sentinel;
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;

        case (TEST_KIND)
            0: wait (dut.controller.state == 2'd0 &&
                     dut.memory_valid && dut.memory_wait_busy &&
                     (dut.memory_wait_counter > 0) && !dut.memory_ready);
            1: wait (dut.controller.state == 2'd3 &&
                     dut.memory_valid && dut.memory_wait_busy &&
                     (dut.memory_wait_counter > 0) && !dut.memory_ready);
            2: wait (dut.instruction_valid && (dut.instruction[15:12] == 4'hC) &&
                     dut.data_valid && dut.memory_wait_busy &&
                     (dut.memory_wait_counter > 0) && !dut.memory_ready);
            3: wait (dut.instruction_valid && (dut.instruction[15:12] == 4'hD) &&
                     dut.data_valid && dut.memory_wait_busy &&
                     (dut.memory_wait_counter > 0) && !dut.memory_ready);
            default: $fatal(1, "unsupported TEST_KIND=%0d", TEST_KIND);
        endcase

        @(negedge clk);
        if (!dut.memory_valid || dut.memory_ready || !dut.memory_wait_busy ||
            (dut.memory_wait_counter == 0))
            $fatal(1, "test did not reach the intended stalled request phase");

        if (TEST_KIND == 3 && dut.memory.mem[8'hFF] !== 16'h0001)
            $fatal(1, "RET back-pressure test did not first complete the CALL push");

        reset = 1'b1;
        @(posedge clk);
        #1;

        if (pc !== 8'h00 || halted || stack_pointer !== 8'hFF ||
            stack_fault || debug_fault || !zero_flag)
            $fatal(1, "reset did not restore architectural state");
        if (dut.execute.stack_depth !== 9'd0)
            $fatal(1, "reset did not clear stack depth");
        if (dut.memory_wait_busy || dut.memory_wait_counter !== 32'd0 || dut.data_valid)
            $fatal(1, "reset did not clear the stalled request and wait state");

        if ((TEST_KIND == 2) && dut.memory.mem[8'hFF] !== stack_sentinel)
            $fatal(1, "stalled CALL push changed memory during reset");
        if ((TEST_KIND == 3) && dut.memory.mem[8'hFF] !== 16'h0001)
            $fatal(1, "reset during RET corrupted the previously saved return address");
        if ((TEST_KIND == 0 || TEST_KIND == 1) &&
            (dut.memory.mem[0] !== 16'h1222 || dut.memory.mem[1] !== 16'hF000))
            $fatal(1, "reset changed unified instruction memory");
        if ((TEST_KIND == 0 || TEST_KIND == 1) && registers[31:16] !== 16'h0000)
            $fatal(1, "reset did not clear the register file");

        @(negedge clk);
        reset = 1'b0;
        while (!halted && cycles < 100000) begin
            @(posedge clk);
            #2;
            cycles = cycles + 1;
        end
        if (!halted)
            $fatal(1, "CPU did not recover and halt after reset");

        if (pc !== 8'h01 || stack_pointer !== 8'hFF || stack_fault || debug_fault)
            $fatal(1, "CPU recovery final architectural state is incorrect");
        if (TEST_KIND == 0 || TEST_KIND == 1) begin
            if (registers[31:16] !== 16'h0022)
                $fatal(1, "CPU failed to re-execute LDI after reset");
        end else begin
            if (dut.memory.mem[8'hFF] !== 16'h0001 ||
                dut.execute.stack_depth !== 9'd0)
                $fatal(1, "CALL/RET did not recover and unwind after reset");
        end

        $display("PASS: reset during %s back-pressure and recovery; wait=%0d",
            (TEST_KIND == 0) ? "FETCH" :
            (TEST_KIND == 1) ? "PREFETCH" :
            (TEST_KIND == 2) ? "CALL" : "RET",
            MEMORY_WAIT_CYCLES);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "CPU reset bus phase test timeout");
    end
endmodule
