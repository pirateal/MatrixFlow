`timescale 1ns/1ps

module tb_von_neumann_cpu16_stack_bounds #(
    parameter MEMORY_WAIT_CYCLES = 0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] u_pc0, u_pc1, u_pc2, o_pc0, o_pc1, o_pc2;
    wire u_h0, u_h1, u_h2, o_h0, o_h1, o_h2;
    wire [127:0] u_r0, u_r1, u_r2, o_r0, o_r1, o_r2;
    wire u_z0, u_z1, u_z2, o_z0, o_z1, o_z2;
    wire [7:0] u_sp0, u_sp1, u_sp2, o_sp0, o_sp1, o_sp2;
    wire u_fault0, u_fault1, u_fault2, o_fault0, o_fault1, o_fault2;
    integer cycles = 0;
    integer i;

    // The exclusive CPU arbiter must remain safe through stack traps too.
    always @(posedge clk) begin
        if (!reset) begin
            if (underflow_baseline.controller.fetch_valid && underflow_baseline.controller.arbiter_data_valid)
                $fatal(1, "underflow_baseline issued simultaneous fetch/data requests");
            if (underflow_matrixflow.controller.fetch_valid && underflow_matrixflow.controller.arbiter_data_valid)
                $fatal(1, "underflow_matrixflow issued simultaneous fetch/data requests");
            if (underflow_onehot.controller.fetch_valid && underflow_onehot.controller.arbiter_data_valid)
                $fatal(1, "underflow_onehot issued simultaneous fetch/data requests");
            if (overflow_baseline.controller.fetch_valid && overflow_baseline.controller.arbiter_data_valid)
                $fatal(1, "overflow_baseline issued simultaneous fetch/data requests");
            if (overflow_matrixflow.controller.fetch_valid && overflow_matrixflow.controller.arbiter_data_valid)
                $fatal(1, "overflow_matrixflow issued simultaneous fetch/data requests");
            if (overflow_onehot.controller.fetch_valid && overflow_onehot.controller.arbiter_data_valid)
                $fatal(1, "overflow_onehot issued simultaneous fetch/data requests");
        end
    end

    // Empty-stack RET must trap without touching memory.
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) underflow_baseline (
        .clk(clk), .reset(reset), .debug_pc(u_pc0), .debug_halted(u_h0),
        .debug_registers(u_r0), .debug_zero_flag(u_z0),
        .debug_stack_pointer(u_sp0), .debug_stack_fault(u_fault0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) underflow_matrixflow (
        .clk(clk), .reset(reset), .debug_pc(u_pc1), .debug_halted(u_h1),
        .debug_registers(u_r1), .debug_zero_flag(u_z1),
        .debug_stack_pointer(u_sp1), .debug_stack_fault(u_fault1)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) underflow_onehot (
        .clk(clk), .reset(reset), .debug_pc(u_pc2), .debug_halted(u_h2),
        .debug_registers(u_r2), .debug_zero_flag(u_z2),
        .debug_stack_pointer(u_sp2), .debug_stack_fault(u_fault2)
    );

    // Repeated CALL 0 fills all 32 stack words. The 33rd CALL must trap
    // without writing below STACK_BOTTOM (0xE0).
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) overflow_baseline (
        .clk(clk), .reset(reset), .debug_pc(o_pc0), .debug_halted(o_h0),
        .debug_registers(o_r0), .debug_zero_flag(o_z0),
        .debug_stack_pointer(o_sp0), .debug_stack_fault(o_fault0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) overflow_matrixflow (
        .clk(clk), .reset(reset), .debug_pc(o_pc1), .debug_halted(o_h1),
        .debug_registers(o_r1), .debug_zero_flag(o_z1),
        .debug_stack_pointer(o_sp1), .debug_stack_fault(o_fault1)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES),
        .STACK_TOP(8'hFF), .STACK_BOTTOM(8'hE0)
    ) overflow_onehot (
        .clk(clk), .reset(reset), .debug_pc(o_pc2), .debug_halted(o_h2),
        .debug_registers(o_r2), .debug_zero_flag(o_z2),
        .debug_stack_pointer(o_sp2), .debug_stack_fault(o_fault2)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            underflow_baseline.memory.mem[i] = 16'h0000;
            underflow_matrixflow.memory.mem[i] = 16'h0000;
            underflow_onehot.memory.mem[i] = 16'h0000;
            overflow_baseline.memory.mem[i] = 16'h0000;
            overflow_matrixflow.memory.mem[i] = 16'h0000;
            overflow_onehot.memory.mem[i] = 16'h0000;
        end

        underflow_baseline.memory.mem[0] = 16'hD000; // RET on empty stack
        underflow_matrixflow.memory.mem[0] = 16'hD000;
        underflow_onehot.memory.mem[0] = 16'hD000;
        overflow_baseline.memory.mem[0] = 16'hC000;  // CALL 0 forever until full
        overflow_matrixflow.memory.mem[0] = 16'hC000;
        overflow_onehot.memory.mem[0] = 16'hC000;

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!u_h0 || !u_h1 || !u_h2 || !o_h0 || !o_h1 || !o_h2) && cycles < 1000) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;

            if (u_pc0 !== u_pc1 || u_h0 !== u_h1 ||
                u_r0 !== u_r1 || u_z0 !== u_z1 ||
                u_sp0 !== u_sp1 || u_fault0 !== u_fault1 ||
                u_pc0 !== u_pc2 || u_h0 !== u_h2 || u_r0 !== u_r2 || u_z0 !== u_z2 ||
                u_sp0 !== u_sp2 || u_fault0 !== u_fault2)
                $fatal(1, "underflow baseline/MatrixFlow mismatch at cycle %0d", cycles);

            if (o_pc0 !== o_pc1 || o_h0 !== o_h1 ||
                o_r0 !== o_r1 || o_z0 !== o_z1 ||
                o_sp0 !== o_sp1 || o_fault0 !== o_fault1 ||
                o_pc0 !== o_pc2 || o_h0 !== o_h2 || o_r0 !== o_r2 || o_z0 !== o_z2 ||
                o_sp0 !== o_sp2 || o_fault0 !== o_fault2)
                $fatal(1, "overflow baseline/MatrixFlow mismatch at cycle %0d", cycles);
        end

        if (!u_h0 || !u_h1 || !u_h2 || !o_h0 || !o_h1 || !o_h2)
            $fatal(1, "stack-bound test timeout");

        if (!u_fault0 || !u_fault1 || !u_fault2 || u_sp0 !== 8'hFF || u_pc0 !== 8'h00 || u_sp2 !== 8'hFF || u_pc2 !== 8'h00)
            $fatal(1, "empty-stack RET did not fault safely");
        if (underflow_baseline.memory.mem[8'hFF] !== 16'h0000 ||
            underflow_matrixflow.memory.mem[8'hFF] !== 16'h0000 ||
            underflow_onehot.memory.mem[8'hFF] !== 16'h0000)
            $fatal(1, "empty-stack RET unexpectedly wrote stack memory");

        if (!o_fault0 || !o_fault1 || !o_fault2 || o_sp0 !== 8'hDF || o_pc0 !== 8'h00 || o_sp2 !== 8'hDF || o_pc2 !== 8'h00)
            $fatal(1, "full-stack CALL did not fault at configured lower bound");
        for (i = 0; i < 32; i = i + 1) begin
            if (overflow_baseline.memory.mem[8'hFF-i] !== 16'h0001 ||
                overflow_matrixflow.memory.mem[8'hFF-i] !== 16'h0001 ||
                overflow_onehot.memory.mem[8'hFF-i] !== 16'h0001)
                $fatal(1, "stack word %02x does not contain saved return PC", 8'hFF-i);
        end
        if (overflow_baseline.memory.mem[8'hDF] !== 16'h0000 ||
            overflow_matrixflow.memory.mem[8'hDF] !== 16'h0000 ||
            overflow_onehot.memory.mem[8'hDF] !== 16'h0000)
            $fatal(1, "overflowing CALL wrote below STACK_BOTTOM");

        for (i = 0; i < 256; i = i + 1) begin
            if (underflow_baseline.memory.mem[i] !== underflow_matrixflow.memory.mem[i] ||
                underflow_baseline.memory.mem[i] !== underflow_onehot.memory.mem[i] ||
                overflow_baseline.memory.mem[i] !== overflow_matrixflow.memory.mem[i] ||
                overflow_baseline.memory.mem[i] !== overflow_onehot.memory.mem[i])
                $fatal(1, "stack-bound memory differs at %02x", i);
        end

        $display("PASS: stack underflow and overflow traps; memory_wait=%0d depth=32, SP and memory boundaries preserved",
            MEMORY_WAIT_CYCLES);
        $finish;
    end
endmodule
