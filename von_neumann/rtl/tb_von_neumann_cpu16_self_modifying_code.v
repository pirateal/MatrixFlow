`timescale 1ns/1ps

module tb_von_neumann_cpu16_self_modifying_code #(
    parameter MEMORY_WAIT_CYCLES = 0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc0, pc1, pc2, pc3, pc4, pc5;
    wire h0, h1, h2, h3, h4, h5;
    wire [127:0] r0, r1, r2, r3, r4, r5;
    wire z0, z1, z2, z3, z4, z5;
    integer cycles = 0;
    integer baseline_cycles = 0;
    integer fused_cycles = 0;
    integer i;

    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_baseline (
        .clk(clk), .reset(reset), .debug_pc(pc0), .debug_halted(h0),
        .debug_registers(r0), .debug_zero_flag(z0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_native (
        .clk(clk), .reset(reset), .debug_pc(pc1), .debug_halted(h1),
        .debug_registers(r1), .debug_zero_flag(z1)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_plane (
        .clk(clk), .reset(reset), .debug_pc(pc2), .debug_halted(h2),
        .debug_registers(r2), .debug_zero_flag(z2)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc3), .debug_halted(h3),
        .debug_registers(r3), .debug_zero_flag(z3)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_plane (
        .clk(clk), .reset(reset), .debug_pc(pc4), .debug_halted(h4),
        .debug_registers(r4), .debug_zero_flag(z4)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_onehot_rf (
        .clk(clk), .reset(reset), .debug_pc(pc5), .debug_halted(h5),
        .debug_registers(r5), .debug_zero_flag(z5)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            cpu_baseline.memory.mem[i] = 16'h0000;
            cpu_fused_native.memory.mem[i] = 16'h0000;
            cpu_fused_plane.memory.mem[i] = 16'h0000;
            cpu_fused_hybrid.memory.mem[i] = 16'h0000;
            cpu_fused_hybrid_plane.memory.mem[i] = 16'h0000;
            cpu_fused_hybrid_onehot_rf.memory.mem[i] = 16'h0000;
        end

        // R1=0x80, then five doublings produce 0x1000 (LDI R0,00).
        cpu_baseline.memory.mem[0] = 16'h1280; // LDI R1,80
        cpu_baseline.memory.mem[1] = 16'h2248; // ADD R1,R1,R1
        cpu_baseline.memory.mem[2] = 16'h2248;
        cpu_baseline.memory.mem[3] = 16'h2248;
        cpu_baseline.memory.mem[4] = 16'h2248;
        cpu_baseline.memory.mem[5] = 16'h2248;
        cpu_baseline.memory.mem[6] = {4'hB, 3'd1, 3'd0, 6'b0}; // STORER R1,[R0]

        // R2=1 is the base of instruction word 1. R3=0xF0, then eight
        // doublings produce 0xF000 (HALT), which overwrites word 1.
        cpu_baseline.memory.mem[7] = 16'h1401; // LDI R2,01
        cpu_baseline.memory.mem[8] = 16'h16F0; // LDI R3,F0
        cpu_baseline.memory.mem[9]  = 16'h26D8; // ADD R3,R3,R3
        cpu_baseline.memory.mem[10] = 16'h26D8;
        cpu_baseline.memory.mem[11] = 16'h26D8;
        cpu_baseline.memory.mem[12] = 16'h26D8;
        cpu_baseline.memory.mem[13] = 16'h26D8;
        cpu_baseline.memory.mem[14] = 16'h26D8;
        cpu_baseline.memory.mem[15] = 16'h26D8;
        cpu_baseline.memory.mem[16] = 16'h26D8;
        cpu_baseline.memory.mem[17] = {4'hB, 3'd3, 3'd2, 6'b0}; // STORER R3,[R2]
        cpu_baseline.memory.mem[18] = 16'h8000; // JMP 0

        for (i = 0; i <= 18; i = i + 1) begin
            cpu_fused_native.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid_onehot_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!h0 || !h1 || !h2 || !h3 || !h4 || !h5) && cycles < 500) begin
            if (!h0) baseline_cycles = baseline_cycles + 1;
            if (!h1 || !h2 || !h3 || !h4 || !h5) fused_cycles = fused_cycles + 1;

            @(posedge clk);
            #1;
            cycles = cycles + 1;

            if (pc1 !== pc2 || h1 !== h2 || r1 !== r2 || z1 !== z2 ||
                pc1 !== pc3 || h1 !== h3 || r1 !== r3 || z1 !== z3 ||
                pc1 !== pc4 || h1 !== h4 || r1 !== r4 || z1 !== z4 ||
                pc1 !== pc5 || h1 !== h5 || r1 !== r5 || z1 !== z5)
                $fatal(1, "self-modifying fused CPU variants diverged at cycle %0d",cycles);
        end

        if (!h0 || !h1 || !h2 || !h3 || !h4 || !h5)
            $fatal(1, "self-modifying program failed to halt");
        if (pc0 !== 8'd1 || pc1 !== pc0 || pc5 !== pc0)
            $fatal(1, "self-modifying program final PC incorrect: %0d/%0d",pc0,pc1);
        if (r0[31:16] !== 16'h1000 ||
            r0[47:32] !== 16'h0001 ||
            r0[63:48] !== 16'hF000)
            $fatal(1, "self-modifying program register results incorrect: %h",r0);
        if (r0 !== r1 || r0 !== r2 || r0 !== r3 || r0 !== r4 || r0 !== r5)
            $fatal(1, "baseline and fused self-modifying register states differ");
        if (z0 !== 1'b1 || z0 !== z1 || z0 !== z2 || z0 !== z3 || z0 !== z4 || z0 !== z5)
            $fatal(1, "self-modifying program zero flag incorrect");
        if (cpu_baseline.memory.mem[8'h00] !== 16'h1000 ||
            cpu_baseline.memory.mem[8'h01] !== 16'hF000)
            $fatal(1, "baseline did not retain modified instruction words");
        if (cpu_fused_native.memory.mem[8'h00] !== 16'h1000 ||
            cpu_fused_native.memory.mem[8'h01] !== 16'hF000 ||
            cpu_fused_plane.memory.mem[8'h00] !== 16'h1000 ||
            cpu_fused_plane.memory.mem[8'h01] !== 16'hF000 ||
            cpu_fused_hybrid.memory.mem[8'h00] !== 16'h1000 ||
            cpu_fused_hybrid.memory.mem[8'h01] !== 16'hF000 ||
            cpu_fused_hybrid_plane.memory.mem[8'h00] !== 16'h1000 ||
            cpu_fused_hybrid_plane.memory.mem[8'h01] !== 16'hF000 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h00] !== 16'h1000 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h01] !== 16'hF000)
            $fatal(1, "fused CPU variants did not fetch modified unified-memory words");

        for (i = 0; i < 256; i = i + 1) begin
            if (cpu_baseline.memory.mem[i] !== cpu_fused_native.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_onehot_rf.memory.mem[i])
                $fatal(1, "self-modifying memory mismatch at %02x",i);
        end

        if (fused_cycles >= baseline_cycles)
            $fatal(1, "self-modifying program did not benefit from fusion: %0d -> %0d",
                baseline_cycles,fused_cycles);

        $display("PASS: unified-memory self-modifying code; memory_wait=%0d baseline=%0d fused=%0d cycles",
            MEMORY_WAIT_CYCLES,baseline_cycles,fused_cycles);
        $finish;
    end
endmodule
