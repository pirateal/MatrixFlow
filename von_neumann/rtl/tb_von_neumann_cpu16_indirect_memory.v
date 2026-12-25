`timescale 1ns/1ps

module tb_von_neumann_cpu16_indirect_memory #(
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

    // The CPU-specific arbiter fast path is valid only while these request
    // channels remain mutually exclusive. Check every variant every cycle.
    always @(posedge clk) begin
        if (!reset) begin
            if (cpu_baseline.controller.fetch_valid && cpu_baseline.controller.arbiter_data_valid)
                $fatal(1, "cpu_baseline issued simultaneous fetch/data requests");
            if (cpu_fused_native.controller.fetch_valid && cpu_fused_native.controller.arbiter_data_valid)
                $fatal(1, "cpu_fused_native issued simultaneous fetch/data requests");
            if (cpu_fused_plane.controller.fetch_valid && cpu_fused_plane.controller.arbiter_data_valid)
                $fatal(1, "cpu_fused_plane issued simultaneous fetch/data requests");
            if (cpu_fused_hybrid.controller.fetch_valid && cpu_fused_hybrid.controller.arbiter_data_valid)
                $fatal(1, "cpu_fused_hybrid issued simultaneous fetch/data requests");
            if (cpu_fused_hybrid_plane.controller.fetch_valid && cpu_fused_hybrid_plane.controller.arbiter_data_valid)
                $fatal(1, "cpu_fused_hybrid_plane issued simultaneous fetch/data requests");
            if (cpu_fused_hybrid_onehot_rf.controller.fetch_valid && cpu_fused_hybrid_onehot_rf.controller.arbiter_data_valid)
                $fatal(1, "cpu_fused_hybrid_onehot_rf issued simultaneous fetch/data requests");
        end
    end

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

        // Store through R1 twice, then use R7 as another base.
        // Reload through R1 and R7, then store/load through hardwired R0.
        cpu_baseline.memory.mem[0]  = 16'h1290; // LDI R1,90
        cpu_baseline.memory.mem[1]  = 16'h145A; // LDI R2,5A
        cpu_baseline.memory.mem[2]  = {4'hB, 3'd2, 3'd1, 6'b0}; // STORER R2,[R1]
        cpu_baseline.memory.mem[3]  = 16'h1291; // LDI R1,91
        cpu_baseline.memory.mem[4]  = 16'h14A5; // LDI R2,A5
        cpu_baseline.memory.mem[5]  = {4'hB, 3'd2, 3'd1, 6'b0}; // STORER R2,[R1]
        cpu_baseline.memory.mem[6]  = 16'h1F92; // LDI R7,92
        cpu_baseline.memory.mem[7]  = 16'h1C3C; // LDI R6,3C
        cpu_baseline.memory.mem[8]  = {4'hB, 3'd6, 3'd7, 6'b0}; // STORER R6,[R7]
        cpu_baseline.memory.mem[9]  = {4'hA, 3'd3, 3'd1, 6'b0}; // LOADR R3,[R1]
        cpu_baseline.memory.mem[10] = 16'h1290; // LDI R1,90
        cpu_baseline.memory.mem[11] = {4'hA, 3'd4, 3'd1, 6'b0}; // LOADR R4,[R1]
        cpu_baseline.memory.mem[12] = {4'hA, 3'd5, 3'd7, 6'b0}; // LOADR R5,[R7]
        cpu_baseline.memory.mem[13] = 16'h1CC3; // LDI R6,C3
        cpu_baseline.memory.mem[14] = {4'hB, 3'd6, 3'd0, 6'b0}; // STORER R6,[R0]
        cpu_baseline.memory.mem[15] = {4'hA, 3'd3, 3'd0, 6'b0}; // LOADR R3,[R0]
        cpu_baseline.memory.mem[16] = 16'hF000; // HALT

        for (i = 0; i <= 16; i = i + 1) begin
            cpu_fused_native.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
            cpu_fused_hybrid_onehot_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!h0 || !h1 || !h2 || !h3 || !h4 || !h5) && cycles < 300) begin
            if (!h0) baseline_cycles = baseline_cycles + 1;
            if (!h1 || !h2 || !h3 || !h4 || !h5) fused_cycles = fused_cycles + 1;

            @(posedge clk);
            #1;
            cycles = cycles + 1;

            if (pc1 !== pc2 || h1 !== h2 || r1 !== r2 || z1 !== z2 ||
                pc1 !== pc3 || h1 !== h3 || r1 !== r3 || z1 !== z3 ||
                pc1 !== pc4 || h1 !== h4 || r1 !== r4 || z1 !== z4 ||
                pc1 !== pc5 || h1 !== h5 || r1 !== r5 || z1 !== z5)
                $fatal(1, "indirect CPU fused-layout mismatch at cycle %0d", cycles);
        end

        if (!h0 || !h1 || !h2 || !h3 || !h4 || !h5)
            $fatal(1, "indirect CPU program failed to halt");
        if (pc0 !== 8'd16 || pc1 !== pc0 || pc5 !== pc0)
            $fatal(1, "indirect CPU final PC incorrect: %0d/%0d", pc0, pc1);
        if (r0[31:16] !== 16'h0090 ||
            r0[47:32] !== 16'h00A5 ||
            r0[63:48] !== 16'h00C3 ||
            r0[79:64] !== 16'h005A ||
            r0[95:80] !== 16'h003C ||
            r0[111:96] !== 16'h00C3 ||
            r0[127:112] !== 16'h0092)
            $fatal(1, "LOADR/STORER register results incorrect: %h", r0);
        if (r0 !== r1 || r0 !== r2 || r0 !== r3 || r0 !== r4 || r0 !== r5)
            $fatal(1, "baseline and fused indirect register results differ");
        if (z0 !== 1'b0)
            $fatal(1, "final LOADR should clear zero flag for nonzero data");
        if (z0 !== z1 || z0 !== z2 || z0 !== z3 || z0 !== z4 || z0 !== z5)
            $fatal(1, "baseline and fused indirect zero flags differ");
        if (cpu_baseline.memory.mem[8'h90] !== 16'h005A ||
            cpu_baseline.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_baseline.memory.mem[8'h92] !== 16'h003C ||
            cpu_baseline.memory.mem[8'h00] !== 16'h00C3)
            $fatal(1, "STORER did not write through R0/R1/R7 register-held addresses");
        if (cpu_fused_native.memory.mem[8'h90] !== 16'h005A ||
            cpu_fused_native.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_fused_native.memory.mem[8'h92] !== 16'h003C ||
            cpu_fused_native.memory.mem[8'h00] !== 16'h00C3 ||
            cpu_fused_plane.memory.mem[8'h90] !== 16'h005A ||
            cpu_fused_plane.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_fused_plane.memory.mem[8'h92] !== 16'h003C ||
            cpu_fused_plane.memory.mem[8'h00] !== 16'h00C3 ||
            cpu_fused_hybrid.memory.mem[8'h90] !== 16'h005A ||
            cpu_fused_hybrid.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_fused_hybrid.memory.mem[8'h92] !== 16'h003C ||
            cpu_fused_hybrid.memory.mem[8'h00] !== 16'h00C3 ||
            cpu_fused_hybrid_plane.memory.mem[8'h90] !== 16'h005A ||
            cpu_fused_hybrid_plane.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_fused_hybrid_plane.memory.mem[8'h92] !== 16'h003C ||
            cpu_fused_hybrid_plane.memory.mem[8'h00] !== 16'h00C3 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h90] !== 16'h005A ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h91] !== 16'h00A5 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h92] !== 16'h003C ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h00] !== 16'h00C3)
            $fatal(1, "fused CPU variants did not retain indirect stores");
        for (i = 0; i < 256; i = i + 1) begin
            if (cpu_baseline.memory.mem[i] !== cpu_fused_native.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_onehot_rf.memory.mem[i])
                $fatal(1, "baseline/fused indirect memory mismatch at %02x", i);
        end
        if (fused_cycles >= baseline_cycles)
            $fatal(1, "fused indirect program did not reduce cycles: %0d -> %0d",
                baseline_cycles, fused_cycles);

        $display("PASS: LOADR/STORER indirect addressing; memory_wait=%0d baseline=%0d fused=%0d cycles",
            MEMORY_WAIT_CYCLES, baseline_cycles, fused_cycles);
        $finish;
    end
endmodule
