`timescale 1ns/1ps
module tb_von_neumann_cpu16;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    wire [7:0] pc0, pc1, pc2, pc3, pc4, pc5, pc6, pc7, pc8, pc9, pc10, pc11;
    wire h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11;
    wire [127:0] r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;
    wire z0, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11;
    integer cycles = 0;
    integer i;

    von_neumann_cpu16 #(.RF_LAYOUT(0), .ALU_LAYOUT(0)) cpu_reference (
        .clk(clk), .reset(reset), .debug_pc(pc0), .debug_halted(h0),
        .debug_registers(r0), .debug_zero_flag(z0)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1), .ALU_LAYOUT(0)) cpu_plane_rf (
        .clk(clk), .reset(reset), .debug_pc(pc1), .debug_halted(h1),
        .debug_registers(r1), .debug_zero_flag(z1)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(0), .ALU_LAYOUT(1)) cpu_lattice_alu (
        .clk(clk), .reset(reset), .debug_pc(pc2), .debug_halted(h2),
        .debug_registers(r2), .debug_zero_flag(z2)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1), .ALU_LAYOUT(1)) cpu_combined (
        .clk(clk), .reset(reset), .debug_pc(pc3), .debug_halted(h3),
        .debug_registers(r3), .debug_zero_flag(z3)
    );

    von_neumann_cpu16 #(.RF_LAYOUT(0), .ALU_LAYOUT(2)) cpu_prefix_alu (
        .clk(clk), .reset(reset), .debug_pc(pc4), .debug_halted(h4),
        .debug_registers(r4), .debug_zero_flag(z4)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1), .ALU_LAYOUT(2)) cpu_plane_prefix (
        .clk(clk), .reset(reset), .debug_pc(pc5), .debug_halted(h5),
        .debug_registers(r5), .debug_zero_flag(z5)
    );

    von_neumann_cpu16 #(.RF_LAYOUT(0), .ALU_LAYOUT(3)) cpu_brent_kung (
        .clk(clk), .reset(reset), .debug_pc(pc6), .debug_halted(h6),
        .debug_registers(r6), .debug_zero_flag(z6)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1), .ALU_LAYOUT(3)) cpu_plane_brent_kung (
        .clk(clk), .reset(reset), .debug_pc(pc7), .debug_halted(h7),
        .debug_registers(r7), .debug_zero_flag(z7)
    );

    // Layout 4 is the integrated hybrid direct-local/parallel-group-prefix ALU.
    von_neumann_cpu16 #(.RF_LAYOUT(0), .ALU_LAYOUT(4)) cpu_hybrid_alu (
        .clk(clk), .reset(reset), .debug_pc(pc8), .debug_halted(h8),
        .debug_registers(r8), .debug_zero_flag(z8)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1), .ALU_LAYOUT(4)) cpu_plane_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc9), .debug_halted(h9),
        .debug_registers(r9), .debug_zero_flag(z9)
    );

    // RF_LAYOUT=2 uses MatrixFlow bit planes with one-hot masked-OR reads.
    von_neumann_cpu16 #(.RF_LAYOUT(2), .ALU_LAYOUT(4)) cpu_onehot_plane_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc10), .debug_halted(h10),
        .debug_registers(r10), .debug_zero_flag(z10)
    );

    // New word-major one-hot RF plus fused-fetch controller: integrated best-delay candidate.
    von_neumann_cpu16 #(.RF_LAYOUT(3), .ALU_LAYOUT(4), .PIPELINED_FETCH(1)) cpu_wordhot_fused (
        .clk(clk), .reset(reset), .debug_pc(pc11), .debug_halted(h11),
        .debug_registers(r11), .debug_zero_flag(z11)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            cpu_reference.memory.mem[i] = 16'h0000;
            cpu_plane_rf.memory.mem[i] = 16'h0000;
            cpu_lattice_alu.memory.mem[i] = 16'h0000;
            cpu_combined.memory.mem[i] = 16'h0000;
            cpu_prefix_alu.memory.mem[i] = 16'h0000;
            cpu_plane_prefix.memory.mem[i] = 16'h0000;
            cpu_brent_kung.memory.mem[i] = 16'h0000;
            cpu_plane_brent_kung.memory.mem[i] = 16'h0000;
            cpu_hybrid_alu.memory.mem[i] = 16'h0000;
            cpu_plane_hybrid.memory.mem[i] = 16'h0000;
            cpu_onehot_plane_hybrid.memory.mem[i] = 16'h0000;
            cpu_wordhot_fused.memory.mem[i] = 16'h0000;
        end
        // LDI R1,25; LDI R2,17; ADD R3,R1,R2; STORE R3,[80];
        // LOAD R4,[80]; XOR R5,R4,R2; AND R6,R1,R2; STORE R6,[81];
        // OR R7,R1,R2; STORE R7,[82]; XOR R7,R4,R4; JZ 13;
        // skipped LDI R7,EE; HALT.
        cpu_reference.memory.mem[0]  = 16'h1225;
        cpu_reference.memory.mem[1]  = 16'h1417;
        cpu_reference.memory.mem[2]  = 16'h2650;
        cpu_reference.memory.mem[3]  = 16'h7680;
        cpu_reference.memory.mem[4]  = 16'h6880;
        cpu_reference.memory.mem[5]  = 16'h3B10;
        cpu_reference.memory.mem[6]  = 16'h4C50;
        cpu_reference.memory.mem[7]  = 16'h7C81;
        cpu_reference.memory.mem[8]  = 16'h5E50;
        cpu_reference.memory.mem[9]  = 16'h7E82;
        cpu_reference.memory.mem[10] = 16'h3F20;
        cpu_reference.memory.mem[11] = 16'h900D;
        cpu_reference.memory.mem[12] = 16'h1EEE;
        cpu_reference.memory.mem[13] = 16'hF000;
        for (i = 0; i <= 13; i = i + 1) begin
            cpu_plane_rf.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_lattice_alu.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_combined.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_prefix_alu.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_plane_prefix.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_brent_kung.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_plane_brent_kung.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_hybrid_alu.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_plane_hybrid.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_onehot_plane_hybrid.memory.mem[i] = cpu_reference.memory.mem[i];
            cpu_wordhot_fused.memory.mem[i] = cpu_reference.memory.mem[i];
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;
        while ((!h0 || !h1 || !h2 || !h3 || !h4 || !h5 || !h6 || !h7 || !h8 || !h9 || !h10 || !h11) && cycles < 100) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
            if (pc0 !== pc1 || h0 !== h1 || r0 !== r1 || z0 !== z1 ||
                pc0 !== pc2 || h0 !== h2 || r0 !== r2 || z0 !== z2 ||
                pc0 !== pc3 || h0 !== h3 || r0 !== r3 || z0 !== z3 ||
                pc0 !== pc4 || h0 !== h4 || r0 !== r4 || z0 !== z4 ||
                pc0 !== pc5 || h0 !== h5 || r0 !== r5 || z0 !== z5 ||
                pc0 !== pc6 || h0 !== h6 || r0 !== r6 || z0 !== z6 ||
                pc0 !== pc7 || h0 !== h7 || r0 !== r7 || z0 !== z7 ||
                pc0 !== pc8 || h0 !== h8 || r0 !== r8 || z0 !== z8 ||
                pc0 !== pc9 || h0 !== h9 || r0 !== r9 || z0 !== z9 ||
                pc0 !== pc10 || h0 !== h10 || r0 !== r10 || z0 !== z10)
                $fatal(1, "non-fused CPU layout mismatch at cycle %0d", cycles);
        end
        if (!h0 || !h1 || !h2 || !h3 || !h4 || !h5 || !h6 || !h7 || !h8 || !h9 || !h10 || !h11) $fatal(1, "CPU configurations failed to halt");
        // Fused fetch intentionally changes cycle timing. Compare its
        // architectural state only after both implementations have halted.
        if (pc0 !== pc11 || h0 !== h11 || r0 !== r11 || z0 !== z11)
            $fatal(1, "fused word-hot CPU architectural state differs at halt");
        if (pc0 !== 8'd13) $fatal(1, "unexpected halt PC %0d", pc0);
        if (r0[31:16] !== 16'h0025) $fatal(1, "R1 incorrect: %h", r0[31:16]);
        if (r0[47:32] !== 16'h0017) $fatal(1, "R2 incorrect: %h", r0[47:32]);
        if (r0[63:48] !== 16'h003C) $fatal(1, "R3 incorrect: %h", r0[63:48]);
        if (r0[79:64] !== 16'h003C) $fatal(1, "R4 LOAD incorrect: %h", r0[79:64]);
        if (r0[95:80] !== 16'h002B) $fatal(1, "R5 XOR incorrect: %h", r0[95:80]);
        if (r0[111:96] !== 16'h0005) $fatal(1, "R6 AND result incorrect: %h", r0[111:96]);
        if (r0[127:112] !== 16'h0000) $fatal(1, "taken JZ failed to leave R7 cleared");
        if (cpu_reference.memory.mem[8'h80] !== 16'h003C ||
            cpu_plane_rf.memory.mem[8'h80] !== 16'h003C ||
            cpu_lattice_alu.memory.mem[8'h80] !== 16'h003C ||
            cpu_combined.memory.mem[8'h80] !== 16'h003C ||
            cpu_prefix_alu.memory.mem[8'h80] !== 16'h003C ||
            cpu_plane_prefix.memory.mem[8'h80] !== 16'h003C ||
            cpu_brent_kung.memory.mem[8'h80] !== 16'h003C ||
            cpu_plane_brent_kung.memory.mem[8'h80] !== 16'h003C ||
            cpu_hybrid_alu.memory.mem[8'h80] !== 16'h003C ||
            cpu_plane_hybrid.memory.mem[8'h80] !== 16'h003C ||
            cpu_onehot_plane_hybrid.memory.mem[8'h80] !== 16'h003C)
            $fatal(1, "shared data memory did not retain ADD/STORE result");
        if (cpu_wordhot_fused.memory.mem[8'h80] !== 16'h003C)
            $fatal(1, "word-hot fused CPU did not retain ADD/STORE result");
        if (cpu_reference.memory.mem[8'h81] !== 16'h0005 ||
            cpu_plane_rf.memory.mem[8'h81] !== 16'h0005 ||
            cpu_lattice_alu.memory.mem[8'h81] !== 16'h0005 ||
            cpu_combined.memory.mem[8'h81] !== 16'h0005 ||
            cpu_prefix_alu.memory.mem[8'h81] !== 16'h0005 ||
            cpu_plane_prefix.memory.mem[8'h81] !== 16'h0005 ||
            cpu_brent_kung.memory.mem[8'h81] !== 16'h0005 ||
            cpu_plane_brent_kung.memory.mem[8'h81] !== 16'h0005 ||
            cpu_hybrid_alu.memory.mem[8'h81] !== 16'h0005 ||
            cpu_plane_hybrid.memory.mem[8'h81] !== 16'h0005 ||
            cpu_onehot_plane_hybrid.memory.mem[8'h81] !== 16'h0005)
            $fatal(1, "shared data memory did not retain AND/STORE result");
        if (cpu_wordhot_fused.memory.mem[8'h81] !== 16'h0005)
            $fatal(1, "word-hot fused CPU did not retain AND/STORE result");
        if (cpu_reference.memory.mem[8'h82] !== 16'h0037 ||
            cpu_plane_rf.memory.mem[8'h82] !== 16'h0037 ||
            cpu_lattice_alu.memory.mem[8'h82] !== 16'h0037 ||
            cpu_combined.memory.mem[8'h82] !== 16'h0037 ||
            cpu_prefix_alu.memory.mem[8'h82] !== 16'h0037 ||
            cpu_plane_prefix.memory.mem[8'h82] !== 16'h0037 ||
            cpu_brent_kung.memory.mem[8'h82] !== 16'h0037 ||
            cpu_plane_brent_kung.memory.mem[8'h82] !== 16'h0037 ||
            cpu_hybrid_alu.memory.mem[8'h82] !== 16'h0037 ||
            cpu_plane_hybrid.memory.mem[8'h82] !== 16'h0037 ||
            cpu_onehot_plane_hybrid.memory.mem[8'h82] !== 16'h0037)
            $fatal(1, "shared data memory did not retain OR/STORE result");
        if (cpu_wordhot_fused.memory.mem[8'h82] !== 16'h0037)
            $fatal(1, "word-hot fused CPU did not retain OR/STORE result");
        if (z0 !== 1'b1) $fatal(1, "zero flag should remain set after XOR R4,R4");
        $display("PASS: twelve CPU configurations execute ADD/XOR/AND/OR, LOAD/STORE and branch program in %0d cycles", cycles);
        $finish;
    end
endmodule
