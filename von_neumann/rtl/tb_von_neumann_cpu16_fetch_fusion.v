`timescale 1ns/1ps
module tb_von_neumann_cpu16_fetch_fusion;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc_base, pc_fused0, pc_fused1, pc_hybrid0, pc_hybrid1, pc_hybrid2;
    wire h_base, h_fused0, h_fused1, h_hybrid0, h_hybrid1, h_hybrid2;
    wire [127:0] r_base, r_fused0, r_fused1, r_hybrid0, r_hybrid1, r_hybrid2;
    wire z_base, z_fused0, z_fused1, z_hybrid0, z_hybrid1, z_hybrid2;

    integer global_cycles = 0;
    integer baseline_cycles = 0;
    integer fused_cycles = 0;
    integer i;

    // Reference controller: two-phase fetch then execute.
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0)
    ) cpu_baseline (
        .clk(clk), .reset(reset), .debug_pc(pc_base), .debug_halted(h_base),
        .debug_registers(r_base), .debug_zero_flag(z_base)
    );

    // Fused-fetch controllers: conventional and MatrixFlow register files,
    // each crossed with native and hybrid ALU implementations.
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(1)
    ) cpu_fused_native (
        .clk(clk), .reset(reset), .debug_pc(pc_fused0), .debug_halted(h_fused0),
        .debug_registers(r_fused0), .debug_zero_flag(z_fused0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(0), .PIPELINED_FETCH(1)
    ) cpu_fused_plane (
        .clk(clk), .reset(reset), .debug_pc(pc_fused1), .debug_halted(h_fused1),
        .debug_registers(r_fused1), .debug_zero_flag(z_fused1)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1)
    ) cpu_fused_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc_hybrid0), .debug_halted(h_hybrid0),
        .debug_registers(r_hybrid0), .debug_zero_flag(z_hybrid0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1)
    ) cpu_fused_hybrid_plane (
        .clk(clk), .reset(reset), .debug_pc(pc_hybrid1), .debug_halted(h_hybrid1),
        .debug_registers(r_hybrid1), .debug_zero_flag(z_hybrid1)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1)
    ) cpu_fused_hybrid_onehot_rf (
        .clk(clk), .reset(reset), .debug_pc(pc_hybrid2), .debug_halted(h_hybrid2),
        .debug_registers(r_hybrid2), .debug_zero_flag(z_hybrid2)
    );

    task initialize_program;
        begin
            for (i = 0; i < 256; i = i + 1) begin
                cpu_baseline.memory.mem[i] = 16'h0000;
                cpu_fused_native.memory.mem[i] = 16'h0000;
                cpu_fused_plane.memory.mem[i] = 16'h0000;
                cpu_fused_hybrid.memory.mem[i] = 16'h0000;
                cpu_fused_hybrid_plane.memory.mem[i] = 16'h0000;
                cpu_fused_hybrid_onehot_rf.memory.mem[i] = 16'h0000;
            end

            // LDI R1,25; LDI R2,17; ADD R3,R1,R2; STORE R3,[80];
            // LOAD R4,[80]; XOR R5,R4,R2; AND R6,R1,R2; STORE R6,[81];
            // OR R7,R1,R2; STORE R7,[82]; XOR R7,R4,R4; JZ 13;
            // skipped LDI R7,EE; HALT.
            cpu_baseline.memory.mem[0]  = 16'h1225;
            cpu_baseline.memory.mem[1]  = 16'h1417;
            cpu_baseline.memory.mem[2]  = 16'h2650;
            cpu_baseline.memory.mem[3]  = 16'h7680;
            cpu_baseline.memory.mem[4]  = 16'h6880;
            cpu_baseline.memory.mem[5]  = 16'h3B10;
            cpu_baseline.memory.mem[6]  = 16'h4C50;
            cpu_baseline.memory.mem[7]  = 16'h7C81;
            cpu_baseline.memory.mem[8]  = 16'h5E50;
            cpu_baseline.memory.mem[9]  = 16'h7E82;
            cpu_baseline.memory.mem[10] = 16'h3F20;
            cpu_baseline.memory.mem[11] = 16'h900D;
            cpu_baseline.memory.mem[12] = 16'h1EEE;
            cpu_baseline.memory.mem[13] = 16'hF000;

            for (i = 0; i <= 13; i = i + 1) begin
                cpu_fused_native.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_onehot_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
            end
        end
    endtask

    task check_final_state;
        begin
            if (pc_base !== 8'd13 || pc_fused0 !== 8'd13 ||
                pc_fused1 !== 8'd13 || pc_hybrid0 !== 8'd13 ||
                pc_hybrid1 !== 8'd13 || pc_hybrid2 !== 8'd13)
                $fatal(1, "fetch-fusion PC mismatch: %0d/%0d/%0d/%0d/%0d",
                    pc_base,pc_fused0,pc_fused1,pc_hybrid0,pc_hybrid1);

            if (r_base !== r_fused0 || r_base !== r_fused1 ||
                r_base !== r_hybrid0 || r_base !== r_hybrid1 || r_base !== r_hybrid2)
                $fatal(1, "baseline and fused CPU register states differ");

            if (z_base !== z_fused0 || z_base !== z_fused1 ||
                z_base !== z_hybrid0 || z_base !== z_hybrid1 || z_base !== z_hybrid2)
                $fatal(1, "baseline and fused CPU zero flags differ");

            if (r_base[31:16] !== 16'h0025 ||
                r_base[47:32] !== 16'h0017 ||
                r_base[63:48] !== 16'h003C ||
                r_base[79:64] !== 16'h003C ||
                r_base[95:80] !== 16'h002B ||
                r_base[111:96] !== 16'h0005 ||
                r_base[127:112] !== 16'h0000)
                $fatal(1, "CPU architectural results incorrect: %h", r_base);

            if (cpu_baseline.memory.mem[8'h80] !== 16'h003C ||
                cpu_fused_native.memory.mem[8'h80] !== 16'h003C ||
                cpu_fused_plane.memory.mem[8'h80] !== 16'h003C ||
                cpu_fused_hybrid.memory.mem[8'h80] !== 16'h003C ||
                cpu_fused_hybrid_plane.memory.mem[8'h80] !== 16'h003C ||
                cpu_fused_hybrid_onehot_rf.memory.mem[8'h80] !== 16'h003C)
                $fatal(1, "ADD/STORE result differs across CPU implementations");

            if (cpu_baseline.memory.mem[8'h81] !== 16'h0005 ||
                cpu_fused_native.memory.mem[8'h81] !== 16'h0005 ||
                cpu_fused_plane.memory.mem[8'h81] !== 16'h0005 ||
                cpu_fused_hybrid.memory.mem[8'h81] !== 16'h0005 ||
                cpu_fused_hybrid_plane.memory.mem[8'h81] !== 16'h0005 ||
                cpu_fused_hybrid_onehot_rf.memory.mem[8'h81] !== 16'h0005)
                $fatal(1, "AND/STORE result differs across CPU implementations");

            if (cpu_baseline.memory.mem[8'h82] !== 16'h0037 ||
                cpu_fused_native.memory.mem[8'h82] !== 16'h0037 ||
                cpu_fused_plane.memory.mem[8'h82] !== 16'h0037 ||
                cpu_fused_hybrid.memory.mem[8'h82] !== 16'h0037 ||
                cpu_fused_hybrid_plane.memory.mem[8'h82] !== 16'h0037 ||
                cpu_fused_hybrid_onehot_rf.memory.mem[8'h82] !== 16'h0037)
                $fatal(1, "OR/STORE result differs across CPU implementations");

            if (!h_base || !h_fused0 || !h_fused1 || !h_hybrid0 || !h_hybrid1 || !h_hybrid2)
                $fatal(1, "one or more CPU configurations did not halt");
        end
    endtask

    initial begin
        initialize_program();
        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!h_base || !h_fused0 || !h_fused1 ||
                !h_hybrid0 || !h_hybrid1 || !h_hybrid2) && global_cycles < 100) begin
            if (!h_base) baseline_cycles = baseline_cycles + 1;
            if (!h_fused0 || !h_fused1 || !h_hybrid0 || !h_hybrid1 || !h_hybrid2)
                fused_cycles = fused_cycles + 1;

            @(posedge clk);
            #1;
            global_cycles = global_cycles + 1;

            // All fused cores have identical control timing; compare every
            // architectural state element cycle-by-cycle across RF/ALU layouts.
            if (pc_fused0 !== pc_fused1 || h_fused0 !== h_fused1 ||
                r_fused0 !== r_fused1 || z_fused0 !== z_fused1 ||
                pc_fused0 !== pc_hybrid0 || h_fused0 !== h_hybrid0 ||
                r_fused0 !== r_hybrid0 || z_fused0 !== z_hybrid0 ||
                pc_fused0 !== pc_hybrid1 || h_fused0 !== h_hybrid1 ||
                r_fused0 !== r_hybrid1 || z_fused0 !== z_hybrid1 ||
                pc_fused0 !== pc_hybrid2 || h_fused0 !== h_hybrid2 ||
                r_fused0 !== r_hybrid2 || z_fused0 !== z_hybrid2)
                $fatal(1, "fused CPU layout mismatch at global cycle %0d",global_cycles);
        end

        if (!h_base || !h_fused0 || !h_fused1 ||
            !h_hybrid0 || !h_hybrid1 || !h_hybrid2)
            $fatal(1, "CPU timeout: baseline=%b fused=%b/%b/%b/%b/%b",
                h_base,h_fused0,h_fused1,h_hybrid0,h_hybrid1,h_hybrid2);

        check_final_state();

        if (fused_cycles >= baseline_cycles)
            $fatal(1, "fetch fusion did not reduce cycles: baseline=%0d fused=%0d",
                baseline_cycles,fused_cycles);

        $display("PASS: single-port execute/fetch fusion preserves CPU state; baseline=%0d cycles fused=%0d cycles",
            baseline_cycles,fused_cycles);
        $finish;
    end
endmodule
