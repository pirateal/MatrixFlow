`timescale 1ns/1ps

// One workload case runs a baseline CPU and four fused-fetch variants.
// WORKLOAD=0: ALU-heavy; 1: taken-branch-heavy; 2: LOAD/STORE-heavy; 3: mixed taken/not-taken branches.
module von_neumann_cpu16_fusion_workload_case #(
    parameter WORKLOAD = 0,
    parameter MEMORY_WAIT_CYCLES = 0
) (
    input wire clk,
    output reg done,
    output reg [31:0] baseline_cycles,
    output reg [31:0] fused_cycles
);
    reg reset = 1'b1;
    wire [7:0] pc_base, pc_f0, pc_f1, pc_h0, pc_h1;
    wire h_base, h_f0, h_f1, h_h0, h_h1;
    wire [127:0] r_base, r_f0, r_f1, r_h0, r_h1;
    wire z_base, z_f0, z_f1, z_h0, z_h1;
    integer global_cycles = 0;
    integer i;

    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_baseline (
        .clk(clk), .reset(reset), .debug_pc(pc_base), .debug_halted(h_base),
        .debug_registers(r_base), .debug_zero_flag(z_base)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(1), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_native_rf (
        .clk(clk), .reset(reset), .debug_pc(pc_f0), .debug_halted(h_f0),
        .debug_registers(r_f0), .debug_zero_flag(z_f0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(0), .PIPELINED_FETCH(1), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_plane_rf (
        .clk(clk), .reset(reset), .debug_pc(pc_f1), .debug_halted(h_f1),
        .debug_registers(r_f1), .debug_zero_flag(z_f1)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_alu (
        .clk(clk), .reset(reset), .debug_pc(pc_h0), .debug_halted(h_h0),
        .debug_registers(r_h0), .debug_zero_flag(z_h0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_plane (
        .clk(clk), .reset(reset), .debug_pc(pc_h1), .debug_halted(h_h1),
        .debug_registers(r_h1), .debug_zero_flag(z_h1)
    );

    task copy_reference_image;
        begin
            for (i = 0; i < 256; i = i + 1) begin
                cpu_fused_native_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_plane_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_alu.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
            end
        end
    endtask

    task initialize_image;
        begin
            for (i = 0; i < 256; i = i + 1)
                cpu_baseline.memory.mem[i] = 16'h0000;

            case (WORKLOAD)
                0: begin
                    // ALU-heavy: two setup instructions, ten register-only
                    // operations, then HALT.
                    cpu_baseline.memory.mem[0]  = 16'h123C; // LDI R1,3C
                    cpu_baseline.memory.mem[1]  = 16'h1417; // LDI R2,17
                    cpu_baseline.memory.mem[2]  = 16'h2650; // ADD R3,R1,R2
                    cpu_baseline.memory.mem[3]  = 16'h38D0; // XOR R4,R3,R2
                    cpu_baseline.memory.mem[4]  = 16'h4AC8; // AND R5,R3,R1
                    cpu_baseline.memory.mem[5]  = 16'h5D28; // OR R6,R4,R5
                    cpu_baseline.memory.mem[6]  = 16'h2F90; // ADD R7,R6,R2
                    cpu_baseline.memory.mem[7]  = 16'h37E0; // XOR R3,R7,R4
                    cpu_baseline.memory.mem[8]  = 16'h48F0; // AND R4,R3,R6
                    cpu_baseline.memory.mem[9]  = 16'h5B08; // OR R5,R4,R1
                    cpu_baseline.memory.mem[10] = 16'h2D48; // ADD R6,R5,R1
                    cpu_baseline.memory.mem[11] = 16'h3F90; // XOR R7,R6,R2
                    cpu_baseline.memory.mem[12] = 16'hF000; // HALT
                end
                1: begin
                    // Branch-heavy: taken JZ/JMP instructions skip every
                    // alternate LDI and repeatedly exercise target fetches.
                    cpu_baseline.memory.mem[0]  = 16'h9002; // JZ 2
                    cpu_baseline.memory.mem[1]  = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[2]  = 16'h8004; // JMP 4
                    cpu_baseline.memory.mem[3]  = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[4]  = 16'h9006; // JZ 6
                    cpu_baseline.memory.mem[5]  = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[6]  = 16'h8008; // JMP 8
                    cpu_baseline.memory.mem[7]  = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[8]  = 16'h900A; // JZ 10
                    cpu_baseline.memory.mem[9]  = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[10] = 16'h800C; // JMP 12
                    cpu_baseline.memory.mem[11] = 16'h1EEE; // skipped
                    cpu_baseline.memory.mem[12] = 16'hF000; // HALT
                end
                2: begin
                    // Memory-heavy: four STORE and four LOAD operations are
                    // interleaved with two LDI instructions and HALT.
                    cpu_baseline.memory.mem[0]  = 16'h12AA; // LDI R1,AA
                    cpu_baseline.memory.mem[1]  = 16'h1455; // LDI R2,55
                    cpu_baseline.memory.mem[2]  = 16'h7280; // STORE R1,[80]
                    cpu_baseline.memory.mem[3]  = 16'h6680; // LOAD R3,[80]
                    cpu_baseline.memory.mem[4]  = 16'h7481; // STORE R2,[81]
                    cpu_baseline.memory.mem[5]  = 16'h6881; // LOAD R4,[81]
                    cpu_baseline.memory.mem[6]  = 16'h7682; // STORE R3,[82]
                    cpu_baseline.memory.mem[7]  = 16'h6A82; // LOAD R5,[82]
                    cpu_baseline.memory.mem[8]  = 16'h7883; // STORE R4,[83]
                    cpu_baseline.memory.mem[9]  = 16'h6C83; // LOAD R6,[83]
                    cpu_baseline.memory.mem[10] = 16'hF000; // HALT
                end
                3: begin
                    // Mixed branch behavior:
                    // JZ at PC=1 is NOT taken (R1 is nonzero).
                    // XOR sets zero_flag, so JZ at PC=4 IS taken to PC=6.
                    cpu_baseline.memory.mem[0] = 16'h1201; // LDI R1,01
                    cpu_baseline.memory.mem[1] = 16'h9003; // JZ 3 (not taken)
                    cpu_baseline.memory.mem[2] = 16'h1402; // LDI R2,02
                    cpu_baseline.memory.mem[3] = 16'h3648; // XOR R3,R1,R1 -> zero
                    cpu_baseline.memory.mem[4] = 16'h9006; // JZ 6 (taken)
                    cpu_baseline.memory.mem[5] = 16'h18EE; // skipped LDI R4,EE
                    cpu_baseline.memory.mem[6] = 16'hF000; // HALT
                end
                default: $fatal(1, "Unsupported WORKLOAD=%0d", WORKLOAD);
            endcase

            copy_reference_image();
        end
    endtask

    function all_fused_halted;
        begin
            all_fused_halted = h_f0 && h_f1 && h_h0 && h_h1;
        end
    endfunction

    task check_final_equivalence;
        begin
            if (pc_base !== pc_f0 || pc_base !== pc_f1 ||
                pc_base !== pc_h0 || pc_base !== pc_h1)
                $fatal(1, "WORKLOAD %0d final PC differs", WORKLOAD);
            if (r_base !== r_f0 || r_base !== r_f1 ||
                r_base !== r_h0 || r_base !== r_h1)
                $fatal(1, "WORKLOAD %0d final registers differ", WORKLOAD);
            if (z_base !== z_f0 || z_base !== z_f1 ||
                z_base !== z_h0 || z_base !== z_h1)
                $fatal(1, "WORKLOAD %0d final zero flags differ", WORKLOAD);
            if (WORKLOAD == 3) begin
                if (pc_base !== 8'd6 || r_base[31:16] !== 16'h0001 ||
                    r_base[47:32] !== 16'h0002 || r_base[63:48] !== 16'h0000 ||
                    r_base[79:64] !== 16'h0000 || z_base !== 1'b1)
                    $fatal(1, "mixed taken/not-taken branch architectural result incorrect");
            end
            for (i = 0; i < 256; i = i + 1) begin
                if (cpu_baseline.memory.mem[i] !== cpu_fused_native_rf.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_plane_rf.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_alu.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_plane.memory.mem[i])
                    $fatal(1, "WORKLOAD %0d memory mismatch at %02x",WORKLOAD,i);
            end
        end
    endtask

    initial begin
        done = 1'b0;
        baseline_cycles = 0;
        fused_cycles = 0;
        initialize_image();
        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!h_base || !all_fused_halted()) && global_cycles < 200) begin
            if (!h_base)
                baseline_cycles = baseline_cycles + 1;
            if (!all_fused_halted())
                fused_cycles = fused_cycles + 1;

            @(posedge clk);
            #1;
            global_cycles = global_cycles + 1;

            // All fused variants have identical controller timing. Check that
            // RF layout and ALU topology do not perturb architectural progress.
            if (pc_f0 !== pc_f1 || h_f0 !== h_f1 ||
                r_f0 !== r_f1 || z_f0 !== z_f1 ||
                pc_f0 !== pc_h0 || h_f0 !== h_h0 ||
                r_f0 !== r_h0 || z_f0 !== z_h0 ||
                pc_f0 !== pc_h1 || h_f0 !== h_h1 ||
                r_f0 !== r_h1 || z_f0 !== z_h1)
                $fatal(1, "WORKLOAD %0d fused CPU variants diverged at cycle %0d",
                    WORKLOAD,global_cycles);
        end

        if (!h_base || !all_fused_halted())
            $fatal(1, "WORKLOAD %0d timeout: baseline=%b fused=%b",
                WORKLOAD,h_base,all_fused_halted());

        check_final_equivalence();

        if (fused_cycles >= baseline_cycles)
            $fatal(1, "WORKLOAD %0d fusion did not reduce cycles: base=%0d fused=%0d",
                WORKLOAD,baseline_cycles,fused_cycles);

        done = 1'b1;
        $display("PASS: workload=%0d baseline=%0d fused=%0d cycles saved=%0d",
            WORKLOAD,baseline_cycles,fused_cycles,baseline_cycles-fused_cycles);
    end
endmodule

module tb_von_neumann_cpu16_fusion_workload_sweep #(
    parameter MEMORY_WAIT_CYCLES = 0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    wire done_compute, done_branch, done_memory, done_mixed_branch;
    wire [31:0] compute_base, compute_fused;
    wire [31:0] branch_base, branch_fused;
    wire [31:0] memory_base, memory_fused;
    wire [31:0] mixed_branch_base, mixed_branch_fused;

    von_neumann_cpu16_fusion_workload_case #(.WORKLOAD(0), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)) compute_case (
        .clk(clk), .done(done_compute),
        .baseline_cycles(compute_base), .fused_cycles(compute_fused)
    );
    von_neumann_cpu16_fusion_workload_case #(.WORKLOAD(1), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)) branch_case (
        .clk(clk), .done(done_branch),
        .baseline_cycles(branch_base), .fused_cycles(branch_fused)
    );
    von_neumann_cpu16_fusion_workload_case #(.WORKLOAD(2), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)) memory_case (
        .clk(clk), .done(done_memory),
        .baseline_cycles(memory_base), .fused_cycles(memory_fused)
    );
    von_neumann_cpu16_fusion_workload_case #(.WORKLOAD(3), .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)) mixed_branch_case (
        .clk(clk), .done(done_mixed_branch),
        .baseline_cycles(mixed_branch_base), .fused_cycles(mixed_branch_fused)
    );

    initial begin
        wait(done_compute && done_branch && done_memory && done_mixed_branch);
        $display("PASS: fetch-fusion workload sweep memory_wait=%0d; compute %0d->%0d, branch-taken %0d->%0d, memory %0d->%0d, branch-mixed %0d->%0d cycles",
            MEMORY_WAIT_CYCLES,
            compute_base,compute_fused,
            branch_base,branch_fused,
            memory_base,memory_fused,
            mixed_branch_base,mixed_branch_fused);
        $finish;
    end
endmodule
