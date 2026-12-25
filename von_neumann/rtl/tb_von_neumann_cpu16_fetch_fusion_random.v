`timescale 1ns/1ps

module tb_von_neumann_cpu16_fetch_fusion_random #(
    parameter MEMORY_WAIT_CYCLES = 0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc_base, pc_f0, pc_f1, pc_h0, pc_h1, pc_h2;
    wire h_base, h_f0, h_f1, h_h0, h_h1, h_h2;
    wire [127:0] r_base, r_f0, r_f1, r_h0, r_h1, r_h2;
    wire z_base, z_f0, z_f1, z_h0, z_h1, z_h2;

    integer base_cycles = 0;
    integer fused_cycles = 0;
    integer global_cycles = 0;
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
    reg [31:0] rng;
    reg [3:0] op;
    reg [2:0] rd, ra, rb;
    reg [7:0] data_address;

    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_baseline (
        .clk(clk), .reset(reset), .debug_pc(pc_base), .debug_halted(h_base),
        .debug_registers(r_base), .debug_zero_flag(z_base)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_native (
        .clk(clk), .reset(reset), .debug_pc(pc_f0), .debug_halted(h_f0),
        .debug_registers(r_f0), .debug_zero_flag(z_f0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_plane (
        .clk(clk), .reset(reset), .debug_pc(pc_f1), .debug_halted(h_f1),
        .debug_registers(r_f1), .debug_zero_flag(z_f1)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc_h0), .debug_halted(h_h0),
        .debug_registers(r_h0), .debug_zero_flag(z_h0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_plane (
        .clk(clk), .reset(reset), .debug_pc(pc_h1), .debug_halted(h_h1),
        .debug_registers(r_h1), .debug_zero_flag(z_h1)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) cpu_fused_hybrid_onehot_rf (
        .clk(clk), .reset(reset), .debug_pc(pc_h2), .debug_halted(h_h2),
        .debug_registers(r_h2), .debug_zero_flag(z_h2)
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

            rng = 32'h6D617472;
            // Initialize all seven writable registers with deterministic data.
            for (i = 1; i <= 7; i = i + 1) begin
                rng = rng ^ (rng << 13);
                rng = rng ^ (rng >> 17);
                rng = rng ^ (rng << 5);
                rd = i[2:0];
                cpu_baseline.memory.mem[i-1] =
                    {4'h1, rd, 1'b0, rng[7:0]};
            end

            // Eight deterministic groups. Each group contains one ALU op,
            // one LDI, one STORE and one matching LOAD. The first four ALU
            // instructions guarantee ADD/XOR/AND/OR; later opcodes vary.
            for (i = 0; i < 8; i = i + 1) begin
                rng = rng ^ (rng << 13);
                rng = rng ^ (rng >> 17);
                rng = rng ^ (rng << 5);
                rd = rng[2:0];
                if (rd == 3'd0) rd = 3'd1;
                ra = rng[5:3];
                rb = rng[8:6];
                if (i < 4)
                    op = 4'h2 + i[3:0];
                else
                    op = 4'h2 + rng[10:9];
                cpu_baseline.memory.mem[7 + i*4] =
                    {op, rd, ra, rb, 3'b000};

                rng = rng ^ (rng << 13);
                rng = rng ^ (rng >> 17);
                rng = rng ^ (rng << 5);
                rd = rng[2:0];
                if (rd == 3'd0) rd = 3'd1;
                cpu_baseline.memory.mem[8 + i*4] =
                    {4'h1, rd, 1'b0, rng[7:0]};

                data_address = 8'h80 + i;
                cpu_baseline.memory.mem[9 + i*4] =
                    {4'h7, rd, 1'b0, data_address};
                cpu_baseline.memory.mem[10 + i*4] =
                    {4'h6, rd, 1'b0, data_address};
            end
            cpu_baseline.memory.mem[39] = 16'hF000;

            for (i = 0; i <= 39; i = i + 1) begin
                cpu_fused_native.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_plane.memory.mem[i] = cpu_baseline.memory.mem[i];
                cpu_fused_hybrid_onehot_rf.memory.mem[i] = cpu_baseline.memory.mem[i];
            end
        end
    endtask

    function all_fused_halted;
        begin
            all_fused_halted = h_f0 && h_f1 && h_h0 && h_h1 && h_h2;
        end
    endfunction

    task check_final_state;
        begin
            if (pc_base !== 8'd39 ||
                pc_base !== pc_f0 || pc_base !== pc_f1 ||
                pc_base !== pc_h0 || pc_base !== pc_h1 || pc_base !== pc_h2)
                $fatal(1, "random program final PC mismatch: %0d", pc_base);
            if (r_base !== r_f0 || r_base !== r_f1 ||
                r_base !== r_h0 || r_base !== r_h1 || r_base !== r_h2)
                $fatal(1, "random program register state differs");
            if (z_base !== z_f0 || z_base !== z_f1 ||
                z_base !== z_h0 || z_base !== z_h1 || z_base !== z_h2)
                $fatal(1, "random program zero flag differs");
            for (i = 0; i < 256; i = i + 1) begin
                if (cpu_baseline.memory.mem[i] !== cpu_fused_native.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_plane.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_hybrid.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_plane.memory.mem[i] ||
                    cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_onehot_rf.memory.mem[i])
                    $fatal(1, "random program memory differs at %02x", i);
            end
        end
    endtask

    initial begin
        initialize_program();
        repeat (2) @(negedge clk);
        reset = 1'b0;

        while ((!h_base || !all_fused_halted()) && global_cycles < 1000) begin
            if (!h_base) base_cycles = base_cycles + 1;
            if (!all_fused_halted()) fused_cycles = fused_cycles + 1;

            @(posedge clk);
            #1;
            global_cycles = global_cycles + 1;

            if (pc_f0 !== pc_f1 || h_f0 !== h_f1 ||
                r_f0 !== r_f1 || z_f0 !== z_f1 ||
                pc_f0 !== pc_h0 || h_f0 !== h_h0 ||
                r_f0 !== r_h0 || z_f0 !== z_h0 ||
                pc_f0 !== pc_h1 || h_f0 !== h_h1 ||
                r_f0 !== r_h1 || z_f0 !== z_h1 ||
                pc_f0 !== pc_h2 || h_f0 !== h_h2 ||
                r_f0 !== r_h2 || z_f0 !== z_h2)
                $fatal(1, "fused random-program variants diverged at cycle %0d",
                    global_cycles);
        end

        if (!h_base || !all_fused_halted())
            $fatal(1, "random program timeout; baseline=%b fused=%b",
                h_base, all_fused_halted());

        check_final_state();
        if (fused_cycles >= base_cycles)
            $fatal(1, "random program did not benefit from fusion: %0d -> %0d",
                base_cycles, fused_cycles);

        $display("PASS: deterministic 40-instruction mixed program; memory_wait=%0d baseline=%0d fused=%0d cycles",
            MEMORY_WAIT_CYCLES, base_cycles, fused_cycles);
        $finish;
    end
endmodule
