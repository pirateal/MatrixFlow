`timescale 1ns/1ps

module tb_von_neumann_cpu16_call_return #(
    parameter MEMORY_WAIT_CYCLES = 0
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc0, pc1, pc2, pc3, pc4, pc5;
    wire h0, h1, h2, h3, h4, h5;
    wire [127:0] r0, r1, r2, r3, r4, r5;
    wire z0, z1, z2, z3, z4, z5;
    wire [7:0] sp0, sp1, sp2, sp3, sp4, sp5;
    integer cycles = 0;
    integer baseline_cycles = 0;
    integer fused_cycles = 0;
    integer i;
    reg stack_request_waiting = 1'b0;
    reg [7:0] held_stack_pointer = 8'h00;
    reg [7:0] held_stack_address = 8'h00;
    reg [15:0] held_stack_payload = 16'h0000;
    reg held_stack_write = 1'b0;

    // Sample the baseline CPU's shared-memory stack transaction at each edge.
    // Its pointer, address, direction and payload must remain stable until the
    // arbiter accepts CALL/RET, including the acceptance edge itself.
    always @(posedge clk) begin
        if (reset) begin
            stack_request_waiting <= 1'b0;
        end else begin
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
            if (stack_request_waiting) begin
                if (cpu_baseline.debug_stack_pointer !== held_stack_pointer ||
                    cpu_baseline.data_address !== held_stack_address ||
                    cpu_baseline.data_write_data !== held_stack_payload ||
                    cpu_baseline.data_write_enable !== held_stack_write)
                    $fatal(1, "CALL/RET stack request changed while waiting for memory");
            end
            if (cpu_baseline.data_valid && !cpu_baseline.data_ready &&
                ((cpu_baseline.instruction[15:12] == 4'hC) ||
                 (cpu_baseline.instruction[15:12] == 4'hD))) begin
                if (!stack_request_waiting) begin
                    held_stack_pointer <= cpu_baseline.debug_stack_pointer;
                    held_stack_address <= cpu_baseline.data_address;
                    held_stack_payload <= cpu_baseline.data_write_data;
                    held_stack_write <= cpu_baseline.data_write_enable;
                end
                stack_request_waiting <= 1'b1;
            end else begin
                stack_request_waiting <= 1'b0;
            end
        end
    end

    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_baseline (
        .clk(clk), .reset(reset), .debug_pc(pc0), .debug_halted(h0),
        .debug_registers(r0), .debug_zero_flag(z0), .debug_stack_pointer(sp0)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_fused_native (
        .clk(clk), .reset(reset), .debug_pc(pc1), .debug_halted(h1),
        .debug_registers(r1), .debug_zero_flag(z1), .debug_stack_pointer(sp1)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(0), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_fused_plane (
        .clk(clk), .reset(reset), .debug_pc(pc2), .debug_halted(h2),
        .debug_registers(r2), .debug_zero_flag(z2), .debug_stack_pointer(sp2)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(0), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .ARBITER_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_fused_hybrid (
        .clk(clk), .reset(reset), .debug_pc(pc3), .debug_halted(h3),
        .debug_registers(r3), .debug_zero_flag(z3), .debug_stack_pointer(sp3)
    );
    von_neumann_cpu16 #(
        .RF_LAYOUT(1), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_fused_hybrid_plane (
        .clk(clk), .reset(reset), .debug_pc(pc4), .debug_halted(h4),
        .debug_registers(r4), .debug_zero_flag(z4), .debug_stack_pointer(sp4)
    );

    von_neumann_cpu16 #(
        .RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(1),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES), .STACK_TOP(8'hFF)
    ) cpu_fused_hybrid_onehot_rf (
        .clk(clk), .reset(reset), .debug_pc(pc5), .debug_halted(h5),
        .debug_registers(r5), .debug_zero_flag(z5), .debug_stack_pointer(sp5)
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

        // Main:
        // 0 LDI R1,10
        // 1 CALL 8
        // 2 STORE R3,[80]
        // 3 HALT
        //
        // Subroutine A at 8:
        // 8 LDI R2,20
        // 9 CALL 13
        // 10 ADD R3,R1,R2
        // 11 RET
        //
        // Subroutine B at 13:
        // 13 LDI R4,05
        // 14 RET
        //
        // CALL at 1 pushes return address 2 at 0xFF.
        // Nested CALL at 9 pushes return address 10 at 0xFE.
        cpu_baseline.memory.mem[0]  = 16'h1210;
        cpu_baseline.memory.mem[1]  = 16'hC008;
        cpu_baseline.memory.mem[2]  = 16'h7680;
        cpu_baseline.memory.mem[3]  = 16'hF000;
        cpu_baseline.memory.mem[8]  = 16'h1420;
        cpu_baseline.memory.mem[9]  = 16'hC00D;
        cpu_baseline.memory.mem[10] = 16'h2650;
        cpu_baseline.memory.mem[11] = 16'hD000;
        cpu_baseline.memory.mem[13] = 16'h1805;
        cpu_baseline.memory.mem[14] = 16'hD000;

        for (i = 0; i <= 14; i = i + 1) begin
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

            if (pc1 !== pc2 || h1 !== h2 || r1 !== r2 || z1 !== z2 || sp1 !== sp2 ||
                pc1 !== pc3 || h1 !== h3 || r1 !== r3 || z1 !== z3 || sp1 !== sp3 ||
                pc1 !== pc4 || h1 !== h4 || r1 !== r4 || z1 !== z4 || sp1 !== sp4 ||
                pc1 !== pc5 || h1 !== h5 || r1 !== r5 || z1 !== z5 || sp1 !== sp5)
                $fatal(1, "nested CALL/RET fused-layout mismatch at cycle %0d", cycles);
        end

        if (!h0 || !h1 || !h2 || !h3 || !h4 || !h5)
            $fatal(1, "nested CALL/RET program failed to halt");
        if (pc0 !== 8'd3 || pc1 !== pc0 || pc5 !== pc0)
            $fatal(1, "nested CALL/RET final PC incorrect: %0d/%0d", pc0, pc1);
        if (sp0 !== 8'hFF || sp1 !== sp0 || sp2 !== sp0 ||
            sp3 !== sp0 || sp4 !== sp0 || sp5 !== sp0)
            $fatal(1, "stack pointer did not unwind to its initial value");
        if (r0[31:16] !== 16'h0010 ||
            r0[47:32] !== 16'h0020 ||
            r0[63:48] !== 16'h0030 ||
            r0[79:64] !== 16'h0005)
            $fatal(1, "nested CALL/RET register results incorrect: %h", r0);
        if (r0 !== r1 || r0 !== r2 || r0 !== r3 || r0 !== r4 || r0 !== r5)
            $fatal(1, "baseline/fused CALL/RET register states differ");
        if (z0 !== z1 || z0 !== z2 || z0 !== z3 || z0 !== z4 || z0 !== z5)
            $fatal(1, "baseline/fused CALL/RET zero flags differ");
        if (cpu_baseline.memory.mem[8'h80] !== 16'h0030 ||
            cpu_baseline.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_baseline.memory.mem[8'hFE] !== 16'h000A)
            $fatal(1, "nested return addresses or stored result incorrect");
        if (cpu_fused_native.memory.mem[8'h80] !== 16'h0030 ||
            cpu_fused_native.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_fused_native.memory.mem[8'hFE] !== 16'h000A ||
            cpu_fused_plane.memory.mem[8'h80] !== 16'h0030 ||
            cpu_fused_plane.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_fused_plane.memory.mem[8'hFE] !== 16'h000A ||
            cpu_fused_hybrid.memory.mem[8'h80] !== 16'h0030 ||
            cpu_fused_hybrid.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_fused_hybrid.memory.mem[8'hFE] !== 16'h000A ||
            cpu_fused_hybrid_plane.memory.mem[8'h80] !== 16'h0030 ||
            cpu_fused_hybrid_plane.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_fused_hybrid_plane.memory.mem[8'hFE] !== 16'h000A ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'h80] !== 16'h0030 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'hFF] !== 16'h0002 ||
            cpu_fused_hybrid_onehot_rf.memory.mem[8'hFE] !== 16'h000A)
            $fatal(1, "fused CPU nested stack memory contents differ");

        for (i = 0; i < 256; i = i + 1) begin
            if (cpu_baseline.memory.mem[i] !== cpu_fused_native.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_plane.memory.mem[i] ||
                cpu_baseline.memory.mem[i] !== cpu_fused_hybrid_onehot_rf.memory.mem[i])
                $fatal(1, "baseline/fused CALL/RET memory mismatch at %02x", i);
        end

        if (fused_cycles >= baseline_cycles)
            $fatal(1, "CALL/RET program did not benefit from fusion: %0d -> %0d",
                baseline_cycles, fused_cycles);

        $display("PASS: nested CALL/RET memory stack; memory_wait=%0d baseline=%0d fused=%0d cycles",
            MEMORY_WAIT_CYCLES, baseline_cycles, fused_cycles);
        $finish;
    end
endmodule
