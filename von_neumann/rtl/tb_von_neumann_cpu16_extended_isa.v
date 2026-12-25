\`timescale 1ns/1ps
module tb_von_neumann_cpu16_extended_isa;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc0, pc1;
    wire h0, h1, z0, z1, sf0, sf1, f0, f1;
    wire [127:0] r0, r1;
    wire [7:0] sp0, sp1;
    integer cycles = 0;
    integer i;

    von_neumann_cpu16 baseline (
        .clk(clk), .reset(reset), .debug_pc(pc0), .debug_halted(h0),
        .debug_registers(r0), .debug_zero_flag(z0),
        .debug_stack_pointer(sp0), .debug_stack_fault(sf0), .debug_fault(f0)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(4), .ALU_LAYOUT(4), .PIPELINED_FETCH(1)) fused_auto (
        .clk(clk), .reset(reset), .debug_pc(pc1), .debug_halted(h1),
        .debug_registers(r1), .debug_zero_flag(z1),
        .debug_stack_pointer(sp1), .debug_stack_fault(sf1), .debug_fault(f1)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            baseline.memory.mem[i] = 16'h0000;
            fused_auto.memory.mem[i] = 16'h0000;
        end

        // SUB R3,R1,R2 => 10; SHL R4,R2,R2 => 8; SHR R5,R1,R2 => 3.
        // CMP R3,R4 sets Z=0; JZ must not branch.
        // CMP R3,R3 sets Z=1; JZ must branch over the LDI.
        // E004 is an unsupported extended sub-op and must trap.
        baseline.memory.mem[0]  = 16'h120C;
        baseline.memory.mem[1]  = 16'h1402;
        baseline.memory.mem[2]  = 16'hE650;
        baseline.memory.mem[3]  = 16'hE891;
        baseline.memory.mem[4]  = 16'hEA52;
        baseline.memory.mem[5]  = 16'hE0E3;
        baseline.memory.mem[6]  = 16'h9009;
        baseline.memory.mem[7]  = 16'hE0DB;
        baseline.memory.mem[8]  = 16'h900A;
        baseline.memory.mem[9]  = 16'h1CEE;
        baseline.memory.mem[10] = 16'hE004;
        for (i = 0; i <= 10; i = i + 1)
            fused_auto.memory.mem[i] = baseline.memory.mem[i];

        repeat (2) @(negedge clk);
        reset = 1'b0;
        while ((!h0 || !h1) && cycles < 100) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
            if (pc0 !== pc1 || h0 !== h1 || r0 !== r1 || z0 !== z1 ||
                sp0 !== sp1 || sf0 !== sf1 || f0 !== f1)
                $fatal(1, "baseline/AUTO fused extended-ISA mismatch at cycle %0d", cycles);
        end

        if (!h0 || !h1 || !f0 || !f1 || sf0 || sf1)
            $fatal(1, "unsupported extended sub-op did not produce an illegal-instruction fault");
        if (pc0 !== 8'd10 || pc1 !== 8'd10)
            $fatal(1, "conditional compare/branch sequence ended at wrong PC");
        if (r0[63:48] !== 16'd10 || r0[79:64] !== 16'd8 ||
            r0[95:80] !== 16'd3 || r0[111:96] !== 16'h0000)
            $fatal(1, "SUB/SHL/SHR/CMP architectural results incorrect: %h", r0);
        if (!z0 || !z1)
            $fatal(1, "equal CMP did not set the zero flag");
        if (baseline.memory.mem[9] !== 16'h1CEE ||
            fused_auto.memory.mem[9] !== 16'h1CEE)
            $fatal(1, "conditional branch failed to skip the sentinel instruction");

        $display("PASS: SUB/SHL/SHR/CMP, conditional branches and illegal-opcode trap in %0d cycles", cycles);
        $finish;
    end
endmodule
