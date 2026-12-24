`timescale 1ns/1ps
module tb_von_neumann_cpu16;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    wire [7:0] pc_word, pc_plane;
    wire halted_word, halted_plane;
    wire [127:0] registers_word, registers_plane;
    wire zero_word, zero_plane;
    integer cycles = 0;
    integer i;

    von_neumann_cpu16 #(.RF_LAYOUT(0)) conventional_cpu (
        .clk(clk), .reset(reset), .debug_pc(pc_word), .debug_halted(halted_word),
        .debug_registers(registers_word), .debug_zero_flag(zero_word)
    );
    von_neumann_cpu16 #(.RF_LAYOUT(1)) matrixflow_cpu (
        .clk(clk), .reset(reset), .debug_pc(pc_plane), .debug_halted(halted_plane),
        .debug_registers(registers_plane), .debug_zero_flag(zero_plane)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            conventional_cpu.memory.mem[i] = 16'h0000;
            matrixflow_cpu.memory.mem[i] = 16'h0000;
        end
        // LDI R1,25; LDI R2,17; ADD R3,R1,R2; STORE R3,[0A];
        // LDI R3,00; LOAD R4,[0A]; XOR R5,R4,R2; XOR R6,R4,R4;
        // JZ 10; skipped LDI R7,EE; HALT.
        conventional_cpu.memory.mem[0]  = 16'h1225;
        conventional_cpu.memory.mem[1]  = 16'h1417;
        conventional_cpu.memory.mem[2]  = 16'h2650;
        conventional_cpu.memory.mem[3]  = 16'h760A;
        conventional_cpu.memory.mem[4]  = 16'h1600;
        conventional_cpu.memory.mem[5]  = 16'h680A;
        conventional_cpu.memory.mem[6]  = 16'h3B10;
        conventional_cpu.memory.mem[7]  = 16'h3D20;
        conventional_cpu.memory.mem[8]  = 16'h900A;
        conventional_cpu.memory.mem[9]  = 16'h1EEE;
        conventional_cpu.memory.mem[10] = 16'hF000;
        for (i = 0; i <= 10; i = i + 1)
            matrixflow_cpu.memory.mem[i] = conventional_cpu.memory.mem[i];

        repeat (2) @(negedge clk);
        reset = 1'b0;
        while ((!halted_word || !halted_plane) && cycles < 100) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
            if (pc_word !== pc_plane || halted_word !== halted_plane ||
                registers_word !== registers_plane || zero_word !== zero_plane)
                $fatal(1, "CPU layout mismatch at cycle %0d: PC %0d/%0d regs %h/%h flags %b/%b",
                    cycles, pc_word, pc_plane, registers_word, registers_plane, zero_word, zero_plane);
        end
        if (!halted_word || !halted_plane) $fatal(1, "CPU layouts failed to halt");
        if (pc_word !== 8'd10) $fatal(1, "unexpected halt PC %0d", pc_word);
        if (registers_word[31:16] !== 16'h0025) $fatal(1, "R1 incorrect: %h", registers_word[31:16]);
        if (registers_word[47:32] !== 16'h0017) $fatal(1, "R2 incorrect: %h", registers_word[47:32]);
        if (registers_word[63:48] !== 16'h003C) $fatal(1, "R3 incorrect: %h", registers_word[63:48]);
        if (registers_word[79:64] !== 16'h003C) $fatal(1, "R4 LOAD incorrect: %h", registers_word[79:64]);
        if (registers_word[95:80] !== 16'h002B) $fatal(1, "R5 XOR incorrect: %h", registers_word[95:80]);
        if (registers_word[111:96] !== 16'h0000) $fatal(1, "R6 zero-result incorrect: %h", registers_word[111:96]);
        if (registers_word[127:112] !== 16'h0000) $fatal(1, "taken JZ failed to skip LDI R7");
        if (conventional_cpu.memory.mem[8'h0A] !== 16'h003C ||
            matrixflow_cpu.memory.mem[8'h0A] !== 16'h003C)
            $fatal(1, "shared data memory did not retain STORE result");
        if (zero_word !== 1'b1) $fatal(1, "zero flag should remain set after XOR R4,R4");
        $display("PASS: conventional and MatrixFlow bit-plane CPU register layouts execute identical shared-memory program in %0d cycles", cycles);
        $finish;
    end
endmodule
