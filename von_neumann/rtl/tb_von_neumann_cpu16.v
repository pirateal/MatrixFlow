`timescale 1ns/1ps
module tb_von_neumann_cpu16;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    wire [7:0] pc;
    wire halted;
    wire [127:0] registers;
    wire zero_flag;
    integer cycles = 0;
    integer i;

    von_neumann_cpu16 dut (
        .clk(clk), .reset(reset), .debug_pc(pc), .debug_halted(halted),
        .debug_registers(registers), .debug_zero_flag(zero_flag)
    );

    initial begin
        for (i = 0; i < 256; i = i + 1)
            dut.memory.mem[i] = 16'h0000;
        // LDI R1,25; LDI R2,17; ADD R3,R1,R2; STORE R3,[0A];
        // LDI R3,00; LOAD R4,[0A]; XOR R5,R4,R2; XOR R6,R4,R4;
        // JZ 10; skipped LDI R7,EE; HALT.
        dut.memory.mem[0]  = 16'h1225;
        dut.memory.mem[1]  = 16'h1417;
        dut.memory.mem[2]  = 16'h2650;
        dut.memory.mem[3]  = 16'h760A;
        dut.memory.mem[4]  = 16'h1600;
        dut.memory.mem[5]  = 16'h680A;
        dut.memory.mem[6]  = 16'h3B10;
        dut.memory.mem[7]  = 16'h3D20;
        dut.memory.mem[8]  = 16'h900A;
        dut.memory.mem[9]  = 16'h1EEE;
        dut.memory.mem[10] = 16'hF000;

        repeat (2) @(negedge clk);
        reset = 1'b0;
        while (!halted && cycles < 100) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
        end
        if (!halted) $fatal(1, "CPU did not halt within 100 cycles; PC=%0d", pc);
        if (pc !== 8'd10) $fatal(1, "unexpected halt PC %0d", pc);
        if (registers[31:16] !== 16'h0025) $fatal(1, "R1 incorrect: %h", registers[31:16]);
        if (registers[47:32] !== 16'h0017) $fatal(1, "R2 incorrect: %h", registers[47:32]);
        if (registers[63:48] !== 16'h003C) $fatal(1, "R3 incorrect: %h", registers[63:48]);
        if (registers[79:64] !== 16'h003C) $fatal(1, "R4 LOAD incorrect: %h", registers[79:64]);
        if (registers[95:80] !== 16'h002B) $fatal(1, "R5 XOR incorrect: %h", registers[95:80]);
        if (registers[111:96] !== 16'h0000) $fatal(1, "R6 zero-result incorrect: %h", registers[111:96]);
        if (registers[127:112] !== 16'h0000) $fatal(1, "taken JZ failed to skip LDI R7");
        if (dut.memory.mem[8'h0A] !== 16'h003C)
            $fatal(1, "shared data memory did not retain STORE value: %h", dut.memory.mem[8'h0A]);
        if (zero_flag !== 1'b1) $fatal(1, "zero flag should remain set after XOR R4,R4");
        $display("PASS: integrated 16-bit CPU executed LDI/ADD/STORE/LOAD/XOR/JZ/HALT over one shared memory in %0d cycles", cycles);
        $finish;
    end
endmodule
