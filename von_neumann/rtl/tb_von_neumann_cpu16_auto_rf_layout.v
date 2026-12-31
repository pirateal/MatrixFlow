`timescale 1ns/1ps
module tb_von_neumann_cpu16_auto_rf_layout;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc_auto_base, pc_manual_base, pc_auto_fused, pc_manual_fused;
    wire h_auto_base, h_manual_base, h_auto_fused, h_manual_fused;
    wire [127:0] r_auto_base, r_manual_base, r_auto_fused, r_manual_fused;
    wire z_auto_base, z_manual_base, z_auto_fused, z_manual_fused;
    integer cycles = 0;
    integer i;

    von_neumann_cpu16 #(.RF_LAYOUT(4), .ALU_LAYOUT(4), .PIPELINED_FETCH(0)) auto_base (
        .clk(clk), .reset(reset), .debug_pc(pc_auto_base), .debug_halted(h_auto_base),
        .debug_registers(r_auto_base), .debug_zero_flag(z_auto_base),
        .debug_stack_pointer(), .debug_stack_fault()
    );
    von_neumann_cpu16 #(.RF_LAYOUT(2), .ALU_LAYOUT(4), .PIPELINED_FETCH(0)) manual_base (
        .clk(clk), .reset(reset), .debug_pc(pc_manual_base), .debug_halted(h_manual_base),
        .debug_registers(r_manual_base), .debug_zero_flag(z_manual_base),
        .debug_stack_pointer(), .debug_stack_fault()
    );
    von_neumann_cpu16 #(.RF_LAYOUT(4), .ALU_LAYOUT(4), .PIPELINED_FETCH(1)) auto_fused (
        .clk(clk), .reset(reset), .debug_pc(pc_auto_fused), .debug_halted(h_auto_fused),
        .debug_registers(r_auto_fused), .debug_zero_flag(z_auto_fused),
        .debug_stack_pointer(), .debug_stack_fault()
    );
    von_neumann_cpu16 #(.RF_LAYOUT(3), .ALU_LAYOUT(4), .PIPELINED_FETCH(1)) manual_fused (
        .clk(clk), .reset(reset), .debug_pc(pc_manual_fused), .debug_halted(h_manual_fused),
        .debug_registers(r_manual_fused), .debug_zero_flag(z_manual_fused),
        .debug_stack_pointer(), .debug_stack_fault()
    );

    initial begin
        if (auto_base.EFFECTIVE_RF_LAYOUT !== 2)
            $fatal(1, "baseline AUTO RF must select area-oriented layout 2");
        if (auto_fused.EFFECTIVE_RF_LAYOUT !== 3)
            $fatal(1, "fused AUTO RF must select delay-oriented layout 3");

        for (i = 0; i < 256; i = i + 1) begin
            auto_base.memory.mem[i] = 16'h0000;
            manual_base.memory.mem[i] = 16'h0000;
            auto_fused.memory.mem[i] = 16'h0000;
            manual_fused.memory.mem[i] = 16'h0000;
        end

        // LDI R1,25; LDI R2,17; ADD R3,R1,R2; STORE R3,[80];
        // LOAD R4,[80]; HALT.
        auto_base.memory.mem[0] = 16'h1225;
        auto_base.memory.mem[1] = 16'h1417;
        auto_base.memory.mem[2] = 16'h2650;
        auto_base.memory.mem[3] = 16'h7680;
        auto_base.memory.mem[4] = 16'h6880;
        auto_base.memory.mem[5] = 16'hF000;
        for (i = 0; i < 6; i = i + 1) begin
            manual_base.memory.mem[i] = auto_base.memory.mem[i];
            auto_fused.memory.mem[i] = auto_base.memory.mem[i];
            manual_fused.memory.mem[i] = auto_base.memory.mem[i];
        end

        repeat (2) @(negedge clk);
        reset = 1'b0;
        while ((!h_auto_base || !h_manual_base || !h_auto_fused || !h_manual_fused) && cycles < 100) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
            if (pc_auto_base !== pc_manual_base ||
                h_auto_base !== h_manual_base ||
                r_auto_base !== r_manual_base ||
                z_auto_base !== z_manual_base)
                $fatal(1, "baseline AUTO RF differs from explicit layout 2 at cycle %0d", cycles);
            if (pc_auto_fused !== pc_manual_fused ||
                h_auto_fused !== h_manual_fused ||
                r_auto_fused !== r_manual_fused ||
                z_auto_fused !== z_manual_fused)
                $fatal(1, "fused AUTO RF differs from explicit layout 3 at cycle %0d", cycles);
        end

        if (!h_auto_base || !h_manual_base || !h_auto_fused || !h_manual_fused)
            $fatal(1, "AUTO register-file CPU configurations failed to halt");
        if (pc_auto_base !== pc_auto_fused ||
            r_auto_base !== r_auto_fused ||
            z_auto_base !== z_auto_fused)
            $fatal(1, "baseline and fused AUTO CPUs differ architecturally at halt");
        if (r_auto_base[63:48] !== 16'h003C || r_auto_base[79:64] !== 16'h003C)
            $fatal(1, "AUTO register-file arithmetic or LOAD result incorrect");
        if (auto_base.memory.mem[8'h80] !== 16'h003C ||
            manual_base.memory.mem[8'h80] !== 16'h003C ||
            auto_fused.memory.mem[8'h80] !== 16'h003C ||
            manual_fused.memory.mem[8'h80] !== 16'h003C)
            $fatal(1, "AUTO register-file STORE result incorrect");

        $display("PASS: AUTO RF selects layout 2 without fusion and layout 3 with fusion; both match explicit layouts and final CPU state in %0d cycles", cycles);
        $finish;
    end
endmodule
