\`timescale 1ns/1ps
module tb_matrixflow_cpu_npu_soc_4x3;
    localparam integer GRID_W=4;
    localparam integer GRID_H=3;
    localparam integer PE_COUNT=12;

    reg clk=0;
    always #5 clk=~clk;
    reg reset=1;

    wire [7:0] debug_pc;
    wire debug_cpu_halted;
    wire [127:0] debug_cpu_registers;
    wire [7:0] debug_stack_pointer;
    wire debug_stack_fault;
    wire debug_cpu_fault;
    wire debug_npu_busy;
    wire debug_npu_done;
    wire debug_npu_error;
    wire debug_npu_results_valid;
    wire debug_npu_event_valid;
    wire [4*PE_COUNT-1:0] debug_npu_fp4_results;
    wire [16*PE_COUNT-1:0] debug_npu_accumulators;
    wire [3*PE_COUNT-1:0] debug_npu_flags;

    integer i,fd,rc,lane,timeout;
    integer npu_word_reads,cpu_word_reads,contention_cycles;
    reg [2047:0] vector_path;
    reg [63:0] tmp_a,tmp_w;
    reg [15:0] tmp_accum;
    reg [3:0] tmp_fp4;
    reg [2:0] tmp_flags;
    reg [15:0] expected_accum [0:PE_COUNT-1];
    reg [3:0] expected_fp4 [0:PE_COUNT-1];
    reg [2:0] expected_flags [0:PE_COUNT-1];
    reg [15:0] expected_mmio_result;
    reg [15:0] expected_mmio_event;

    matrixflow_cpu_npu_soc #(
        .GRID_W(GRID_W),.GRID_H(GRID_H),.PE_COUNT(PE_COUNT),
        .RAM_WAIT_CYCLES(1),.RF_LAYOUT(0),.ALU_LAYOUT(0)
    ) dut (
        .clk(clk),.reset(reset),
        .debug_pc(debug_pc),.debug_cpu_halted(debug_cpu_halted),
        .debug_cpu_registers(debug_cpu_registers),
        .debug_stack_pointer(debug_stack_pointer),
        .debug_stack_fault(debug_stack_fault),.debug_cpu_fault(debug_cpu_fault),
        .debug_npu_busy(debug_npu_busy),.debug_npu_done(debug_npu_done),
        .debug_npu_error(debug_npu_error),
        .debug_npu_results_valid(debug_npu_results_valid),
        .debug_npu_event_valid(debug_npu_event_valid),
        .debug_npu_fp4_results(debug_npu_fp4_results),
        .debug_npu_accumulators(debug_npu_accumulators),
        .debug_npu_flags(debug_npu_flags)
    );

    // Count actual shared-memory accepts and cycles where both masters want
    // the same RAM port. The nested CPU arbiter remains independent.
    always @(posedge clk) begin
        if (reset) begin
            npu_word_reads <= 0;
            cpu_word_reads <= 0;
            contention_cycles <= 0;
        end else begin
            if (dut.shared_arbiter.ram_valid && dut.shared_arbiter.ram_ready) begin
                if (dut.shared_arbiter.grant_npu)
                    npu_word_reads <= npu_word_reads + 1;
                if (dut.shared_arbiter.grant_cpu)
                    cpu_word_reads <= cpu_word_reads + 1;
            end
            if (dut.cpu_ram_valid && dut.npu_ram_valid)
                contention_cycles <= contention_cycles + 1;
        end
    end

    initial begin
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open FP4 vector file");

        // Initialize the shared 256x16 memory with a small CPU program.
        for (i=0;i<256;i=i+1)
            dut.shared_memory.mem[i]=16'h0000;

        // First issue an invalid, misaligned activation base. The CPU polls
        // until done, captures the error status in R6, repairs the base, and
        // runs a successful NPU batch before reading result/accumulator/event.
        dut.shared_memory.mem[0]  = 16'h1241; // LDI R1, 0x41 (deliberately misaligned)
        dut.shared_memory.mem[1]  = 16'h72E1; // STORE [0xE1], R1: bad activation base
        dut.shared_memory.mem[2]  = 16'h12A0; // LDI R1, 0xA0
        dut.shared_memory.mem[3]  = 16'h72E2; // STORE [0xE2], R1: weight base
        dut.shared_memory.mem[4]  = 16'h1201; // LDI R1, 1
        dut.shared_memory.mem[5]  = 16'h72E0; // STORE [0xE0], R1: first start
        dut.shared_memory.mem[6]  = 16'h1608; // LDI R3, 8 (done mask)
        dut.shared_memory.mem[7]  = 16'h64E0; // LOAD R2, [0xE0]
        dut.shared_memory.mem[8]  = 16'h4498; // AND R2, R2, R3
        dut.shared_memory.mem[9]  = 16'h9007; // JZ 7 (wait for first done bit)
        dut.shared_memory.mem[10] = 16'h6CE0; // LOAD R6, [0xE0] capture error status
        dut.shared_memory.mem[11] = 16'h1240; // LDI R1, 0x40 (repair activation base)
        dut.shared_memory.mem[12] = 16'h72E1; // STORE [0xE1], R1
        dut.shared_memory.mem[13] = 16'h1201; // LDI R1, 1
        dut.shared_memory.mem[14] = 16'h72E0; // STORE [0xE0], R1: retry start
        dut.shared_memory.mem[15] = 16'h64E0; // LOAD R2, [0xE0]
        dut.shared_memory.mem[16] = 16'h4498; // AND R2, R2, R3
        dut.shared_memory.mem[17] = 16'h900F; // JZ 15 (wait for successful done)
        dut.shared_memory.mem[18] = 16'h64E4; // LOAD R2, [0xE4] result/flags
        dut.shared_memory.mem[19] = 16'h66E5; // LOAD R3, [0xE5] accumulator
        dut.shared_memory.mem[20] = 16'h68E6; // LOAD R4, [0xE6] last lattice event
        dut.shared_memory.mem[21] = 16'hF000; // HALT

        // Each 64-bit vector is four consecutive little-endian 16-bit words.
        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            rc=$fscanf(fd,"%h %h %h %h %h\n",
                       tmp_a,tmp_w,tmp_accum,tmp_fp4,tmp_flags);
            if (rc!=5) $fatal(1,"bad vector row %0d",lane);
            expected_accum[lane]=tmp_accum;
            expected_fp4[lane]=tmp_fp4;
            expected_flags[lane]=tmp_flags;
            dut.shared_memory.mem[32+lane*4+0]=tmp_a[15:0];
            dut.shared_memory.mem[32+lane*4+1]=tmp_a[31:16];
            dut.shared_memory.mem[32+lane*4+2]=tmp_a[47:32];
            dut.shared_memory.mem[32+lane*4+3]=tmp_a[63:48];
            dut.shared_memory.mem[80+lane*4+0]=tmp_w[15:0];
            dut.shared_memory.mem[80+lane*4+1]=tmp_w[31:16];
            dut.shared_memory.mem[80+lane*4+2]=tmp_w[47:32];
            dut.shared_memory.mem[80+lane*4+3]=tmp_w[63:48];
        end
        $fclose(fd);

        npu_word_reads=0;
        cpu_word_reads=0;
        contention_cycles=0;
        repeat(4) @(negedge clk);
        reset=0;

        timeout=0;
        while (!debug_cpu_halted && timeout<20000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!debug_cpu_halted)
            $fatal(1,"CPU failed to finish MMIO start/poll/readback program");

        timeout=0;
        while (!debug_npu_done && timeout<1000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!debug_npu_done || debug_npu_busy)
            $fatal(1,"NPU did not complete or remained busy after CPU poll");
        if (debug_npu_error || !debug_npu_results_valid)
            $fatal(1,"NPU reported error or failed to retain all PE results");
        if (debug_cpu_registers[111:96] !== 16'h002A)
            $fatal(1,"CPU failed to observe first misaligned-base error status: %h",
                   debug_cpu_registers[111:96]);

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            if (debug_npu_accumulators[16*lane +: 16] !== expected_accum[lane] ||
                debug_npu_fp4_results[4*lane +: 4] !== expected_fp4[lane] ||
                debug_npu_flags[3*lane +: 3] !== expected_flags[lane])
                $fatal(1,"SoC PE%0d differs from independent FP4 oracle",lane);
        end

        expected_mmio_result =
            {8'b0,expected_flags[0][0],expected_flags[0][1],
             expected_flags[0][2],1'b1,expected_fp4[0]};
        // R2 must contain the E4 MMIO word; R3 must contain E5's exact q2
        // accumulator. Register file debug packing is {R7,...,R0}.
        if (debug_cpu_registers[47:32] !== expected_mmio_result)
            $fatal(1,"CPU MMIO result readback mismatch: got=%h expected=%h",
                   debug_cpu_registers[47:32],expected_mmio_result);
        if (debug_cpu_registers[63:48] !== expected_accum[0])
            $fatal(1,"CPU MMIO accumulator readback mismatch: got=%h expected=%h",
                   debug_cpu_registers[63:48],expected_accum[0]);
        expected_mmio_event = {7'b0,1'b1,dut.last_event_node,dut.last_event_state};
        if (debug_cpu_registers[79:64] !== expected_mmio_event)
            $fatal(1,"CPU MMIO lattice-event readback mismatch: got=%h expected=%h",
                   debug_cpu_registers[79:64],expected_mmio_event);

        if (npu_word_reads != 96)
            $fatal(1,"expected 96 NPU RAM words, observed %0d",npu_word_reads);
        if (cpu_word_reads == 0 || contention_cycles == 0)
            $fatal(1,"CPU and NPU did not demonstrate shared RAM contention");
        if (debug_cpu_fault || debug_stack_fault)
            $fatal(1,"CPU fault occurred during SoC integration");
        if (!debug_npu_event_valid)
            $fatal(1,"symbolic lattice control event did not reach SoC status");

        $display("CPU_NPU_SOC_4X3_PASS cpu_ram_reads=%0d npu_ram_reads=%0d contention_cycles=%0d",
                 cpu_word_reads,npu_word_reads,contention_cycles);
        $display("PASS: CPU MMIO programs and starts NPU, polls done, and reads FP4 result/accumulator");
        $display("PASS: fair shared-memory arbitration, 4x16-bit to 64-bit vector loading, exact FP4 values");
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1,"CPU/NPU SoC test timeout");
    end
endmodule
