`timescale 1ns/1ps
module tb_matrixflow_thermal_diffusion_4x3;
    localparam integer PE_COUNT=12;
    reg clk=0;
    always #5 clk=~clk;
    reg reset=1;
    wire [7:0] debug_pc;
    wire debug_cpu_halted;
    wire [127:0] debug_cpu_registers;
    wire [7:0] debug_stack_pointer;
    wire debug_stack_fault,debug_cpu_fault;
    wire debug_npu_busy,debug_npu_done,debug_npu_error;
    wire debug_npu_results_valid,debug_npu_event_valid;
    wire [4*PE_COUNT-1:0] debug_npu_fp4_results;
    wire [16*PE_COUNT-1:0] debug_npu_accumulators;
    wire [3*PE_COUNT-1:0] debug_npu_flags;
    integer i,fd,rc,lane,timeout;
    integer cycle_count,npu_start_cycle,npu_done_cycle;
    integer npu_word_reads,cpu_ram_reads,cpu_ram_writes,contention_cycles;
    reg npu_start_seen,npu_done_seen;
    reg [2047:0] vector_path;
    reg [63:0] tmp_a,tmp_w;
    reg [15:0] tmp_accum;
    reg [3:0] tmp_fp4;
    reg [2:0] tmp_flags;
    reg [15:0] expected_accum [0:PE_COUNT-1];
    reg [3:0] expected_fp4 [0:PE_COUNT-1];
    reg [2:0] expected_flags [0:PE_COUNT-1];

    matrixflow_cpu_npu_soc #(
        .GRID_W(4),.GRID_H(3),.PE_COUNT(PE_COUNT),.RAM_WAIT_CYCLES(1),
        .RF_LAYOUT(0),.ALU_LAYOUT(0)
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

    always @(posedge clk) begin
        if (reset) begin
            cycle_count<=0; npu_start_cycle<=-1; npu_done_cycle<=-1;
            npu_start_seen<=0; npu_done_seen<=0;
            npu_word_reads<=0; cpu_ram_reads<=0; cpu_ram_writes<=0;
            contention_cycles<=0;
        end else begin
            cycle_count<=cycle_count+1;
            if (dut.npu_start_valid && dut.npu_start_ready && !npu_start_seen) begin
                npu_start_cycle<=cycle_count;
                npu_start_seen<=1;
            end
            if (debug_npu_done && !npu_done_seen) begin
                npu_done_cycle<=cycle_count;
                npu_done_seen<=1;
            end
            if (dut.shared_arbiter.ram_valid && dut.shared_arbiter.ram_ready) begin
                if (dut.shared_arbiter.grant_npu)
                    npu_word_reads<=npu_word_reads+1;
                if (dut.shared_arbiter.grant_cpu) begin
                    if (dut.ram_write_enable) cpu_ram_writes<=cpu_ram_writes+1;
                    else cpu_ram_reads<=cpu_ram_reads+1;
                end
            end
            if (dut.cpu_ram_valid && dut.npu_ram_valid)
                contention_cycles<=contention_cycles+1;
        end
    end

    initial begin
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open thermal vector file");
        for (i=0;i<256;i=i+1)
            dut.shared_memory.mem[i]=16'h0000;

        // CPU sets bases, starts/polls NPU, then reads all twelve accumulators
        // through MMIO and stores them in consecutive 16-bit RAM words 0x80..0x8B.
        dut.shared_memory.mem[0]  = 16'h1240; // LDI R1, 0x40
        dut.shared_memory.mem[1]  = 16'h72E1; // STORE [E1], R1
        dut.shared_memory.mem[2]  = 16'h12A0; // LDI R1, 0xA0
        dut.shared_memory.mem[3]  = 16'h72E2; // STORE [E2], R1
        dut.shared_memory.mem[4]  = 16'h1A80; // LDI R5, 0x80 output pointer
        dut.shared_memory.mem[5]  = 16'h1C0C; // LDI R6, 12 PE count
        dut.shared_memory.mem[6]  = 16'h1200; // LDI R1, 0 PE index
        dut.shared_memory.mem[7]  = 16'h1601; // LDI R3, 1
        dut.shared_memory.mem[8]  = 16'h1801; // LDI R4, 1 word per result
        dut.shared_memory.mem[9]  = 16'h1401; // LDI R2, 1
        dut.shared_memory.mem[10] = 16'h72E0; // STORE [E0], R2: start NPU
        dut.shared_memory.mem[11] = 16'h1E08; // LDI R7, done mask 8
        dut.shared_memory.mem[12] = 16'h64E0; // LOAD R2, [E0]
        dut.shared_memory.mem[13] = 16'h44B8; // AND R2, R2, R7 done mask
        dut.shared_memory.mem[14] = 16'h900C; // JZ 12: wait for done
        dut.shared_memory.mem[15] = 16'h1200; // LDI R1, 0
        dut.shared_memory.mem[16] = 16'h72E3; // STORE [E3], R1: select PE
        dut.shared_memory.mem[17] = 16'h64E5; // LOAD R2, [E5]: exact accum_q2
        dut.shared_memory.mem[18] = 16'hB540; // STORER R2, [R5]
        dut.shared_memory.mem[19] = 16'h2B60; // ADD R5, R5, R4
        dut.shared_memory.mem[20] = 16'h2258; // ADD R1, R1, R3
        dut.shared_memory.mem[21] = 16'hE073; // CMP R1, R6
        dut.shared_memory.mem[22] = 16'h9018; // JZ 24: all twelve read
        dut.shared_memory.mem[23] = 16'h8010; // JMP 16
        dut.shared_memory.mem[24] = 16'hF000; // HALT

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            rc=$fscanf(fd,"%h %h %h %h %h\n",tmp_a,tmp_w,tmp_accum,tmp_fp4,tmp_flags);
            if (rc!=5) $fatal(1,"bad thermal vector row %0d",lane);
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
        repeat(4) @(negedge clk);
        reset=0;
        timeout=0;
        while (!debug_cpu_halted && timeout<50000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!debug_cpu_halted)
            $fatal(1,"CPU did not finish thermal NPU launch and result readback");
        #1;

        if (!npu_start_seen || !npu_done_seen || npu_done_cycle<npu_start_cycle)
            $fatal(1,"NPU start/done timing was not captured");
        if (debug_npu_busy || debug_npu_error || !debug_npu_results_valid)
            $fatal(1,"NPU failed to complete the thermal batch");
        if (debug_cpu_fault || debug_stack_fault)
            $fatal(1,"CPU fault during thermal result collection");
        if (!debug_npu_event_valid)
            $fatal(1,"symbolic lattice completion event was not observed");
        if (npu_word_reads!=96)
            $fatal(1,"expected 96 NPU RAM words, observed %0d",npu_word_reads);
        if (cpu_ram_writes!=PE_COUNT)
            $fatal(1,"CPU must store all 12 PE accumulators; observed %0d",cpu_ram_writes);
        if (cpu_ram_reads==0 || contention_cycles==0)
            $fatal(1,"shared CPU/NPU RAM activity and contention were not demonstrated");

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            if (debug_npu_accumulators[16*lane +: 16] !== expected_accum[lane] ||
                debug_npu_fp4_results[4*lane +: 4] !== expected_fp4[lane] ||
                debug_npu_flags[3*lane +: 3] !== expected_flags[lane])
                $fatal(1,"PE%0d thermal arithmetic differs from the Python FP4 oracle",lane);
            if (dut.shared_memory.mem[128+lane] !== expected_accum[lane])
                $fatal(1,"CPU MMIO accumulator readback mismatch at PE%0d",lane);
            $display("THERMAL_PE pe=%0d accum_q2=%0d fp4=%h flags=%h cpu_word=%0d",
                lane,$signed(debug_npu_accumulators[16*lane +: 16]),
                debug_npu_fp4_results[4*lane +: 4],
                debug_npu_flags[3*lane +: 3],
                $signed(dut.shared_memory.mem[128+lane]));
        end
        $display("THERMAL_METRICS total_cycles=%0d npu_cycles=%0d npu_words=%0d cpu_reads=%0d cpu_writes=%0d contention=%0d",
            cycle_count,npu_done_cycle-npu_start_cycle,npu_word_reads,
            cpu_ram_reads,cpu_ram_writes,contention_cycles);
        $display("PASS: 4x3 heat-diffusion batch, FP4 arithmetic, symbolic completion, CPU readback of all 12 PEs");
        $finish;
    end

    initial begin
        #2000000;
        $fatal(1,"thermal CPU/NPU SoC test timeout");
    end
endmodule
