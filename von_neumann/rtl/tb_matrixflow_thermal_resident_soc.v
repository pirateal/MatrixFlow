`timescale 1ns/1ps
module tb_matrixflow_thermal_resident_soc;
    reg clk=0;
    always #5 clk=~clk;
    reg reset=1;

    wire [7:0] debug_pc;
    wire debug_cpu_halted,debug_stack_fault,debug_cpu_fault;
    wire [127:0] debug_cpu_registers;
    wire [7:0] debug_stack_pointer;
    wire debug_npu_busy,debug_npu_done,debug_npu_error;
    wire debug_npu_results_valid,debug_npu_event_valid;
    wire [47:0] debug_npu_fp4_results;
    wire [191:0] debug_npu_accumulators;
    wire [35:0] debug_npu_flags;
    wire debug_thermal_busy,debug_thermal_done,debug_thermal_error;
    wire [5:0] debug_thermal_steps_completed;
    wire [95:0] debug_thermal_result_q2;

    integer i,timeout;
    integer thermal_start_count=0;
    integer thermal_state_write_count=0;
    integer thermal_result_read_count=0;
    integer npu_ram_reads=0;

    matrixflow_cpu_npu_soc #(.GRID_W(4),.GRID_H(3),.PE_COUNT(12)) dut (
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
        .debug_npu_flags(debug_npu_flags),
        .debug_thermal_busy(debug_thermal_busy),
        .debug_thermal_done(debug_thermal_done),
        .debug_thermal_error(debug_thermal_error),
        .debug_thermal_steps_completed(debug_thermal_steps_completed),
        .debug_thermal_result_q2(debug_thermal_result_q2)
    );

    always @(posedge clk) begin
        if (reset) begin
            thermal_start_count <= 0;
            thermal_state_write_count <= 0;
            thermal_result_read_count <= 0;
            npu_ram_reads <= 0;
        end else begin
            if (dut.cpu_mmio_select && dut.cpu_mem_ready) begin
                if (dut.cpu_mem_we && dut.cpu_mem_addr==8'hE8 && dut.cpu_mem_wdata[0])
                    thermal_start_count <= thermal_start_count+1;
                if (dut.cpu_mem_we && dut.cpu_mem_addr==8'hEA)
                    thermal_state_write_count <= thermal_state_write_count+1;
                if (!dut.cpu_mem_we && dut.cpu_mem_addr==8'hEA)
                    thermal_result_read_count <= thermal_result_read_count+1;
            end
            if (dut.shared_arbiter.ram_valid && dut.shared_arbiter.ram_ready &&
                dut.shared_arbiter.grant_npu)
                npu_ram_reads <= npu_ram_reads+1;
        end
    end

    initial begin
        for (i=0;i<256;i=i+1)
            dut.shared_memory.mem[i]=16'h0000;

        // CPU loads twelve signed Q2 bytes through the indexed MMIO window.
        // Cell 5 receives 48 (=12.0); all other cells are zero.
        dut.shared_memory.mem[0]  = 16'h1200; // LDI R1, 0
        dut.shared_memory.mem[1]  = 16'h72E9; // STORE [thermal index], R1
        dut.shared_memory.mem[2]  = 16'h72EA; // cell 0
        dut.shared_memory.mem[3]  = 16'h72EA; // cell 1
        dut.shared_memory.mem[4]  = 16'h72EA; // cell 2
        dut.shared_memory.mem[5]  = 16'h72EA; // cell 3
        dut.shared_memory.mem[6]  = 16'h72EA; // cell 4
        dut.shared_memory.mem[7]  = 16'h1230; // LDI R1, 48
        dut.shared_memory.mem[8]  = 16'h72EA; // cell 5 = 12.0 in Q2
        dut.shared_memory.mem[9]  = 16'h1200; // LDI R1, 0
        dut.shared_memory.mem[10] = 16'h72EA; // cell 6
        dut.shared_memory.mem[11] = 16'h72EA; // cell 7
        dut.shared_memory.mem[12] = 16'h72EA; // cell 8
        dut.shared_memory.mem[13] = 16'h72EA; // cell 9
        dut.shared_memory.mem[14] = 16'h72EA; // cell 10
        dut.shared_memory.mem[15] = 16'h72EA; // cell 11

        dut.shared_memory.mem[16] = 16'h120D; // LDI R1, start | (6 steps << 1)
        dut.shared_memory.mem[17] = 16'h72E8; // STORE [thermal control], R1
        dut.shared_memory.mem[18] = 16'h1608; // LDI R3, done mask 8
        dut.shared_memory.mem[19] = 16'h64E8; // poll thermal control
        dut.shared_memory.mem[20] = 16'h4498; // AND R2, R2, R3
        dut.shared_memory.mem[21] = 16'h9013; // JZ 19 while not done

        // Read the complete final state once through the auto-increment window.
        dut.shared_memory.mem[22] = 16'h1200; // LDI R1, 0
        dut.shared_memory.mem[23] = 16'h72E9; // select result byte 0
        dut.shared_memory.mem[24] = 16'h64EA;
        dut.shared_memory.mem[25] = 16'h64EA;
        dut.shared_memory.mem[26] = 16'h64EA;
        dut.shared_memory.mem[27] = 16'h64EA;
        dut.shared_memory.mem[28] = 16'h64EA;
        dut.shared_memory.mem[29] = 16'h64EA;
        dut.shared_memory.mem[30] = 16'h64EA;
        dut.shared_memory.mem[31] = 16'h64EA;
        dut.shared_memory.mem[32] = 16'h64EA;
        dut.shared_memory.mem[33] = 16'h64EA;
        dut.shared_memory.mem[34] = 16'h64EA;
        dut.shared_memory.mem[35] = 16'h64EA;
        dut.shared_memory.mem[36] = 16'hF000; // HALT

        repeat(4) @(negedge clk);
        reset=0;
        timeout=0;
        while (!debug_cpu_halted && timeout<20000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!debug_cpu_halted) $fatal(1,"CPU did not finish resident thermal MMIO program");
        if (debug_cpu_fault || debug_stack_fault)
            $fatal(1,"CPU fault during resident thermal MMIO test");
        if (!debug_thermal_done || debug_thermal_busy || debug_thermal_error)
            $fatal(1,"resident thermal peripheral did not complete cleanly");
        if (debug_thermal_steps_completed!=6)
            $fatal(1,"expected six resident steps, got %0d",debug_thermal_steps_completed);
        if (thermal_start_count!=1)
            $fatal(1,"expected one CPU start command, got %0d",thermal_start_count);
        if (thermal_state_write_count!=12)
            $fatal(1,"expected 12 initial-state byte writes, got %0d",thermal_state_write_count);
        if (thermal_result_read_count!=12)
            $fatal(1,"expected 12 final-state byte reads, got %0d",thermal_result_read_count);
        if (npu_ram_reads!=0)
            $fatal(1,"resident thermal job unexpectedly read shared RAM %0d times",npu_ram_reads);

        // Exact six-step FP4-quantized-input / Q2-accumulator reference result.
        check_cell(0,2); check_cell(1,6); check_cell(2,2); check_cell(3,0);
        check_cell(4,6); check_cell(5,8); check_cell(6,3); check_cell(7,1);
        check_cell(8,2); check_cell(9,6); check_cell(10,2); check_cell(11,0);

        $display("THERMAL_RESIDENT_SOC_PASS starts=%0d state_bytes=%0d result_bytes=%0d npu_ram_reads=%0d",
                 thermal_start_count,thermal_state_write_count,thermal_result_read_count,npu_ram_reads);
        $display("PASS: CPU loads once, launches six resident timesteps, and reads final state with no inter-step RAM traffic");
        $finish;
    end

    task check_cell;
        input integer index;
        input integer expected;
        begin
            if ($signed(debug_thermal_result_q2[8*index +: 8]) !== expected) begin
                $display("FAIL cell %0d got Q2=%0d expected Q2=%0d",
                    index,$signed(debug_thermal_result_q2[8*index +: 8]),expected);
                $fatal(1);
            end
        end
    endtask

    initial begin
        #1000000;
        $fatal(1,"resident thermal SoC test timeout");
    end
endmodule
