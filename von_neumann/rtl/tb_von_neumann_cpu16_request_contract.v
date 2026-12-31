`timescale 1ns/1ps
module tb_von_neumann_cpu16_request_contract #(
    parameter integer MEMORY_WAIT_CYCLES = 3,
    parameter integer RF_LAYOUT = 2
);
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;
    wire [7:0] pc;
    wire halted;
    wire [127:0] registers;
    wire zero_flag;
    wire [7:0] stack_pointer;
    wire stack_fault;
    wire debug_fault;
    integer i;
    integer cycles = 0;
    integer accepted_data = 0;
    integer accepted_writes = 0;
    reg stalled = 1'b0;
    reg [3:0] stalled_opcode;
    reg [7:0] held_address;
    reg [15:0] held_write_data;
    reg held_write_enable;

    von_neumann_cpu16 #(
        .RF_LAYOUT(RF_LAYOUT),
        .ALU_LAYOUT(4),
        .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(MEMORY_WAIT_CYCLES)
    ) dut (
        .clk(clk), .reset(reset),
        .debug_pc(pc), .debug_halted(halted),
        .debug_registers(registers), .debug_zero_flag(zero_flag),
        .debug_stack_pointer(stack_pointer),
        .debug_stack_fault(stack_fault), .debug_fault(debug_fault)
    );

    // While a data request is not ready, valid and all request fields must
    // remain asserted and stable until the acceptance edge.
    always @(negedge clk) begin
        if (reset) begin
            stalled = 1'b0;
        end else if (dut.data_valid && !dut.data_ready) begin
            if (!stalled) begin
                stalled = 1'b1;
                stalled_opcode = dut.instruction[15:12];
                held_address = dut.data_address;
                held_write_data = dut.data_write_data;
                held_write_enable = dut.data_write_enable;
            end else begin
                if (!dut.data_valid)
                    $fatal(1, "data_valid dropped before acceptance");
                if (dut.instruction[15:12] !== stalled_opcode ||
                    dut.data_address !== held_address ||
                    dut.data_write_data !== held_write_data ||
                    dut.data_write_enable !== held_write_enable)
                    $fatal(1, "data request payload changed under back-pressure");
            end
        end else begin
            stalled = 1'b0;
        end
    end

    // Count accepted transactions on the actual data handshake edge and
    // count accepted writes at the shared memory boundary.
    always @(posedge clk) begin
        if (!reset && dut.data_valid && dut.data_ready)
            accepted_data = accepted_data + 1;
        if (!reset && dut.memory_valid && dut.memory_ready && dut.memory_write_enable)
            accepted_writes = accepted_writes + 1;
    end

    initial begin
        for (i = 0; i < 256; i = i + 1)
            dut.memory.mem[i] = 16'h0000;

        // LDI R1,0x2A; STORE [0x80]; LOAD R2,[0x80];
        // CALL 6; HALT; RET.
        dut.memory.mem[0] = 16'h122A;
        dut.memory.mem[1] = 16'h7280;
        dut.memory.mem[2] = 16'h6480;
        dut.memory.mem[3] = 16'hC006;
        dut.memory.mem[4] = 16'hF000;
        dut.memory.mem[6] = 16'hD000;

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while (!halted && cycles < 100000) begin
            @(posedge clk);
            #2;
            cycles = cycles + 1;
        end
        if (!halted)
            $fatal(1, "request-contract program did not halt");
        #1;
        if (accepted_data !== 4)
            $fatal(1, "expected exactly 4 accepted data transactions, observed %0d", accepted_data);
        if (accepted_writes !== 2)
            $fatal(1, "expected exactly 2 accepted writes (STORE and CALL), observed %0d", accepted_writes);
        if (dut.memory.mem[8'h80] !== 16'h002A || dut.memory.mem[8'hFF] !== 16'h0004)
            $fatal(1, "STORE/CALL side effects are incorrect or duplicated");
        if (registers[31:16] !== 16'h002A || registers[47:32] !== 16'h002A)
            $fatal(1, "LOAD did not observe the committed STORE value");
        if (stack_pointer !== 8'hFF || stack_fault || debug_fault)
            $fatal(1, "unexpected stack pointer or fault state");
        $display("PASS: request payload stable under back-pressure; 4 data accepts and 2 writes exactly once; RF_LAYOUT=%0d wait=%0d",
            RF_LAYOUT, MEMORY_WAIT_CYCLES);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "request-contract test timeout");
    end
endmodule
