`timescale 1ns/1ps
module tb_von_neumann_cpu16_external_memory #(
    parameter integer CPU_WAIT_CYCLES = 0,
    parameter integer RF_LAYOUT = 0,
    parameter integer BACKEND_WAIT_CYCLES = 2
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

    wire mem_req_valid;
    wire mem_req_access_kind;
    wire mem_req_write_enable;
    wire [7:0] mem_req_address;
    wire [15:0] mem_req_write_data;
    wire mem_req_ready;
    wire [15:0] mem_rsp_read_data;

    reg [15:0] backend_mem [0:255];
    reg backend_busy = 1'b0;
    reg [31:0] backend_wait_counter = 0;
    integer accepted_data = 0;
    integer accepted_writes = 0;
    integer accepted_fetches = 0;
    integer cycles = 0;
    integer i;
    reg stalled = 1'b0;
    reg held_access_kind;
    reg held_write_enable;
    reg [7:0] held_address;
    reg [15:0] held_write_data;

    assign mem_req_ready = backend_busy && (backend_wait_counter == 0);
    assign mem_rsp_read_data = backend_mem[mem_req_address];

    von_neumann_cpu16 #(
        .RF_LAYOUT(RF_LAYOUT),
        .ALU_LAYOUT(4),
        .PIPELINED_FETCH(0),
        .MEMORY_WAIT_CYCLES(CPU_WAIT_CYCLES),
        .STACK_TOP(8'hFF),
        .STACK_BOTTOM(8'hE0),
        .USE_EXTERNAL_MEMORY(1)
    ) dut (
        .clk(clk), .reset(reset),
        .debug_pc(pc), .debug_halted(halted),
        .debug_registers(registers), .debug_zero_flag(zero_flag),
        .debug_stack_pointer(stack_pointer),
        .debug_stack_fault(stack_fault), .debug_fault(debug_fault),
        .mem_req_valid(mem_req_valid),
        .mem_req_access_kind(mem_req_access_kind),
        .mem_req_write_enable(mem_req_write_enable),
        .mem_req_address(mem_req_address),
        .mem_req_write_data(mem_req_write_data),
        .mem_req_ready(mem_req_ready),
        .mem_rsp_read_data(mem_rsp_read_data)
    );

    // Independent backend with its own wait-state source. The backend only
    // accepts a transfer on mem_req_valid && mem_req_ready.
    always @(posedge clk) begin
        if (reset) begin
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
            accepted_data <= 0;
            accepted_writes <= 0;
            accepted_fetches <= 0;
        end else if (!mem_req_valid) begin
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
        end else if (!backend_busy) begin
            backend_busy <= 1'b1;
            backend_wait_counter <= BACKEND_WAIT_CYCLES - 1;
        end else if (backend_wait_counter != 0) begin
            backend_wait_counter <= backend_wait_counter - 1'b1;
        end else if (mem_req_valid && mem_req_ready) begin
            if (mem_req_access_kind)
                accepted_data <= accepted_data + 1;
            else
                accepted_fetches <= accepted_fetches + 1;

            if (mem_req_access_kind && mem_req_write_enable) begin
                backend_mem[mem_req_address] <= mem_req_write_data;
                accepted_writes <= accepted_writes + 1;
            end
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
        end
    end

    // A backend may apply arbitrary back-pressure. Request metadata must not
    // change while valid is asserted without ready.
    always @(negedge clk) begin
        if (reset) begin
            stalled = 1'b0;
        end else if (mem_req_valid && !mem_req_ready) begin
            if (stalled) begin
                if (!mem_req_valid ||
                    mem_req_access_kind !== held_access_kind ||
                    mem_req_write_enable !== held_write_enable ||
                    mem_req_address !== held_address ||
                    mem_req_write_data !== held_write_data)
                    $fatal(1, "external memory request changed while waiting for ready");
            end else begin
                stalled = 1'b1;
                held_access_kind = mem_req_access_kind;
                held_write_enable = mem_req_write_enable;
                held_address = mem_req_address;
                held_write_data = mem_req_write_data;
            end
        end else begin
            stalled = 1'b0;
        end
    end

    initial begin
        for (i = 0; i < 256; i = i + 1)
            backend_mem[i] = 16'h0000;

        // LDI R1,0x2A; STORE R1,[0x80]; LOAD R2,[0x80];
        // CALL 6; HALT; RET.
        backend_mem[0] = 16'h122A;
        backend_mem[1] = 16'h7280;
        backend_mem[2] = 16'h6480;
        backend_mem[3] = 16'hC006;
        backend_mem[4] = 16'hF000;
        backend_mem[6] = 16'hD000;

        repeat (2) @(negedge clk);
        reset = 1'b0;

        while (!halted && cycles < 100000) begin
            @(posedge clk);
            #2;
            cycles = cycles + 1;
        end
        if (!halted)
            $fatal(1, "external-backend program did not halt");
        #1;

        if (accepted_data !== 4)
            $fatal(1, "expected exactly 4 accepted data requests, got %0d", accepted_data);
        if (accepted_writes !== 2)
            $fatal(1, "expected exactly 2 writes (STORE and CALL), got %0d", accepted_writes);
        if (accepted_fetches < 5)
            $fatal(1, "expected instruction fetches, got %0d", accepted_fetches);
        if (backend_mem[8'h80] !== 16'h002A)
            $fatal(1, "external memory STORE result incorrect: %04x", backend_mem[8'h80]);
        if (backend_mem[8'hFF] !== 16'h0004)
            $fatal(1, "external memory CALL return-address write incorrect: %04x", backend_mem[8'hFF]);
        if (registers[31:16] !== 16'h002A || registers[47:32] !== 16'h002A)
            $fatal(1, "external memory LOAD did not return the committed value");
        if (stack_pointer !== 8'hFF || stack_fault || debug_fault || pc !== 8'h04)
            $fatal(1, "unexpected final CPU state after external-memory run");

        $display("PASS: external memory backend accepted %0d fetches / %0d data transfers / %0d writes; RF=%0d CPU_WAIT=%0d BACKEND_WAIT=%0d",
            accepted_fetches, accepted_data, accepted_writes,
            RF_LAYOUT, CPU_WAIT_CYCLES, BACKEND_WAIT_CYCLES);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "external-memory test timeout");
    end
endmodule
