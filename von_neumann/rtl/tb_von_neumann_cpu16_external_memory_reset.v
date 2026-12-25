`timescale 1ns/1ps
module tb_von_neumann_cpu16_external_memory_reset #(
    parameter integer CPU_WAIT_CYCLES = 0,
    parameter integer RF_LAYOUT = 0,
    parameter integer BACKEND_WAIT_CYCLES = 4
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
    wire mem_req_valid, mem_req_access_kind, mem_req_write_enable;
    wire [7:0] mem_req_address;
    wire [15:0] mem_req_write_data;
    wire mem_req_ready;
    wire [15:0] mem_rsp_read_data;

    reg [15:0] backend_mem [0:255];
    reg backend_busy = 1'b0;
    reg [31:0] backend_wait_counter = 0;
    integer accepted_writes = 0;
    integer cycles = 0;
    integer i;
    reg stalled = 1'b0;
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

    // Independent backend: a write is committed only at valid && ready.
    // Reset abandons an unaccepted request and clears the backend wait state.
    always @(posedge clk) begin
        if (reset) begin
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
            accepted_writes <= 0;
        end else if (!mem_req_valid) begin
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
        end else if (!backend_busy) begin
            backend_busy <= 1'b1;
            backend_wait_counter <= BACKEND_WAIT_CYCLES - 1;
        end else if (backend_wait_counter != 0) begin
            backend_wait_counter <= backend_wait_counter - 1'b1;
        end else if (mem_req_valid && mem_req_ready) begin
            if (mem_req_access_kind && mem_req_write_enable) begin
                backend_mem[mem_req_address] <= mem_req_write_data;
                accepted_writes <= accepted_writes + 1;
            end
            backend_busy <= 1'b0;
            backend_wait_counter <= 0;
        end
    end

    always @(negedge clk) begin
        if (reset) begin
            stalled = 1'b0;
        end else if (mem_req_valid && !mem_req_ready && mem_req_access_kind && mem_req_write_enable) begin
            if (stalled) begin
                if (!mem_req_valid || mem_req_address !== held_address ||
                    mem_req_write_data !== held_write_data)
                    $fatal(1, "external STORE request changed while back-pressured");
            end else begin
                stalled = 1'b1;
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
        // LDI R1,0x5C; STORE R1,[0x80]; HALT.
        backend_mem[0] = 16'h125C;
        backend_mem[1] = 16'h7280;
        backend_mem[2] = 16'hF000;
        backend_mem[8'h80] = 16'hABCD;

        repeat (2) @(negedge clk);
        reset = 1'b0;

        // Reach an issued external STORE that has not yet been accepted.
        wait (mem_req_valid && mem_req_access_kind && mem_req_write_enable && !mem_req_ready);
        @(negedge clk);
        if (!mem_req_valid || mem_req_ready || mem_req_address !== 8'h80 ||
            mem_req_write_data !== 16'h005C)
            $fatal(1, "test did not reach the expected stalled external STORE");

        reset = 1'b1;
        #1;
        if (mem_req_valid)
            $fatal(1, "reset did not withdraw external request valid");
        @(posedge clk);
        #1;
        if (backend_mem[8'h80] !== 16'hABCD)
            $fatal(1, "unaccepted external STORE committed on reset edge");
        if (backend_busy || backend_wait_counter !== 0)
            $fatal(1, "backend did not abandon the stalled request on reset");

        // Memory survives reset. The CPU restarts from PC=0 and should issue
        // the same STORE again; exactly this accepted retry may commit.
        @(negedge clk);
        reset = 1'b0;
        while (!halted && cycles < 100000) begin
            @(posedge clk);
            #2;
            cycles = cycles + 1;
        end
        if (!halted)
            $fatal(1, "CPU did not restart after external request abort");
        #1;
        if (backend_mem[8'h80] !== 16'h005C)
            $fatal(1, "restarted external STORE did not commit expected data");
        if (accepted_writes !== 1)
            $fatal(1, "expected exactly one accepted write after reset, got %0d", accepted_writes);
        if (pc !== 8'h02 || stack_pointer !== 8'hFF || stack_fault || debug_fault)
            $fatal(1, "CPU final state incorrect after external reset recovery");
        $display("PASS: external backend abandons stalled write on reset and accepts only retry; RF=%0d CPU_WAIT=%0d BACKEND_WAIT=%0d",
            RF_LAYOUT, CPU_WAIT_CYCLES, BACKEND_WAIT_CYCLES);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "external memory reset-abort test timeout");
    end
endmodule
