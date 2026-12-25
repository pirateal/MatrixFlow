\`timescale 1ns/1ps
module tb_matrixflow_memory16_to_npu64_bridge;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;
    reg req_valid=0;
    wire req_ready;
    reg [31:0] req_addr=0;
    wire rsp_valid;
    reg rsp_ready=0;
    wire [63:0] rsp_data;
    wire rsp_error;
    wire mem_req_valid;
    reg mem_req_ready=1;
    wire [7:0] mem_req_addr;
    wire [15:0] mem_read_data;
    reg [15:0] mem [0:255];
    integer mem_read_count;
    integer i;

    assign mem_read_data = mem[mem_req_addr];

    matrixflow_memory16_to_npu64_bridge dut (
        .clk(clk),.rst_n(rst_n),
        .req_valid(req_valid),.req_ready(req_ready),.req_addr(req_addr),
        .rsp_valid(rsp_valid),.rsp_ready(rsp_ready),
        .rsp_data(rsp_data),.rsp_error(rsp_error),
        .mem_req_valid(mem_req_valid),.mem_req_ready(mem_req_ready),
        .mem_req_addr(mem_req_addr),.mem_read_data(mem_read_data)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            mem_read_count <= 0;
        else if (mem_req_valid && mem_req_ready)
            mem_read_count <= mem_read_count + 1;
    end

    task read_good;
        input [31:0] address;
        input [7:0] base_word;
        reg [63:0] expected;
        reg [7:0] held_address;
        integer timeout;
        begin
            expected = {mem[base_word+3],mem[base_word+2],
                        mem[base_word+1],mem[base_word]};
            @(negedge clk);
            req_addr=address;
            req_valid=1;
            while (!req_ready) @(negedge clk);
            @(posedge clk);
            @(negedge clk);
            req_valid=0;
            mem_req_ready=0;
            if (!mem_req_valid || mem_req_addr!==base_word)
                $fatal(1,"bridge did not issue first word at expected address");
            held_address=mem_req_addr;
            repeat(3) begin
                @(negedge clk);
                if (!mem_req_valid || mem_req_addr!==held_address)
                    $fatal(1,"bridge changed memory request under back-pressure");
            end
            mem_req_ready=1;
            timeout=0;
            while (!rsp_valid && timeout<100) begin
                @(negedge clk);
                timeout=timeout+1;
            end
            if (!rsp_valid) $fatal(1,"bridge response timeout");
            if (rsp_error || rsp_data!==expected)
                $fatal(1,"bridge read mismatch address=%h got=%h expected=%h error=%b",
                       address,rsp_data,expected,rsp_error);
            // Hold the 64-bit response stable while the NPU sink is stalled.
            repeat(2) begin
                @(negedge clk);
                if (!rsp_valid || rsp_data!==expected || rsp_error)
                    $fatal(1,"bridge response changed under back-pressure");
            end
            rsp_ready=1;
            @(posedge clk);
            @(negedge clk);
            rsp_ready=0;
        end
    endtask

    task read_bad;
        input [31:0] address;
        integer timeout;
        begin
            @(negedge clk);
            req_addr=address;
            req_valid=1;
            while (!req_ready) @(negedge clk);
            @(posedge clk);
            @(negedge clk);
            req_valid=0;
            timeout=0;
            while (!rsp_valid && timeout<10) begin
                @(negedge clk);
                timeout=timeout+1;
            end
            if (!rsp_valid || !rsp_error || rsp_data!==64'b0)
                $fatal(1,"invalid byte address was not rejected: %h",address);
            if (mem_req_valid)
                $fatal(1,"invalid address issued a physical memory read");
            rsp_ready=1;
            @(posedge clk);
            @(negedge clk);
            rsp_ready=0;
        end
    endtask

    initial begin
        for (i=0;i<256;i=i+1)
            mem[i]=16'h5100 + (i*17);
        mem_read_count=0;
        repeat(2) @(posedge clk);
        rst_n=1;

        // 0x40 -> word 32. 0x1F8 is the highest aligned 64-bit block
        // that fits inside the 256 x 16-bit CPU RAM.
        read_good(32'h00000040,8'd32);
        read_good(32'h000001F8,8'd252);
        if (mem_read_count!=8)
            $fatal(1,"expected eight 16-bit word reads, observed %0d",mem_read_count);

        read_bad(32'h00000041); // misaligned 64-bit vector
        read_bad(32'h00000200); // outside 512-byte CPU memory
        if (mem_read_count!=8)
            $fatal(1,"invalid accesses reached the shared RAM");

        $display("MEMORY16_TO_NPU64_BRIDGE_PASS reads=%0d invalid_addresses=2",mem_read_count);
        $finish;
    end
endmodule
