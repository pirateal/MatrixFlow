\`timescale 1ns/1ps
module tb_matrixflow_cpu_npu_ram_arbiter;
    reg clk=0;
    always #5 clk=~clk;
    reg reset=1;

    reg cpu_valid=0;
    reg cpu_access_kind=0;
    reg cpu_write_enable=0;
    reg [7:0] cpu_address=0;
    reg [15:0] cpu_write_data=0;
    wire cpu_ready;
    wire [15:0] cpu_read_data;

    reg npu_valid=0;
    reg [7:0] npu_address=0;
    wire npu_ready;
    wire [15:0] npu_read_data;

    wire ram_valid;
    wire ram_access_kind;
    wire ram_write_enable;
    wire [7:0] ram_address;
    wire [15:0] ram_write_data;
    reg ram_ready=1;
    reg [15:0] ram_read_data=16'hCAFE;

    integer cpu_accepts,npu_accepts,i;
    reg [7:0] held_address;

    matrixflow_cpu_npu_ram_arbiter dut (
        .clk(clk),.reset(reset),
        .cpu_valid(cpu_valid),.cpu_access_kind(cpu_access_kind),
        .cpu_write_enable(cpu_write_enable),.cpu_address(cpu_address),
        .cpu_write_data(cpu_write_data),.cpu_ready(cpu_ready),
        .cpu_read_data(cpu_read_data),
        .npu_valid(npu_valid),.npu_address(npu_address),
        .npu_ready(npu_ready),.npu_read_data(npu_read_data),
        .ram_valid(ram_valid),.ram_access_kind(ram_access_kind),
        .ram_write_enable(ram_write_enable),.ram_address(ram_address),
        .ram_write_data(ram_write_data),.ram_ready(ram_ready),
        .ram_read_data(ram_read_data)
    );

    initial begin
        cpu_accepts=0;
        npu_accepts=0;
        repeat(2) @(negedge clk);
        reset=0;
        cpu_valid=1;
        npu_valid=1;
        cpu_access_kind=1;
        cpu_write_enable=1;
        cpu_address=8'h35;
        cpu_write_data=16'hA55A;
        npu_address=8'h70;

        // Sustained dual contention must alternate ownership exactly.
        for (i=0;i<20;i=i+1) begin
            #1;
            if (cpu_ready && npu_ready)
                $fatal(1,"arbiter accepted both masters in one cycle");
            if (!cpu_ready && !npu_ready)
                $fatal(1,"arbiter made no progress with ready RAM");
            if (ram_address !== (cpu_ready ? cpu_address : npu_address))
                $fatal(1,"arbiter selected wrong source address");
            if (cpu_ready)
                cpu_accepts=cpu_accepts+1;
            if (npu_ready)
                npu_accepts=npu_accepts+1;
            @(posedge clk);
            @(negedge clk);
        end
        if (cpu_accepts!=10 || npu_accepts!=10)
            $fatal(1,"round-robin fairness failure cpu=%0d npu=%0d",
                   cpu_accepts,npu_accepts);

        // Stall the selected request and prove that its address and grant
        // remain stable without falsely asserting ready.
        ram_ready=0;
        #1;
        held_address=ram_address;
        if (!ram_valid || cpu_ready || npu_ready)
            $fatal(1,"request accepted while downstream RAM stalled");
        repeat(3) begin
            @(negedge clk);
            #1;
            if (ram_address!==held_address || !ram_valid || cpu_ready || npu_ready)
                $fatal(1,"arbiter changed grant/address under back-pressure");
        end
        ram_ready=1;
        #1;
        if (cpu_ready==npu_ready)
            $fatal(1,"exactly one stalled master must be accepted on release");
        if (ram_access_kind !== (npu_ready ? 1'b1 : cpu_access_kind))
            $fatal(1,"access-kind decode does not match selected master");
        if (ram_write_enable !== (cpu_ready && cpu_write_enable))
            $fatal(1,"NPU read grant incorrectly enabled a memory write");

        $display("CPU_NPU_RAM_ARBITER_PASS cpu=%0d npu=%0d",cpu_accepts,npu_accepts);
        $finish;
    end
endmodule
