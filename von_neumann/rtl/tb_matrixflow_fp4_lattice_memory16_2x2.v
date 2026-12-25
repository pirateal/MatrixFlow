\`timescale 1ns/1ps
module tb_matrixflow_fp4_lattice_memory16_2x2;
    localparam integer PE_COUNT=4;
    localparam [31:0] ACT_BASE=32'h00000080;
    localparam [31:0] WEIGHT_BASE=32'h00000100;

    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;
    reg start_valid=0;
    wire start_ready;
    reg [31:0] activation_base=ACT_BASE;
    reg [31:0] weight_base=WEIGHT_BASE;

    wire ram_req_valid;
    reg ram_req_ready=0;
    wire [7:0] ram_req_addr;
    wire [15:0] ram_read_data;

    wire [PE_COUNT-1:0] result_valid;
    reg [PE_COUNT-1:0] result_ready=0;
    wire [16*PE_COUNT-1:0] accum_q2;
    wire [4*PE_COUNT-1:0] fp4_result;
    wire [PE_COUNT-1:0] overflow,inexact,underflow;
    wire control_valid;
    reg control_ready=0;
    wire [2:0] control_node;
    wire [3:0] control_state;
    wire done_valid;
    reg done_ready=0;
    wire done_error;
    wire busy;

    reg [15:0] memory [0:255];
    reg [15:0] expected_accum [0:PE_COUNT-1];
    reg [3:0] expected_fp4 [0:PE_COUNT-1];
    reg [2:0] expected_flags [0:PE_COUNT-1];
    reg [63:0] tmp_a,tmp_w;
    reg [15:0] tmp_accum;
    reg [3:0] tmp_fp4;
    reg [2:0] tmp_flags;
    reg [2047:0] vector_path;

    integer fd,rc,lane,timeout,read_count,notifications,expected_addr;
    integer wait_count;
    reg [1:0] wait_cycles;
    reg [31:0] request_number;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            notifications <= 0;
        else if (control_valid && control_ready)
            notifications <= notifications + 1;
    end

    assign ram_read_data = memory[ram_req_addr];

    matrixflow_fp4_lattice_memory16 #(
        .GRID_W(2),.GRID_H(2),.PE_COUNT(PE_COUNT)
    ) dut (
        .clk(clk),.rst_n(rst_n),
        .start_valid(start_valid),.start_ready(start_ready),
        .activation_base(activation_base),.weight_base(weight_base),
        .ram_req_valid(ram_req_valid),.ram_req_ready(ram_req_ready),
        .ram_req_addr(ram_req_addr),.ram_read_data(ram_read_data),
        .result_valid(result_valid),.result_ready(result_ready),
        .accum_q2(accum_q2),.fp4_result(fp4_result),
        .overflow(overflow),.inexact(inexact),.underflow(underflow),
        .control_valid(control_valid),.control_ready(control_ready),
        .control_node(control_node),.control_state(control_state),
        .done_valid(done_valid),.done_ready(done_ready),
        .done_error(done_error),.busy(busy)
    );

    // Shared-RAM ready generator inserts two wait cycles per 16-bit access.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ram_req_ready <= 1'b0;
            wait_cycles <= 2'd0;
            read_count <= 0;
        end else begin
            if (ram_req_valid && ram_req_ready) begin
                request_number = read_count;
                if ((request_number % 8) < 4)
                    expected_addr = 64 + (request_number / 8) * 4 + (request_number % 8);
                else
                    expected_addr = 128 + (request_number / 8) * 4 + (request_number % 8) - 4;
                if (ram_req_addr !== expected_addr[7:0])
                    $fatal(1,"NPU RAM word address mismatch read=%0d got=%h expected=%h",
                           read_count,ram_req_addr,expected_addr);
                read_count <= read_count + 1;
                ram_req_ready <= 1'b0;
                wait_cycles <= 2'd0;
            end else if (ram_req_valid && !ram_req_ready) begin
                if (wait_cycles == 2'd1) begin
                    ram_req_ready <= 1'b1;
                    wait_cycles <= 2'd0;
                end else begin
                    wait_cycles <= wait_cycles + 1'b1;
                end
            end else begin
                ram_req_ready <= 1'b0;
                wait_cycles <= 2'd0;
            end
        end
    end

    task start_job;
        begin
            @(negedge clk);
            start_valid=1'b1;
            while (!start_ready) @(negedge clk);
            @(posedge clk);
            @(negedge clk);
            start_valid=1'b0;
        end
    endtask

    task wait_for_done;
        begin
            timeout=0;
            while (!done_valid && timeout<10000) begin
                @(negedge clk);
                timeout=timeout+1;
            end
            if (!done_valid) $fatal(1,"CPU-RAM-backed NPU timed out");
        end
    endtask

    initial begin
        for (lane=0;lane<256;lane=lane+1)
            memory[lane]=16'h0000;
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open vector file");

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            rc=$fscanf(fd,"%h %h %h %h %h\n",tmp_a,tmp_w,tmp_accum,tmp_fp4,tmp_flags);
            if (rc!=5) $fatal(1,"malformed memory16 vector PE=%0d",lane);
            expected_accum[lane]=tmp_accum;
            expected_fp4[lane]=tmp_fp4;
            expected_flags[lane]=tmp_flags;
            memory[(ACT_BASE >> 1)+(lane*4)+0]=tmp_a[15:0];
            memory[(ACT_BASE >> 1)+(lane*4)+1]=tmp_a[31:16];
            memory[(ACT_BASE >> 1)+(lane*4)+2]=tmp_a[47:32];
            memory[(ACT_BASE >> 1)+(lane*4)+3]=tmp_a[63:48];
            memory[(WEIGHT_BASE >> 1)+(lane*4)+0]=tmp_w[15:0];
            memory[(WEIGHT_BASE >> 1)+(lane*4)+1]=tmp_w[31:16];
            memory[(WEIGHT_BASE >> 1)+(lane*4)+2]=tmp_w[47:32];
            memory[(WEIGHT_BASE >> 1)+(lane*4)+3]=tmp_w[63:48];
        end
        $fclose(fd);

        repeat(3) @(posedge clk);
        rst_n=1'b1;

        // An out-of-range base must propagate through the width bridge as a
        // load error without issuing any 16-bit RAM access.
        read_count=0;
        activation_base=32'h00000200;
        start_job();
        wait_for_done();
        if (!done_error || read_count!=0)
            $fatal(1,"out-of-range base was not rejected before RAM access");
        done_ready=1;
        @(posedge clk);
        @(negedge clk);
        done_ready=0;

        // Restore valid bases and run a full four-PE batch through the actual
        // 16-bit RAM contract, including wait states and independent outputs.
        activation_base=ACT_BASE;
        weight_base=WEIGHT_BASE;
        read_count=0;
        start_job();

        timeout=0;
        while (result_valid !== {PE_COUNT{1'b1}} && timeout<10000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (result_valid !== {PE_COUNT{1'b1}})
            $fatal(1,"NPU did not produce all memory-backed results");

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            if (accum_q2[16*lane +: 16] !== expected_accum[lane] ||
                fp4_result[4*lane +: 4] !== expected_fp4[lane] ||
                {overflow[lane],inexact[lane],underflow[lane]} !== expected_flags[lane])
                $fatal(1,"NPU memory16 PE%0d numerical mismatch",lane);
        end

        timeout=0;
        while (!control_valid && timeout<1000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!control_valid) $fatal(1,"symbolic control path did not produce an event");

        result_ready={PE_COUNT{1'b1}};
        control_ready=1'b1;
        wait_for_done();
        if (done_error || read_count!=32)
            $fatal(1,"successful RAM-backed batch has error or wrong read count=%0d",read_count);
        if (notifications==0)
            $fatal(1,"symbolic lattice event path was not observed");

        $display("FP4_LATTICE_MEMORY16_2X2_PASS cpu_ram_reads=%0d results=%0d",
                 read_count,PE_COUNT);
        done_ready=1;
        @(posedge clk);
        @(negedge clk);
        $finish;
    end
endmodule
