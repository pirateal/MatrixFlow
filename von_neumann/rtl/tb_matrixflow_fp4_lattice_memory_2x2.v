\`timescale 1ns/1ps
module tb_matrixflow_fp4_lattice_memory_2x2;
    localparam integer PE_COUNT=4;
    localparam [31:0] ACT_BASE=32'h00000100;
    localparam [31:0] WEIGHT_BASE=32'h00000200;

    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;

    reg start_valid=0;
    wire start_ready;
    wire mem_req_valid;
    wire [31:0] mem_req_addr;
    wire mem_rsp_ready;
    reg mem_rsp_valid=0;
    reg [63:0] mem_rsp_data=0;
    reg mem_rsp_error=0;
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

    reg [63:0] memory [0:1023];
    reg [63:0] expected_a [0:PE_COUNT-1];
    reg [63:0] expected_w [0:PE_COUNT-1];
    reg [15:0] expected_accum [0:PE_COUNT-1];
    reg [3:0] expected_fp4 [0:PE_COUNT-1];
    reg [2:0] expected_flags [0:PE_COUNT-1];

    reg pending;
    reg [31:0] pending_addr;
    integer pending_index;
    integer delay_cycles;
    integer request_count;
    integer fail_response_index;
    integer fd,rc,lane,timeout,notifications;
    reg [63:0] tmp_a,tmp_w;
    reg [15:0] tmp_accum;
    reg [3:0] tmp_fp4;
    reg [2:0] tmp_flags;
    reg [2047:0] vector_path;
    integer expected_addr;

    wire mem_req_ready = 1'b1;

    matrixflow_fp4_lattice_memory #(
        .GRID_W(2),.GRID_H(2),.PE_COUNT(PE_COUNT)
    ) dut (
        .clk(clk),.rst_n(rst_n),
        .start_valid(start_valid),.start_ready(start_ready),
        .activation_base(ACT_BASE),.weight_base(WEIGHT_BASE),
        .mem_req_valid(mem_req_valid),.mem_req_ready(mem_req_ready),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid),.mem_rsp_ready(mem_rsp_ready),
        .mem_rsp_data(mem_rsp_data),.mem_rsp_error(mem_rsp_error),
        .result_valid(result_valid),.result_ready(result_ready),
        .accum_q2(accum_q2),.fp4_result(fp4_result),
        .overflow(overflow),.inexact(inexact),.underflow(underflow),
        .control_valid(control_valid),.control_ready(control_ready),
        .control_node(control_node),.control_state(control_state),
        .done_valid(done_valid),.done_ready(done_ready),
        .done_error(done_error),.busy(busy)
    );

    // One-outstanding-read RAM model with a two-cycle response latency.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending <= 1'b0;
            pending_addr <= 32'b0;
            pending_index <= 0;
            delay_cycles <= 0;
            mem_rsp_valid <= 1'b0;
            mem_rsp_data <= 64'b0;
            mem_rsp_error <= 1'b0;
            request_count <= 0;
        end else begin
            if (mem_rsp_valid && mem_rsp_ready)
                mem_rsp_valid <= 1'b0;

            if (pending && !mem_rsp_valid) begin
                if (delay_cycles > 0) begin
                    delay_cycles <= delay_cycles - 1;
                end else begin
                    mem_rsp_data <= memory[pending_addr >> 3];
                    mem_rsp_error <= (pending_index == fail_response_index);
                    mem_rsp_valid <= 1'b1;
                    pending <= 1'b0;
                end
            end

            if (mem_req_valid && mem_req_ready) begin
                if (pending || mem_rsp_valid)
                    $fatal(1,"memory front end issued overlapping read requests");
                expected_addr = ((request_count / 2) * 8) +
                                ((request_count % 2) ? WEIGHT_BASE : ACT_BASE);
                if (mem_req_addr !== expected_addr[31:0])
                    $fatal(1,"memory address mismatch req=%0d got=%h expected=%h",
                           request_count,mem_req_addr,expected_addr);
                pending <= 1'b1;
                pending_addr <= mem_req_addr;
                pending_index <= request_count;
                delay_cycles <= 1;
                request_count <= request_count + 1;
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
            while (!done_valid && timeout<5000) begin
                @(negedge clk);
                timeout=timeout+1;
            end
            if (!done_valid) $fatal(1,"memory-backed compute operation timed out");
        end
    endtask

    initial begin
        for (lane=0;lane<1024;lane=lane+1)
            memory[lane]=64'b0;
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open vector file");
        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            rc=$fscanf(fd,"%h %h %h %h %h\n",
                       tmp_a,tmp_w,tmp_accum,tmp_fp4,tmp_flags);
            if (rc!=5) $fatal(1,"malformed memory vector PE=%0d",lane);
            expected_a[lane]=tmp_a;
            expected_w[lane]=tmp_w;
            expected_accum[lane]=tmp_accum;
            expected_fp4[lane]=tmp_fp4;
            expected_flags[lane]=tmp_flags;
            memory[(ACT_BASE >> 3)+lane]=tmp_a;
            memory[(WEIGHT_BASE >> 3)+lane]=tmp_w;
        end
        $fclose(fd);

        fail_response_index=2;
        notifications=0;
        repeat(3) @(posedge clk);
        rst_n=1'b1;

        // Force an error after PE0 has been staged. The fabric must flush
        // that incomplete batch so a later clean job can start at PE0.
        request_count=0;
        start_job();
        wait_for_done();
        if (!done_error)
            $fatal(1,"memory error response was not reported");
        if (result_valid !== {PE_COUNT{1'b0}})
            $fatal(1,"failed memory load must not launch partial compute");
        done_ready=1'b1;
        @(posedge clk);
        @(negedge clk);
        done_ready=1'b0;

        // Retry successfully after the error/flush cycle.
        fail_response_index=-1;
        request_count=0;
        start_job();

        timeout=0;
        while (result_valid !== {PE_COUNT{1'b1}} && timeout<5000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (result_valid !== {PE_COUNT{1'b1}})
            $fatal(1,"memory-backed fabric failed to produce every PE result");

        for (lane=0;lane<PE_COUNT;lane=lane+1) begin
            if (accum_q2[16*lane +: 16] !== expected_accum[lane] ||
                fp4_result[4*lane +: 4] !== expected_fp4[lane] ||
                {overflow[lane],inexact[lane],underflow[lane]} !== expected_flags[lane])
                $fatal(1,"memory-backed PE%0d result mismatch",lane);
        end

        if (!busy || done_error)
            $fatal(1,"busy/error status invalid during successful operation");

        // Prove that a blocked notification remains stable, then drain the
        // numerical results and symbolic control events independently.
        timeout=0;
        while (!control_valid && timeout<1000) begin
            @(negedge clk);
            timeout=timeout+1;
        end
        if (!control_valid) $fatal(1,"memory-backed lattice emitted no event");
        begin : hold_check
            reg [2:0] held_node;
            reg [3:0] held_state;
            held_node=control_node;
            held_state=control_state;
            repeat(2) begin
                @(negedge clk);
                if (!control_valid || control_node!==held_node || control_state!==held_state)
                    $fatal(1,"memory-backed control output changed under back-pressure");
            end
        end

        result_ready={PE_COUNT{1'b1}};
        control_ready=1'b1;
        timeout=0;
        while (!done_valid && timeout<5000) begin
            @(negedge clk);
            if (control_valid && control_ready)
                notifications=notifications+1;
            timeout=timeout+1;
        end
        if (!done_valid) $fatal(1,"memory-backed fabric failed to drain");
        if (request_count != 2*PE_COUNT)
            $fatal(1,"wrong memory read count: %0d",request_count);
        if (notifications==0)
            $fatal(1,"no symbolic lattice notifications were consumed");
        if (done_error)
            $fatal(1,"successful memory load reported an error");

        $display("FP4_LATTICE_MEMORY_2X2_PASS reads=%0d results=%0d control_events=%0d",
                 request_count,PE_COUNT,notifications);
        done_ready=1'b1;
        @(posedge clk);
        @(negedge clk);
        $finish;
    end
endmodule
