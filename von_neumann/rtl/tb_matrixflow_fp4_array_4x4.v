`timescale 1ns/1ps
module tb_matrixflow_fp4_array_4x4;
    localparam integer PE_COUNT = 16;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg [PE_COUNT-1:0] req_valid = 0;
    wire [PE_COUNT-1:0] req_ready;
    reg [64*PE_COUNT-1:0] activations, weights;
    wire [PE_COUNT-1:0] done_valid;
    reg [PE_COUNT-1:0] done_ready = 0;
    wire [16*PE_COUNT-1:0] accum_q2;
    wire [4*PE_COUNT-1:0] fp4_result;
    wire [PE_COUNT-1:0] overflow, inexact, underflow;
    wire event_valid;
    reg event_ready = 0;

    reg [15:0] exp_accum [0:PE_COUNT-1];
    reg [3:0] exp_fp4 [0:PE_COUNT-1];
    reg [2:0] exp_flags [0:PE_COUNT-1];
    reg [63:0] tmp_a, tmp_w;
    reg [15:0] tmp_acc;
    reg [3:0] tmp_fp;
    reg [2:0] tmp_flags;
    integer fd, rc, count, lane, hold_cycle;
    reg [2047:0] vector_path;

    matrixflow_fp4_lattice_array #(.GRID_W(4), .GRID_H(4)) dut (
        .clk(clk), .rst_n(rst_n), .req_valid(req_valid), .req_ready(req_ready),
        .activations(activations), .weights(weights),
        .done_valid(done_valid), .done_ready(done_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .event_valid(event_valid), .event_ready(event_ready)
    );

    task check_results;
        integer k;
        begin
            for (k=0; k<PE_COUNT; k=k+1) begin
                if (accum_q2[16*k +: 16] !== exp_accum[k] ||
                    fp4_result[4*k +: 4] !== exp_fp4[k] ||
                    {overflow[k],inexact[k],underflow[k]} !== exp_flags[k])
                    $fatal(1,"PE%0d mismatch group=%0d accum=%h/%h fp4=%h/%h flags=%b/%b",
                           k,count,accum_q2[16*k +: 16],exp_accum[k],
                           fp4_result[4*k +: 4],exp_fp4[k],
                           {overflow[k],inexact[k],underflow[k]},exp_flags[k]);
            end
        end
    endtask

    initial begin
        count=0;
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open vector file");
        repeat(2) @(posedge clk);
        rst_n=1;
        while (!$feof(fd)) begin
            for (lane=0; lane<PE_COUNT; lane=lane+1) begin
                rc=$fscanf(fd,"%h %h %h %h %h\n",tmp_a,tmp_w,tmp_acc,tmp_fp,tmp_flags);
                if (rc==5) begin
                    activations[64*lane +: 64]=tmp_a;
                    weights[64*lane +: 64]=tmp_w;
                    exp_accum[lane]=tmp_acc;
                    exp_fp4[lane]=tmp_fp;
                    exp_flags[lane]=tmp_flags;
                end else if ((lane==0) && (rc==-1)) begin
                    // Clean EOF before a new group.
                end else begin
                    $fatal(1,"malformed 4x4 vector group %0d lane %0d rc=%0d",count,lane,rc);
                end
            end
            if (rc==5) begin
                @(negedge clk);
                req_valid={PE_COUNT{1'b1}};
                done_ready={PE_COUNT{1'b0}};
                event_ready=0;
                #1;
                if (req_ready !== {PE_COUNT{1'b1}})
                    $fatal(1,"4x4 array not ready for group %0d",count);
                @(posedge clk);
                @(negedge clk);
                req_valid=0;
                wait(done_valid=={PE_COUNT{1'b1}});
                wait(event_valid===1'b1);
                #1;
                check_results();
                for (hold_cycle=0; hold_cycle<2; hold_cycle=hold_cycle+1) begin
                    @(posedge clk); #1;
                    if (done_valid!=={PE_COUNT{1'b1}} || !event_valid)
                        $fatal(1,"4x4 result/event lost under back-pressure");
                    check_results();
                end
                @(negedge clk);
                done_ready={PE_COUNT{1'b1}};
                event_ready=1;
                @(posedge clk);
                @(negedge clk);
                done_ready=0;
                event_ready=0;
                count=count+1;
            end
        end
        $fclose(fd);
        if (count==0) $fatal(1,"no 4x4 groups tested");
        $display("FP4_ARRAY_4X4_PASS groups=%0d PEs=%0d",count,count*PE_COUNT);
        $finish;
    end
endmodule
