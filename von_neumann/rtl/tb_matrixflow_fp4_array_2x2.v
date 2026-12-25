`timescale 1ns/1ps
module tb_matrixflow_fp4_array_2x2;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg [3:0] req_valid = 0;
    wire [3:0] req_ready;
    reg [255:0] activations = 0, weights = 0;
    wire [3:0] done_valid;
    reg [3:0] done_ready = 0;
    wire [63:0] accum_q2;
    wire [15:0] fp4_result;
    wire [3:0] overflow, inexact, underflow;
    wire event_valid;
    reg event_ready = 0;

    reg [63:0] a0,a1,a2,a3,w0,w1,w2,w3;
    reg [15:0] eacc0,eacc1,eacc2,eacc3;
    reg [3:0] efp0,efp1,efp2,efp3;
    reg [2:0] efl0,efl1,efl2,efl3;
    integer fd, rc, count;
    reg [2047:0] vector_path;

    matrixflow_fp4_array_2x2 dut (
        .clk(clk), .rst_n(rst_n), .req_valid(req_valid), .req_ready(req_ready),
        .activations(activations), .weights(weights),
        .done_valid(done_valid), .done_ready(done_ready),
        .accum_q2(accum_q2), .fp4_result(fp4_result),
        .overflow(overflow), .inexact(inexact), .underflow(underflow),
        .event_valid(event_valid), .event_ready(event_ready)
    );

    task check_results;
        begin
            if (accum_q2[15:0] !== eacc0 || fp4_result[3:0] !== efp0 ||
                {overflow[0],inexact[0],underflow[0]} !== efl0)
                $fatal(1,"PE0 mismatch group=%0d accum=%h/%h fp4=%h/%h flags=%b/%b",count,accum_q2[15:0],eacc0,fp4_result[3:0],efp0,{overflow[0],inexact[0],underflow[0]},efl0);
            if (accum_q2[31:16] !== eacc1 || fp4_result[7:4] !== efp1 ||
                {overflow[1],inexact[1],underflow[1]} !== efl1)
                $fatal(1,"PE1 mismatch at group %0d",count);
            if (accum_q2[47:32] !== eacc2 || fp4_result[11:8] !== efp2 ||
                {overflow[2],inexact[2],underflow[2]} !== efl2)
                $fatal(1,"PE2 mismatch at group %0d",count);
            if (accum_q2[63:48] !== eacc3 || fp4_result[15:12] !== efp3 ||
                {overflow[3],inexact[3],underflow[3]} !== efl3)
                $fatal(1,"PE3 mismatch at group %0d",count);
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
            rc=$fscanf(fd,"%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                a0,w0,eacc0,efp0,efl0, a1,w1,eacc1,efp1,efl1,
                a2,w2,eacc2,efp2,efl2, a3,w3,eacc3,efp3,efl3);
            if (rc==20) begin
                @(negedge clk);
                activations={a3,a2,a1,a0};
                weights={w3,w2,w1,w0};
                req_valid=4'hf;
                done_ready=4'h0;
                event_ready=0;
                #1;
                if (count==0)
                    $display("ARRAY_DEBUG inputs=%h weights=%h pe0_dot_accum=%h pe0_dot_fp4=%h",
                             activations[63:0],weights[63:0],
                             dut.gen_fp4_pe[0].dot.accum_q2,
                             dut.gen_fp4_pe[0].dot.fp4_result);
                if (req_ready !== 4'hf) $fatal(1,"array not ready");
                @(posedge clk);
                @(negedge clk);
                req_valid=0;
                wait(done_valid===4'hf);
                wait(event_valid===1'b1);
                #1;
                check_results();
                // Back-pressure must retain both results and the event.
                repeat(2) begin
                    @(posedge clk); #1;
                    if (done_valid!==4'hf || !event_valid)
                        $fatal(1,"result/event did not remain stable under back-pressure");
                    check_results();
                end
                @(negedge clk);
                done_ready=4'hf;
                event_ready=1;
                @(posedge clk);
                @(negedge clk);
                done_ready=0;
                event_ready=0;
                count=count+1;
            end else if (rc != -1) begin
                $fatal(1,"malformed vector group %0d rc=%0d",count,rc);
            end
        end
        $fclose(fd);
        if (count==0) $fatal(1,"no groups tested");
        $display("FP4_ARRAY_2X2_PASS groups=%0d PEs=%0d",count,count*4);
        $finish;
    end
endmodule
