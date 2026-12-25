`timescale 1ns/1ps
module tb_matrixflow_fp4_lattice_controller_2x2;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;
    reg [3:0] req_valid=0;
    wire [3:0] req_ready;
    reg [255:0] activations,weights;
    wire [3:0] result_valid;
    reg [3:0] result_ready=0;
    wire [63:0] accum_q2;
    wire [15:0] fp4_result;
    wire [3:0] overflow,inexact,underflow;
    wire control_valid;
    reg control_ready=0;
    wire [2:0] control_node;
    wire [3:0] control_state;
    wire batch_done_valid;
    reg batch_done_ready=0;
    wire [15:0] mesh_work_updates;

    reg [63:0] a0,a1,a2,a3,w0,w1,w2,w3;
    reg [15:0] eacc0,eacc1,eacc2,eacc3;
    reg [3:0] efp0,efp1,efp2,efp3;
    reg [2:0] efl0,efl1,efl2,efl3;
    integer fd,rc,count,timeout,notifications;
    reg [2047:0] vector_path;
    reg [2:0] held_node;
    reg [3:0] held_state;

    matrixflow_fp4_lattice_controller_2x2 dut (
        .clk(clk),.rst_n(rst_n),
        .req_valid(req_valid),.req_ready(req_ready),
        .activations(activations),.weights(weights),
        .result_valid(result_valid),.result_ready(result_ready),
        .accum_q2(accum_q2),.fp4_result(fp4_result),
        .overflow(overflow),.inexact(inexact),.underflow(underflow),
        .control_valid(control_valid),.control_ready(control_ready),
        .control_node(control_node),.control_state(control_state),
        .batch_done_valid(batch_done_valid),.batch_done_ready(batch_done_ready),
        .mesh_work_updates(mesh_work_updates)
    );

    task check_results;
        begin
            if (accum_q2[15:0]!==eacc0 || fp4_result[3:0]!==efp0 ||
                {overflow[0],inexact[0],underflow[0]}!==efl0)
                $fatal(1,"controller PE0 mismatch group %0d",count);
            if (accum_q2[31:16]!==eacc1 || fp4_result[7:4]!==efp1 ||
                {overflow[1],inexact[1],underflow[1]}!==efl1)
                $fatal(1,"controller PE1 mismatch group %0d",count);
            if (accum_q2[47:32]!==eacc2 || fp4_result[11:8]!==efp2 ||
                {overflow[2],inexact[2],underflow[2]}!==efl2)
                $fatal(1,"controller PE2 mismatch group %0d",count);
            if (accum_q2[63:48]!==eacc3 || fp4_result[15:12]!==efp3 ||
                {overflow[3],inexact[3],underflow[3]}!==efl3)
                $fatal(1,"controller PE3 mismatch group %0d",count);
        end
    endtask

    initial begin
        count=0;
        notifications=0;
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
                result_ready=0;
                batch_done_ready=0;
                #1;
                if (req_ready!==4'hf) $fatal(1,"controller did not accept full batch");
                @(posedge clk);
                @(negedge clk);
                req_valid=0;
                wait(result_valid===4'hf);
                #1;
                check_results();

                // The mesh must accept each PE completion even while its
                // outward notification channel is back-pressured.
                timeout=0;
                while (!control_valid && timeout<500) begin
                    @(negedge clk);
                    timeout=timeout+1;
                end
                if (!control_valid) begin
                    $display("CTRL_DEBUG dispatched=%b array_done=%b mesh_ready=%b have_dispatch=%b token=%h work_pending=%b notify_pending=%b states=%h updates=%0d",dut.dispatched_mask,dut.array_done_valid,dut.mesh_in_ready,dut.have_dispatch,dut.dispatch_token,dut.mesh_work_pending,dut.mesh_notify_pending,dut.mesh_state_debug,mesh_work_updates);
                    $fatal(1,"no lattice notification for batch %0d",count);
                end
                held_node=control_node;
                held_state=control_state;
                repeat(2) begin
                    @(negedge clk);
                    if (!control_valid || control_node!==held_node ||
                        control_state!==held_state)
                        $fatal(1,"lattice output changed while back-pressured");
                end
                // Numerical results are also held until the external consumer accepts.
                check_results();
                result_ready=4'hf;
                control_ready=1;

                timeout=0;
                while (!batch_done_valid && timeout<1000) begin
                    @(negedge clk);
                    if (control_valid && control_ready) begin
                        if (control_node > 4 || (^control_state)===1'bx)
                            $fatal(1,"invalid symbolic mesh output");
                        notifications=notifications+1;
                    end
                    timeout=timeout+1;
                end
                if (!batch_done_valid)
                    $fatal(1,"controller batch did not drain, group=%0d",count);
                batch_done_ready=1;
                @(posedge clk);
                @(negedge clk);
                batch_done_ready=0;
                control_ready=0;
                count=count+1;
            end else if (rc != -1) begin
                $fatal(1,"malformed controller vector group %0d rc=%0d",count,rc);
            end
        end
        $fclose(fd);
        if (count==0 || notifications==0 || mesh_work_updates==0)
            $fatal(1,"controller integration did not exercise mesh work");
        $display("FP4_LATTICE_CONTROLLER_PASS batches=%0d notifications=%0d mesh_updates=%0d",
                 count,notifications,mesh_work_updates);
        $finish;
    end
endmodule
