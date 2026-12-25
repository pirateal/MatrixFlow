`timescale 1ns/1ps
module tb_matrixflow_fp4_lattice_stream_4x3;
    localparam integer GRID_W=4, GRID_H=3, PE_COUNT=12, PE_ID_WIDTH=4, NODE_ID_WIDTH=4;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;
    reg stream_valid=0;
    wire stream_ready;
    reg [PE_ID_WIDTH-1:0] stream_pe=0;
    reg [63:0] stream_activations=0,stream_weights=0;
    wire [PE_COUNT-1:0] result_valid;
    reg [PE_COUNT-1:0] result_ready=0;
    wire [16*PE_COUNT-1:0] accum_q2;
    wire [4*PE_COUNT-1:0] fp4_result;
    wire [PE_COUNT-1:0] overflow,inexact,underflow;
    wire control_valid;
    reg control_ready=0;
    wire [NODE_ID_WIDTH-1:0] control_node;
    wire [3:0] control_state;
    wire batch_done_valid;
    reg batch_done_ready=0;
    wire [15:0] mesh_work_updates;
    wire [PE_COUNT-1:0] loaded_mask_debug;
    wire batch_active_debug;

    reg [15:0] exp_accum[0:PE_COUNT-1];
    reg [3:0] exp_fp4[0:PE_COUNT-1];
    reg [2:0] exp_flags[0:PE_COUNT-1];
    reg [63:0] tmp_a,tmp_w;
    reg [15:0] tmp_acc;
    reg [3:0] tmp_fp;
    reg [2:0] tmp_flags;
    integer fd,rc,batch_count,batch,lane,timeout,notifications;
    reg [2047:0] vector_path;
    reg [PE_COUNT-1:0] seen_result_mask;
    reg [NODE_ID_WIDTH-1:0] held_node;
    reg [3:0] held_state;

    matrixflow_fp4_lattice_stream #(
        .GRID_W(GRID_W),.GRID_H(GRID_H)
    ) dut (
        .clk(clk),.rst_n(rst_n),
        .stream_valid(stream_valid),.stream_ready(stream_ready),
        .stream_pe(stream_pe),
        .stream_activations(stream_activations),.stream_weights(stream_weights),
        .result_valid(result_valid),.result_ready(result_ready),
        .accum_q2(accum_q2),.fp4_result(fp4_result),
        .overflow(overflow),.inexact(inexact),.underflow(underflow),
        .control_valid(control_valid),.control_ready(control_ready),
        .control_node(control_node),.control_state(control_state),
        .batch_done_valid(batch_done_valid),.batch_done_ready(batch_done_ready),
        .mesh_work_updates(mesh_work_updates),
        .loaded_mask_debug(loaded_mask_debug),.batch_active_debug(batch_active_debug)
    );

    task check_result_lane;
        input integer k;
        begin
            if (accum_q2[16*k +: 16]!==exp_accum[k] ||
                fp4_result[4*k +: 4]!==exp_fp4[k] ||
                {overflow[k],inexact[k],underflow[k]}!==exp_flags[k])
                $fatal(1,"streamed 4x3 PE%0d mismatch batch=%0d",k,batch);
        end
    endtask

    initial begin
        notifications=0;
        if (!$value$plusargs("vectors=%s",vector_path))
            $fatal(1,"missing +vectors=<file>");
        if (!$value$plusargs("groups=%d",batch_count))
            $fatal(1,"missing +groups=<count>");
        fd=$fopen(vector_path,"r");
        if (!fd) $fatal(1,"cannot open vector file");
        repeat(2) @(posedge clk);
        rst_n=1;

        for (batch=0;batch<batch_count;batch=batch+1) begin
            seen_result_mask=0;
            for (lane=0;lane<PE_COUNT;lane=lane+1) begin
                rc=$fscanf(fd,"%h %h %h %h %h\n",tmp_a,tmp_w,tmp_acc,tmp_fp,tmp_flags);
                if (rc!=5) $fatal(1,"malformed stream vector batch=%0d lane=%0d",batch,lane);
                exp_accum[lane]=tmp_acc;
                exp_fp4[lane]=tmp_fp;
                exp_flags[lane]=tmp_flags;

                @(negedge clk);
                stream_pe=lane;
                stream_activations=tmp_a;
                stream_weights=tmp_w;
                stream_valid=1;
                #1;
                if (!stream_ready) $fatal(1,"stream input stalled unexpectedly PE=%0d",lane);
                @(posedge clk);
                @(negedge clk);
                stream_valid=0;
                if (loaded_mask_debug[lane]!==1'b1)
                    $fatal(1,"PE%0d vector was not staged",lane);
            end

            if (loaded_mask_debug!=={PE_COUNT{1'b1}})
                $fatal(1,"stream did not stage complete batch %0d",batch);

            timeout=0;
            while (!batch_active_debug && timeout<10) begin
                @(negedge clk);
                timeout=timeout+1;
            end
            if (!batch_active_debug) $fatal(1,"streamed batch failed to launch");

            wait(result_valid=={PE_COUNT{1'b1}});
            #1;
            for (lane=0;lane<PE_COUNT;lane=lane+1)
                check_result_lane(lane);

            // The first notification is deliberately back-pressured to prove
            // that streamed data processing does not disturb the control path.
            if (batch==0) begin
                timeout=0;
                while (!control_valid && timeout<1000) begin
                    @(negedge clk);
                    timeout=timeout+1;
                end
                if (!control_valid) $fatal(1,"streamed mesh produced no notification");
                held_node=control_node;
                held_state=control_state;
                repeat(2) begin
                    @(negedge clk);
                    if (!control_valid || control_node!==held_node || control_state!==held_state)
                        $fatal(1,"streamed mesh output changed under back-pressure");
                end
            end

            result_ready={PE_COUNT{1'b1}};
            control_ready=1;
            timeout=0;
            while (!batch_done_valid && timeout<2000) begin
                @(negedge clk);
                if (result_valid!=={PE_COUNT{1'b0}}) begin
                    for (lane=0;lane<PE_COUNT;lane=lane+1)
                        if (result_valid[lane] && !result_ready[lane])
                            check_result_lane(lane);
                end
                if (control_valid && control_ready) begin
                    if (control_node>PE_COUNT || (^control_state)===1'bx)
                        $fatal(1,"invalid streamed mesh output");
                    notifications=notifications+1;
                end
                timeout=timeout+1;
            end
            if (!batch_done_valid) $fatal(1,"streamed batch failed to drain %0d",batch);
            batch_done_ready=1;
            @(posedge clk);
            @(negedge clk);
            batch_done_ready=0;
            control_ready=0;
            result_ready=0;
        end

        $fclose(fd);
        if (notifications==0 || mesh_work_updates==0)
            $fatal(1,"streamed design did not exercise lattice events");
        $display("FP4_LATTICE_STREAM_4X3_PASS batches=%0d streamed_vectors=%0d notifications=%0d mesh_updates=%0d",
                 batch_count,batch_count*PE_COUNT,notifications,mesh_work_updates);
        $finish;
    end
endmodule
