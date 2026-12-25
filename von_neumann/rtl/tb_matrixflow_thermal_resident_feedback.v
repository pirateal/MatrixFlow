`timescale 1ns/1ps
module tb_matrixflow_thermal_resident_feedback;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0;
    reg start=0;
    reg [95:0] initial_state_q2=96'd0;
    reg [5:0] step_count=0;
    reg step_event_ready=1;
    wire busy,done,error,step_event_valid;
    wire [5:0] steps_completed;
    wire [95:0] result_state_q2;
    wire [11:0] cell_done_mask;
    wire active_bank_debug;
    integer event_count=0;
    integer i,timeout;

    matrixflow_thermal_resident_feedback dut(
        .clk(clk),.rst_n(rst_n),.start(start),
        .initial_state_q2(initial_state_q2),.step_count(step_count),
        .busy(busy),.done(done),.error(error),
        .step_event_valid(step_event_valid),.step_event_ready(step_event_ready),
        .steps_completed(steps_completed),.result_state_q2(result_state_q2),
        .cell_done_mask(cell_done_mask),.active_bank_debug(active_bank_debug)
    );

    always @(posedge clk)
        if (rst_n && step_event_valid && step_event_ready)
            event_count <= event_count + 1;

    task check_cell;
        input integer index;
        input integer expected;
        begin
            if ($signed(result_state_q2[8*index +: 8]) !== expected) begin
                $display("FAIL cell %0d got Q2=%0d expected Q2=%0d",
                    index,$signed(result_state_q2[8*index +: 8]),expected);
                $fatal(1);
            end
        end
    endtask

    task wait_for_done;
        begin
            timeout=0;
            while (!done && !error && timeout<100) begin
                @(posedge clk);
                timeout=timeout+1;
            end
            if (timeout>=100) $fatal(1,"resident thermal job timed out");
        end
    endtask

    initial begin
        repeat(3) @(posedge clk);
        rst_n=1;
        @(negedge clk);

        // Existing reference starts from 12.0 at cell 5. Q2 stores value*4,
        // so this is 48 and deliberately exceeds the FP4 +/-6 state range.
        initial_state_q2=96'd0;
        initial_state_q2[8*5 +: 8]=8'd48;
        step_count=1;
        start=1;
        @(negedge clk); start=0;
        wait_for_done();
        if (error || steps_completed!=1) $fatal(1,"one-step job status incorrect");
        check_cell(0,0); check_cell(1,6); check_cell(2,0); check_cell(3,0);
        check_cell(4,6); check_cell(5,24); check_cell(6,6); check_cell(7,0);
        check_cell(8,0); check_cell(9,6); check_cell(10,0); check_cell(11,0);

        // One start launches six internal timesteps; expected values are the
        // exact existing FP4 E2M1 reference outputs represented in Q2.
        @(negedge clk);
        step_count=6;
        start=1;
        @(negedge clk); start=0;
        wait_for_done();
        if (error || steps_completed!=6) $fatal(1,"six-step job status incorrect");
        check_cell(0,2); check_cell(1,6); check_cell(2,2); check_cell(3,0);
        check_cell(4,6); check_cell(5,8); check_cell(6,3); check_cell(7,1);
        check_cell(8,2); check_cell(9,6); check_cell(10,2); check_cell(11,0);
        if (event_count!=7) $fatal(1,"expected 7 accepted symbolic step events, got %0d",event_count);
        if (busy || !done || cell_done_mask!=0) $fatal(1,"completion state not clean");

        // Zero steps must be rejected rather than silently doing no work.
        @(negedge clk);
        step_count=0;
        start=1;
        @(negedge clk); start=0;
        #1;
        if (!error || busy || done) $fatal(1,"zero-step request was not rejected");

        $display("PASS: resident thermal feedback one-step, six-step, event and invalid-count tests");
        $finish;
    end
endmodule
