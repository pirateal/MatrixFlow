`timescale 1ns/1ps
module tb_matrixflow_neural_logic_recurrent_4x4;
    reg clk = 0;
    always #5 clk = ~clk;

    reg reset = 1;
    reg start = 0;
    reg [8:0] step_count = 0;
    reg [63:0] initial_state = 0;
    reg step_event_ready = 0;
    wire busy, done, error, step_event_valid;
    wire [15:0] cell_done_mask;
    wire [8:0] steps_completed;
    wire [63:0] result_state;
    wire active_bank_debug;
    integer event_count = 0;
    integer timeout = 0;

    matrixflow_neural_logic_recurrent_4x4 dut (
        .clk(clk), .reset(reset), .start(start), .step_count(step_count),
        .initial_state(initial_state), .busy(busy), .done(done), .error(error),
        .step_event_valid(step_event_valid), .step_event_ready(step_event_ready),
        .cell_done_mask(cell_done_mask), .steps_completed(steps_completed),
        .result_state(result_state), .active_bank_debug(active_bank_debug)
    );

    always @(posedge clk) begin
        if (step_event_valid && step_event_ready)
            event_count <= event_count + 1;
    end

    initial begin
        initial_state[4*5 +: 4] = 4'h4;
        initial_state[4*10 +: 4] = 4'h2;

        repeat (3) @(negedge clk);
        reset = 0;
        step_count = 9'd8;
        start = 1;
        @(negedge clk);
        start = 0;

        // Hold the first completed timestep at the event boundary.
        wait (step_event_valid);
        if (cell_done_mask !== 16'hffff)
            $fatal(1, "all 16 cells must be complete before bank swap");
        if (steps_completed !== 0)
            $fatal(1, "step count advanced before event acknowledgement");
        repeat (3) @(negedge clk);
        if (steps_completed !== 0 || active_bank_debug !== 1'b0)
            $fatal(1, "back-pressure did not hold the old state bank");
        step_event_ready = 1;

        timeout = 0;
        while (!done && timeout < 1000) begin
            @(negedge clk);
            timeout = timeout + 1;
        end
        if (!done) $fatal(1, "recurrent lattice timed out");
        if (busy || error)
            $fatal(1, "recurrent lattice did not complete cleanly");
        if (steps_completed !== 9'd8)
            $fatal(1, "expected 8 completed steps, got %0d", steps_completed);
        if (event_count !== 8)
            $fatal(1, "expected 8 accepted completion events, got %0d", event_count);
        if (result_state !== 64'h776f77df6df0ff07)
            $fatal(1, "final FP4 state mismatch: %016h", result_state);

        $display("NEURAL_LOGIC_RTL_PASS steps=%0d cells=16 events=%0d state=%016h",
                 steps_completed, event_count, result_state);
        $finish;
    end

    initial begin
        #20000;
        $fatal(1, "testbench timeout");
    end
endmodule
