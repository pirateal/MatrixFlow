`timescale 1ns/1ps
module tb_matrixflow_two_layer_recurrent_fp4_4x4;
    reg clk = 0;
    always #5 clk = ~clk;
    reg reset = 1;
    reg start = 0;
    reg [8:0] step_count = 0;
    reg [127:0] initial_state = 0;
    reg ready = 0;
    wire busy, done, error, valid, active_bank;
    wire [31:0] done_mask;
    wire [8:0] steps_completed;
    wire [127:0] result_state;
    integer events = 0;
    integer cycles = 0;

    matrixflow_two_layer_recurrent_fp4_4x4 dut (
        .clk(clk), .reset(reset), .start(start), .step_count(step_count),
        .initial_state(initial_state), .busy(busy), .done(done), .error(error),
        .step_event_valid(valid), .step_event_ready(ready),
        .cell_done_mask(done_mask), .steps_completed(steps_completed),
        .result_state(result_state), .active_bank_debug(active_bank)
    );

    always @(posedge clk) begin
        if (valid && ready) events <= events + 1;
    end

    initial begin
        // A seed: cell 5=4, cell 10=2. B seed: cell 6=2, cell 9=4.
        initial_state[4*5 +: 4] = 4'h4;
        initial_state[4*10 +: 4] = 4'h2;
        initial_state[64 + 4*6 +: 4] = 4'h2;
        initial_state[64 + 4*9 +: 4] = 4'h4;

        repeat (3) @(negedge clk);
        reset = 0;
        @(negedge clk);
        step_count = 9'd8;
        start = 1;
        @(negedge clk);
        start = 0;

        // Hold the first event to prove both layer banks remain uncommitted.
        wait (valid);
        if (done_mask !== 32'hffffffff) $fatal(1, "not all 32 cells completed");
        repeat (3) begin
            @(negedge clk);
            if (!valid || steps_completed != 0 || active_bank != 0)
                $fatal(1, "two-layer state advanced under back-pressure");
        end
        ready = 1;
        wait (done);
        @(negedge clk);
        if (error) $fatal(1, "unexpected controller error");
        if (steps_completed != 8 || events != 8)
            $fatal(1, "wrong completed/accepted event count");
        if (result_state[63:0] !== 64'h7f7276f7e7fffe7f)
            $fatal(1, "layer A mismatch: %h", result_state[63:0]);
        if (result_state[127:64] !== 64'h07267f777ef7f7ff)
            $fatal(1, "layer B mismatch: %h", result_state[127:64]);
        $display("PASS: two-layer recurrent FP4 RTL, 8 timesteps, 32-cell barrier");
        $display("layer A=%h layer B=%h", result_state[63:0], result_state[127:64]);
        $finish;
    end

    initial begin
        repeat (500) @(posedge clk);
        $fatal(1, "timeout waiting for two-layer completion");
    end
endmodule
