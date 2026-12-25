// Self-checking testbench for matrixflow_lattice_tile_4b.
`timescale 1ns/1ps
module tb_matrixflow_lattice_tile_4b;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg in_valid = 1'b0;
    wire in_ready;
    reg [2:0] in_node = 3'd0;
    reg [3:0] in_value = 4'h0;
    wire out_valid;
    reg out_ready = 1'b1;
    wire [2:0] out_node;
    wire [3:0] out_value;
    wire busy;
    wire [4:0] work_pending_debug;
    wire [4:0] notify_pending_debug;
    wire [19:0] state_debug;
    wire [15:0] work_updates;

    reg [19:0] previous_state;
    integer test_node;
    integer test_value;
    integer cycles;
    integer protocol_mode;
    integer saw_old_snapshot;
    integer saw_latest_snapshot;
    reg [3:0] held_value;

    always #5 clk = ~clk;

    matrixflow_lattice_tile_4b dut (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(in_valid),
        .in_ready(in_ready),
        .in_node(in_node),
        .in_value(in_value),
        .out_valid(out_valid),
        .out_ready(out_ready),
        .out_node(out_node),
        .out_value(out_value),
        .busy(busy),
        .work_pending_debug(work_pending_debug),
        .notify_pending_debug(notify_pending_debug),
        .state_debug(state_debug),
        .work_updates(work_updates)
    );

    // The v1 bit-set transition must be monotonic between resets.
    always @(posedge clk) begin
        if (!rst_n) begin
            previous_state <= 20'h00000;
        end else begin
            if ((state_debug & previous_state) !== previous_state)
                $fatal(1, "state lost a previously-set bit: old=%h new=%h",
                       previous_state, state_debug);
            previous_state <= state_debug;
        end
    end

    task reset_tile;
        begin
            in_valid = 1'b0;
            in_node = 3'd0;
            in_value = 4'h0;
            out_ready = 1'b1;
            rst_n = 1'b0;
            repeat (2) @(posedge clk);
            @(negedge clk);
            rst_n = 1'b1;
            @(negedge clk);
        end
    endtask

    task inject_event;
        input [2:0] node_id;
        input [3:0] value;
        begin
            @(negedge clk);
            in_node = node_id;
            in_value = value;
            in_valid = 1'b1;
            while (in_ready !== 1'b1)
                @(negedge clk);
            @(posedge clk);
            #1;
            in_valid = 1'b0;
        end
    endtask

    initial begin
        test_node = 0;
        test_value = 1;
        protocol_mode = 0;
        if ($value$plusargs("node=%d", test_node)) begin end
        if ($value$plusargs("value=%d", test_value)) begin end
        if ($test$plusargs("protocol")) protocol_mode = 1;

        reset_tile();

        if (protocol_mode != 0) begin
            // Invalid node IDs must be back-pressured rather than truncated.
            @(negedge clk);
            in_node = 3'd7;
            #1;
            if (in_ready !== 1'b0)
                $fatal(1, "invalid node ID was incorrectly accepted");

            // The coarse parent first computes SBOX(2 XOR node_id 4)=SBOX(6)=A.
            // Its children then change the parent again, while its first
            // notification is held under back-pressure.
            out_ready = 1'b0;
            inject_event(3'd4, 4'h2);

            cycles = 0;
            while (!(out_valid && out_node == 3'd4) && cycles < 20) begin
                @(negedge clk);
                #1;
                cycles = cycles + 1;
            end
            if (!(out_valid && out_node == 3'd4))
                $fatal(1, "coarse-parent notification was not produced");

            held_value = out_value;
            if (held_value !== 4'hA)
                $fatal(1, "unexpected first coarse-parent snapshot: %h", held_value);

            cycles = 0;
            while (busy && cycles < 200) begin
                @(posedge clk);
                #1;
                cycles = cycles + 1;
            end
            if (busy)
                $fatal(1, "lattice work did not quiesce");
            if (state_debug[19:16] !== 4'hF)
                $fatal(1, "coarse-to-fine feedback result mismatch: %h",
                       state_debug[19:16]);

            if (!out_valid || out_node !== 3'd4 || out_value !== held_value)
                $fatal(1, "stalled output payload changed under back-pressure");

            saw_old_snapshot = 0;
            saw_latest_snapshot = 0;
            @(negedge clk);
            out_ready = 1'b1;
            cycles = 0;
            while ((notify_pending_debug != 5'b00000) && cycles < 100) begin
                @(posedge clk);
                if (out_valid && out_ready && out_node == 3'd4) begin
                    if (out_value == held_value)
                        saw_old_snapshot = 1;
                    if (out_value == state_debug[19:16])
                        saw_latest_snapshot = 1;
                end
                #1;
                cycles = cycles + 1;
            end
            if (notify_pending_debug != 5'b00000)
                $fatal(1, "notification queue did not drain");
            if (!saw_old_snapshot || !saw_latest_snapshot)
                $fatal(1, "dirty notification did not emit old and refreshed snapshots");

            $display("PROTOCOL_PASS updates=%0d final_state=%05h",
                     work_updates, state_debug);
            $finish;
        end

        if (test_node < 0 || test_node > 4 || test_value < 0 || test_value > 15)
            $fatal(1, "node/value plusargs outside supported range");

        inject_event(test_node[2:0], test_value[3:0]);
        cycles = 0;
        while ((busy || notify_pending_debug != 5'b00000) && cycles < 256) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
        end
        if (busy || notify_pending_debug != 5'b00000)
            $fatal(1, "lattice failed to quiesce within 256 cycles");
        $display("RESULT %05h UPDATES %0d", state_debug, work_updates);
        $finish;
    end
endmodule
