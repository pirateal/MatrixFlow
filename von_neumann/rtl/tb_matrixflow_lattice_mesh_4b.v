// Parameterized geometry testbench for matrixflow_lattice_mesh_4b.
`timescale 1ns/1ps
module tb_matrixflow_lattice_mesh_4b #(
    parameter integer GRID_W = 2,
    parameter integer GRID_H = 2
);
    localparam integer FINE_COUNT = GRID_W * GRID_H;
    localparam integer NODE_COUNT = FINE_COUNT + 1;
    localparam integer NODE_ID_WIDTH = (NODE_COUNT <= 2) ? 1 : $clog2(NODE_COUNT);

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg in_valid = 1'b0;
    wire in_ready;
    reg [NODE_ID_WIDTH-1:0] in_node = {NODE_ID_WIDTH{1'b0}};
    reg [3:0] in_value = 4'h0;
    wire out_valid;
    reg out_ready = 1'b1;
    wire [NODE_ID_WIDTH-1:0] out_node;
    wire [3:0] out_value;
    wire busy;
    wire [NODE_COUNT-1:0] work_pending_debug;
    wire [NODE_COUNT-1:0] notify_pending_debug;
    wire [4*NODE_COUNT-1:0] state_debug;
    wire [15:0] work_updates;

    reg [4*NODE_COUNT-1:0] previous_state;
    reg [3:0] held_value;
    integer test_node;
    integer test_value;
    integer cycles;

    always #5 clk = ~clk;

    matrixflow_lattice_mesh_4b #(
        .GRID_W(GRID_W),
        .GRID_H(GRID_H)
    ) dut (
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

    always @(posedge clk) begin
        if (!rst_n) begin
            previous_state <= {4*NODE_COUNT{1'b0}};
        end else begin
            if ((state_debug & previous_state) !== previous_state)
                $fatal(1, "non-monotonic state transition");
            previous_state <= state_debug;
        end
    end

    task reset_mesh;
        begin
            in_valid = 1'b0;
            in_node = {NODE_ID_WIDTH{1'b0}};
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
        input integer node_id;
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
        if ($value$plusargs("node=%d", test_node)) begin end
        if ($value$plusargs("value=%d", test_value)) begin end

        reset_mesh();

        if ($test$plusargs("protocol")) begin
            // Both chosen test geometries have an unused encoded node ID.
            in_node = NODE_COUNT;
            #1;
            if (in_ready !== 1'b0)
                $fatal(1, "out-of-range node ID was accepted");

            out_ready = 1'b0;
            inject_event(FINE_COUNT, 4'h2);
            cycles = 0;
            while (busy && cycles < 1024) begin
                @(posedge clk);
                #1;
                cycles = cycles + 1;
            end
            if (busy)
                $fatal(1, "mesh failed to reach quiescence");
            if (!out_valid)
                $fatal(1, "expected at least one output notification");

            held_value = out_value;
            repeat (8) begin
                @(posedge clk);
                #1;
                if (!out_valid || out_node !== FINE_COUNT || out_value !== held_value)
                    $fatal(1, "output payload changed while receiver was stalled");
            end

            @(negedge clk);
            out_ready = 1'b1;
            cycles = 0;
            while (notify_pending_debug != {NODE_COUNT{1'b0}} && cycles < 1024) begin
                @(posedge clk);
                #1;
                cycles = cycles + 1;
            end
            if (notify_pending_debug != {NODE_COUNT{1'b0}})
                $fatal(1, "notification buffers did not drain");
            $display("MESH_PROTOCOL_PASS grid=%0dx%0d updates=%0d",
                     GRID_W, GRID_H, work_updates);
            $finish;
        end

        if (test_node < 0 || test_node >= NODE_COUNT || test_value < 0 || test_value > 15)
            $fatal(1, "node/value plusargs outside supported range");

        inject_event(test_node, test_value[3:0]);
        cycles = 0;
        while ((busy || notify_pending_debug != {NODE_COUNT{1'b0}}) && cycles < 1024) begin
            @(posedge clk);
            #1;
            cycles = cycles + 1;
        end
        if (busy || notify_pending_debug != {NODE_COUNT{1'b0}})
            $fatal(1, "mesh did not quiesce and drain within 1024 cycles");

        $display("MESH_RESULT %0h UPDATES %0d", state_debug, work_updates);
        $finish;
    end
endmodule
