`timescale 1ns/1ps
module tb_matrixflow_fp4_async_array_2x2;
    reg reset_n = 1'b0;

    reg [3:0] left0_data = 0, top0_data = 0;
    reg [3:0] left1_data = 0, top1_data = 0;
    reg left0_req = 0, top0_req = 0, left1_req = 0, top1_req = 0;
    wire left0_ack, top0_ack, left1_ack, top1_ack;
    wire [3:0] sink_data;
    wire sink_req;
    reg sink_ack = 0;

    integer a, b, c, d, phase, transactions;
    reg [3:0] v00, v01, v10, expected;

    matrixflow_fp4_async_array_2x2 dut (
        .reset_n(reset_n),
        .left0_data(left0_data), .left0_req(left0_req), .left0_ack(left0_ack),
        .top0_data(top0_data), .top0_req(top0_req), .top0_ack(top0_ack),
        .left1_data(left1_data), .left1_req(left1_req), .left1_ack(left1_ack),
        .top1_data(top1_data), .top1_req(top1_req), .top1_ack(top1_ack),
        .sink_data(sink_data), .sink_req(sink_req), .sink_ack(sink_ack)
    );

    function [3:0] fp4_fn(input [3:0] x, input [3:0] y);
        begin
            fp4_fn = (x + y + ((x ^ y) >> 1) + 4'd1) & 4'hf;
        end
    endfunction

    task automatic run_one(
        input integer p_left0,
        input integer p_top0,
        input integer p_left1,
        input integer p_top1,
        input integer arrival_phase
    );
        integer stall;
        begin
            left0_data = p_left0 & 15;
            top0_data  = p_top0 & 15;
            left1_data = p_left1 & 15;
            top1_data  = p_top1 & 15;

            // Four permutations exercise independent input arrival order.
            case (arrival_phase & 3)
                0: begin left0_req=1; #1; top1_req=1; #1; top0_req=1; #1; left1_req=1; end
                1: begin top0_req=1; #1; left1_req=1; #1; left0_req=1; #1; top1_req=1; end
                2: begin left1_req=1; #1; top1_req=1; #1; left0_req=1; #1; top0_req=1; end
                3: begin top1_req=1; #1; left0_req=1; #1; left1_req=1; #1; top0_req=1; end
            endcase

            wait (sink_req === 1'b1);

            v00 = fp4_fn(left0_data, top0_data);
            v01 = fp4_fn(v00, top1_data);
            v10 = fp4_fn(left1_data, v00);
            expected = fp4_fn(v10, v01);

            // Hold the sink off for 1..7 time units. The result must remain
            // stable and no boundary source may be acknowledged early.
            for (stall=0; stall<((arrival_phase % 7)+1); stall=stall+1) begin
                #1;
                if (sink_req !== 1'b1 || sink_data !== expected)
                    $fatal(1, "result/request changed under sink backpressure");
                if (left0_ack || top0_ack || left1_ack || top1_ack)
                    $fatal(1, "upstream acknowledgement escaped before sink acceptance");
            end

            // Sink accepts the final result. Backpressure propagates upstream
            // through both branches and the fork/join acknowledgement.
            sink_ack = 1'b1;
            wait (left0_ack && top0_ack && left1_ack && top1_ack);
            #1;
            left0_req=0; top0_req=0; left1_req=0; top1_req=0;
            sink_ack=0;

            wait (sink_req === 1'b0);
            wait (!left0_ack && !top0_ack && !left1_ack && !top1_ack);
            #1;
            transactions = transactions + 1;
        end
    endtask

    initial begin
        transactions = 0;
        #2 reset_n = 1'b1;
        phase = 0;
        for (a=0; a<16; a=a+1)
          for (b=0; b<16; b=b+1)
            for (c=0; c<16; c=c+1)
              for (d=0; d<16; d=d+1) begin
                run_one(a,b,c,d,phase);
                phase = phase + 1;
              end

        if (transactions != 65536)
            $fatal(1, "transaction count mismatch: %0d", transactions);
        $display("PASS: 65536 boundary combinations; 4-tile asynchronous network; fork/join backpressure; no clock");
        $finish;
    end

    initial begin
        #10000000;
        $fatal(1, "timeout: possible asynchronous network deadlock");
    end
endmodule
