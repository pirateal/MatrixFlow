`timescale 1ns/1ps
module tb_matrixflow_fp4_async_tile;
    reg reset_n = 1'b0;
    reg [3:0] left_data = 0, top_data = 0;
    reg left_req = 0, top_req = 0, out_ack = 0;
    wire left_ack, top_ack, out_req;
    wire [3:0] out_data;
    integer a, b, transactions;
    reg [3:0] expected;

    matrixflow_fp4_async_tile dut (
        .reset_n(reset_n),
        .left_data(left_data), .left_req(left_req), .left_ack(left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(top_ack),
        .out_data(out_data), .out_req(out_req), .out_ack(out_ack)
    );

    task automatic transact(input integer av, input integer bv);
        begin
            left_data = av[3:0];
            top_data = bv[3:0];
            // Alternate arrival order to exercise rendezvous behaviour.
            if ((av ^ bv) & 1) begin
                left_req = 1'b1; #1;
                top_req = 1'b1;
            end else begin
                top_req = 1'b1; #1;
                left_req = 1'b1;
            end
            wait (out_req === 1'b1);
            expected = (av + bv + (((av ^ bv) >> 1)) + 1) & 15;
            #1;
            if (out_data !== expected)
                $fatal(1, "data mismatch a=%0d b=%0d got=%0d expected=%0d",
                       av, bv, out_data, expected);
            out_ack = 1'b1;
            wait (left_ack === 1'b1 && top_ack === 1'b1);
            #1;
            left_req = 1'b0;
            top_req = 1'b0;
            out_ack = 1'b0;
            wait (out_req === 1'b0);
            #1;
            transactions = transactions + 1;
        end
    endtask

    initial begin
        transactions = 0;
        #2 reset_n = 1'b1;
        for (a = 0; a < 16; a = a + 1)
            for (b = 0; b < 16; b = b + 1)
                transact(a, b);
        if (transactions != 256)
            $fatal(1, "transaction count mismatch: %0d", transactions);
        $display("PASS: %0d FP4 input pairs; asynchronous four-phase handshake; no clock", transactions);
        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "timeout waiting for asynchronous handshake");
    end
endmodule
