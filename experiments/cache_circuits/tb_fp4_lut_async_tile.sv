`timescale 1ns/1ps
module tb_matrixflow_fp4_lut_async_tile;
    reg reset_n = 1'b0;
    reg [3:0] left_data = 0, top_data = 0;
    reg left_req = 0, top_req = 0;
    wire [3:0] nl_out, xor_out;
    wire nl_req, xor_req;
    wire nl_left_ack, nl_top_ack, xor_left_ack, xor_top_ack;
    reg nl_sink_ack = 0, xor_sink_ack = 0;
    integer a, b, transactions;

    matrixflow_fp4_lut_async_tile dut_nl (
        .reset_n(reset_n),
        .left_data(left_data), .left_req(left_req), .left_ack(nl_left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(nl_top_ack),
        .out_data(nl_out), .out_req(nl_req), .out_ack(nl_sink_ack)
    );

    matrixflow_fp4_lut_async_tile #(
        .LOGIC_TABLE(1024'h852ed0792f847adf51e8378a1da47bce2ea6579fc88479fde86468ece86468ecd356eaa5fd340c8b0778a956c334ed9a789ea5431274cfa99afc56301274deb821cefc11cba41677fd88d322b94417668a863377a4645555444444444444444477760ecd11542023ab98cdfe67540132dcfe89ab76542301fedcba9876543210)
    ) dut_xor_mix (
        .reset_n(reset_n),
        .left_data(left_data), .left_req(left_req), .left_ack(xor_left_ack),
        .top_data(top_data), .top_req(top_req), .top_ack(xor_top_ack),
        .out_data(xor_out), .out_req(xor_req), .out_ack(xor_sink_ack)
    );

    task automatic run_pair(input integer av, input integer bv);
        integer stall, expected_nl, expected_xor, pause;
        begin
            left_data = av & 15;
            top_data  = bv & 15;

            // Alternate which input arrives first.
            if ((av ^ bv) & 1) begin
                left_req = 1'b1; #1; top_req = 1'b1;
            end else begin
                top_req = 1'b1; #1; left_req = 1'b1;
            end

            wait (nl_req === 1'b1 && xor_req === 1'b1);
            expected_nl  = (av + bv + ((av ^ bv) >> 1) + 1) & 15;
            expected_xor = ((av ^ bv) ^ ((av * bv) >> 2)) & 15;
            pause = ((av + 3*bv) % 5) + 1;

            // Hold both sinks off. Both programmed logic tables must preserve
            // their outputs and withhold upstream acknowledgements.
            for (stall=0; stall<pause; stall=stall+1) begin
                #1;
                if (nl_req !== 1'b1 || xor_req !== 1'b1 ||
                    nl_out !== expected_nl[3:0] || xor_out !== expected_xor[3:0])
                    $fatal(1, "lookup output changed under backpressure for %0d,%0d", av,bv);
                if (nl_left_ack || nl_top_ack || xor_left_ack || xor_top_ack)
                    $fatal(1, "lookup tile acknowledged before sink acceptance");
            end

            nl_sink_ack = 1'b1;
            xor_sink_ack = 1'b1;
            wait (nl_left_ack && nl_top_ack && xor_left_ack && xor_top_ack);
            #1;
            left_req = 1'b0; top_req = 1'b0;
            nl_sink_ack = 1'b0; xor_sink_ack = 1'b0;
            wait (nl_req === 1'b0 && xor_req === 1'b0);
            wait (!nl_left_ack && !nl_top_ack && !xor_left_ack && !xor_top_ack);
            #1;
            transactions = transactions + 1;
        end
    endtask

    initial begin
        transactions = 0;
        #2 reset_n = 1'b1;
        for (a=0; a<16; a=a+1)
            for (b=0; b<16; b=b+1)
                run_pair(a,b);
        if (transactions != 256)
            $fatal(1, "transaction count mismatch: %0d", transactions);
        $display("PASS: 256 FP4 pairs across two distinct 1-Kibit truth tables; async handshake; backpressure; no clock");
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "timeout: possible lookup tile handshake deadlock");
    end
endmodule
