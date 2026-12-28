`timescale 1ns/1ps
module tb_matrixflow_fp4_async_handshake;
    logic in_req, out_ack;
    logic [3:0] opcode, traffic_class, qos, congestion, flags;
    logic in_ack, out_valid, grant, drop, hold_req;
    logic [1:0] route;
    logic [3:0] priority_out, lattice_signature;
    integer i, errors;
    time start_time, end_time;
    real elapsed_ns, transactions_per_second_model;

    matrixflow_fp4_async_handshake dut(.*);

    task automatic transact(input integer n);
        begin
            // Data is presented before request and held throughout the
            // complete four-phase handshake.
            opcode=n[3:0];
            traffic_class=(n*3+1) & 15;
            qos=(n*7+5) & 15;
            congestion=(n*11+2) & 15;
            flags=(n*5+9) & 15;
            #1; // testbench settling allowance; not a hardware delay claim
            in_req=1'b1;
            #1;
            if (!out_valid || in_ack) begin
                $display("BAD request phase n=%0d",n); errors=errors+1;
            end
            // Consumer acknowledges only after observing stable outputs.
            out_ack=1'b1;
            #1;
            if (!in_ack || !out_valid) begin
                $display("BAD acknowledge phase n=%0d",n); errors=errors+1;
            end
            in_req=1'b0;
            #1;
            if (in_ack || out_valid) begin
                $display("BAD return-to-zero phase n=%0d",n); errors=errors+1;
            end
            out_ack=1'b0;
            #1;
            if (in_ack || out_valid) begin
                $display("BAD idle phase n=%0d",n); errors=errors+1;
            end
        end
    endtask

    initial begin
        in_req=0; out_ack=0; errors=0;
        #1;
        start_time=$time;
        for(i=0;i<1000;i=i+1) transact(i);
        end_time=$time;
        elapsed_ns=end_time-start_time;
        transactions_per_second_model=1000.0/(elapsed_ns*1.0e-9);
        if(errors!=0) $fatal(1,"FAIL errors=%0d",errors);
        $display("MATRIXFLOW_ASYNC_HANDSHAKE_PASS transactions=1000 elapsed_ns=%0t testbench_model_txn_per_s=%0.3f",
                 elapsed_ns,transactions_per_second_model);
        $display("NOTE: simulated delay is stimulus/consumer allowance, not silicon timing.");
        $finish;
    end
endmodule
