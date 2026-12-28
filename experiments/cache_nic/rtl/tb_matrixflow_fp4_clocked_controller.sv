`timescale 1ns/1ps
module tb_matrixflow_fp4_clocked_controller;
    logic clk=0, rst_n=0, req_valid;
    logic [3:0] opcode, traffic_class, qos, congestion, flags;
    logic out_valid, grant, drop, hold_req;
    logic [1:0] route;
    logic [3:0] priority_out, lattice_signature;
    integer i, errors;
    time start_time, end_time;
    real elapsed_ns, transactions_per_second_model;

    always #5 clk=~clk; // 100 MHz simulation reference clock

    matrixflow_fp4_clocked_controller dut(.*);

    initial begin
        errors=0; req_valid=0;
        repeat(2) @(posedge clk);
        @(negedge clk); rst_n=1;
        start_time=$time;
        for(i=0;i<1000;i=i+1) begin
            req_valid=1'b1;
            opcode=i[3:0];
            traffic_class=(i*3+1)&15;
            qos=(i*7+5)&15;
            congestion=(i*11+2)&15;
            flags=(i*5+9)&15;
            @(posedge clk); #1;
            if(!out_valid) begin
                $display("MISSING_VALID transaction=%0d",i); errors=errors+1;
            end
            @(negedge clk);
        end
        req_valid=0;
        end_time=$time;
        elapsed_ns=end_time-start_time;
        transactions_per_second_model=1000.0/(elapsed_ns*1.0e-9);
        if(errors!=0) $fatal(1,"FAIL errors=%0d",errors);
        $display("MATRIXFLOW_CLOCKED_REFERENCE_PASS transactions=1000 elapsed_ns=%0t clock_hz=100000000 model_txn_per_s=%0.3f",
                 elapsed_ns,transactions_per_second_model);
        $display("NOTE: 100 MHz is a testbench setting, not a measured FPGA timing result.");
        $finish;
    end
endmodule
