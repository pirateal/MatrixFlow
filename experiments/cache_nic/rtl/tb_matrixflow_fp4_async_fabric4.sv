`timescale 1ns/1ps
module tb_matrixflow_fp4_async_fabric4;
    logic in_req, out_ack;
    logic [3:0] opcode, traffic_class, qos, congestion, flags;
    wire in_ack, out_valid, grant, drop, hold_req;
    wire [1:0] route;
    wire [3:0] priority_out, lattice_signature;
    integer i;
    integer errors;

    matrixflow_fp4_async_fabric4 dut (
        .in_req(in_req), .opcode(opcode), .traffic_class(traffic_class),
        .qos(qos), .congestion(congestion), .flags(flags),
        .in_ack(in_ack), .out_valid(out_valid), .grant(grant), .drop(drop),
        .hold_req(hold_req), .route(route), .priority_out(priority_out),
        .lattice_signature(lattice_signature), .out_ack(out_ack)
    );

    initial begin
        in_req=0; out_ack=0;
        opcode=0; traffic_class=0; qos=0; congestion=0; flags=0;
        errors=0;
        for (i=0; i<1000; i=i+1) begin
            opcode = (i*3+1) & 15;
            traffic_class = (i*5+2) & 15;
            qos = (i*7+3) & 15;
            congestion = (i*11+4) & 15;
            flags = (i*13+5) & 15;
            #1;
            in_req=1;
            #1;
            if (!out_valid) begin
                $display("FAIL: fabric valid did not assert at transaction %0d", i);
                errors=errors+1;
            end
            if ((^({grant,drop,hold_req,route,priority_out,lattice_signature})) === 1'bx) begin
                $display("FAIL: unknown output at transaction %0d", i);
                errors=errors+1;
            end
            // Receiver acknowledges only after the testbench settling interval.
            out_ack=1;
            #1;
            if (!in_ack) begin
                $display("FAIL: fabric ack did not assert at transaction %0d", i);
                errors=errors+1;
            end
            in_req=0;
            #1;
            if (in_ack || out_valid) begin
                $display("FAIL: fabric did not return to idle at transaction %0d", i);
                errors=errors+1;
            end
            out_ack=0;
            #1;
        end
        if (errors==0) begin
            $display("MATRIXFLOW_ASYNC_FABRIC4_PASS transactions=1000 nodes=4");
            $finish;
        end else begin
            $display("MATRIXFLOW_ASYNC_FABRIC4_FAIL errors=%0d", errors);
            $fatal(1);
        end
    end
endmodule
