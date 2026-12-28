`timescale 1ns/1ps
module tb_matrixflow_fp4_node;
    logic clk=0, rst_n=0, in_valid=0;
    logic [3:0] node_id=0, dst_id=4'hF, a=0, b=0, sequence_id=1;
    logic [1:0] opcode=0;
    logic out_valid;
    logic [31:0] packet;
    logic [3:0] result;
    integer nid;
    matrixflow_fp4_node dut(.*);
    always #5 clk=~clk;

    task automatic transact(input logic [3:0] x, input logic [3:0] y,
                            input logic [1:0] op, input logic [3:0] expected);
        begin
            @(negedge clk); a=x; b=y; opcode=op; in_valid=1;
            #1;
            if (result !== expected) $fatal(1,"ALU mismatch op=%0d a=%h b=%h got=%h expected=%h",op,x,y,result,expected);
            @(posedge clk); #1;
            if (!out_valid) $fatal(1,"out_valid not asserted");
            if (packet[31:24] !== 8'hA5) $fatal(1,"bad packet magic");
            if (packet[23:20] !== node_id || packet[19:16] !== 4'hF) $fatal(1,"bad route fields");
            if (packet[15:12] !== op || packet[11:8] !== expected) $fatal(1,"bad packet payload");
            if (packet[7:4] !== (4'hA ^ 4'h5 ^ node_id ^ 4'hF ^ op ^ expected ^ sequence_id))
                $fatal(1,"bad packet checksum");
            $display("MFHW_PACKET=%08h",packet);
            @(negedge clk); in_valid=0;
        end
    endtask

    initial begin
        if (!$value$plusargs("NODE_ID=%d",nid)) nid=0;
        node_id=nid[3:0];
        repeat(2) @(negedge clk); rst_n=1;
        transact(4'hE,4'h5,2'b00,4'h3); // wraparound addition
        transact(4'hA,4'hC,2'b01,4'h6); // XOR
        transact(4'hB,4'h6,2'b10,(4'hB & 4'h6) ^ (4'hB | 4'hC));
        transact(4'h9,4'h3,2'b11,4'h6); // rotate-left nibble (3) XOR 3 = 6
        $display("MATRIXFLOW_RTL_NODE_PASS=%0d",nid);
        $finish;
    end
endmodule
