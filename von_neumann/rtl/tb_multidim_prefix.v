`timescale 1ns/1ps
module tb_multidim_prefix;
    reg [31:0] a32, b32;
    reg [63:0] a64, b64;
    reg cin32, cin64;
    wire [31:0] sum32;
    wire [63:0] sum64;
    wire cout32, cout64;
    wire [31:0] bk_sum32;
    wire [63:0] bk_sum64;
    wire bk_cout32, bk_cout64;
    reg [32:0] expected32;
    reg [64:0] expected64;
    reg [63:0] state;
    integer i;

    matrixflow_prefix_adder32 dut32(
        .a(a32), .b(b32), .carry_in(cin32), .sum(sum32), .carry_out(cout32)
    );
    matrixflow_prefix_adder64 dut64(
        .a(a64), .b(b64), .carry_in(cin64), .sum(sum64), .carry_out(cout64)
    );
    matrixflow_brent_kung_adder32 bk32(
        .a(a32), .b(b32), .carry_in(cin32), .sum(bk_sum32), .carry_out(bk_cout32)
    );
    matrixflow_brent_kung_adder64 bk64(
        .a(a64), .b(b64), .carry_in(cin64), .sum(bk_sum64), .carry_out(bk_cout64)
    );

    initial begin
        state = 64'h4d6174726978466c;
        for (i = 0; i < 100000; i = i + 1) begin
            state = state * 64'd6364136223846793005 + 64'd1442695040888963407;
            a32 = state[31:0];
            a64 = state;
            state = state * 64'd6364136223846793005 + 64'd1442695040888963407;
            b32 = state[31:0];
            b64 = state;
            cin32 = state[32];
            cin64 = state[63];
            expected32 = {1'b0,a32} + {1'b0,b32} + cin32;
            expected64 = {1'b0,a64} + {1'b0,b64} + cin64;
            #1;
            if ({cout32,sum32} !== expected32) begin
                $display("32-bit mismatch i=%0d a=%h b=%h cin=%b exp=%h got=%b_%h",
                    i,a32,b32,cin32,expected32,cout32,sum32);
                $fatal(1);
            end
            if ({bk_cout32,bk_sum32} !== expected32) begin
                $display("Brent-Kung 32-bit mismatch i=%0d a=%h b=%h cin=%b exp=%h got=%b_%h",
                    i,a32,b32,cin32,expected32,bk_cout32,bk_sum32);
                $fatal(1);
            end
            if ({cout64,sum64} !== expected64) begin
                $display("64-bit mismatch i=%0d a=%h b=%h cin=%b exp=%h got=%b_%h",
                    i,a64,b64,cin64,expected64,cout64,sum64);
                $fatal(1);
            end
            if ({bk_cout64,bk_sum64} !== expected64) begin
                $display("Brent-Kung 64-bit mismatch i=%0d a=%h b=%h cin=%b exp=%h got=%b_%h",
                    i,a64,b64,cin64,expected64,bk_cout64,bk_sum64);
                $fatal(1);
            end
        end
        $display("PASS: Kogge-Stone-style and Brent-Kung group-prefix adders, 32/64-bit, 100000 vectors each");
        $finish;
    end
endmodule
