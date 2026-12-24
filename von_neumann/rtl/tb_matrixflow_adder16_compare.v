`timescale 1ns/1ps
module tb_matrixflow_adder16_compare;
reg [15:0] a,b;
reg carry_in;
wire [15:0] s0,s1,s2,s3;
wire c0,c1,c2,c3;
integer i;
integer seed=32'h4D464144;
reg [31:0] r;
reg [16:0] expected;
matrixflow_adder16_compare #(.LAYOUT(0)) d0(a,b,carry_in,s0,c0);
matrixflow_adder16_compare #(.LAYOUT(1)) d1(a,b,carry_in,s1,c1);
matrixflow_adder16_compare #(.LAYOUT(2)) d2(a,b,carry_in,s2,c2);
matrixflow_adder16_compare #(.LAYOUT(3)) d3(a,b,carry_in,s3,c3);
task check;
input [15:0] x,y;
input ci;
begin
 a=x; b=y; carry_in=ci; expected={1'b0,x}+{1'b0,y}+ci; #1;
 if ({c0,s0}!==expected || {c1,s1}!==expected ||
     {c2,s2}!==expected || {c3,s3}!==expected)
   $fatal(1,"adder mismatch a=%h b=%h ci=%b got=%h/%h/%h/%h expected=%h",
     x,y,ci,{c0,s0},{c1,s1},{c2,s2},{c3,s3},expected);
end
endtask
initial begin
 check(16'h0000,16'h0000,0);
 check(16'hffff,16'h0000,1);
 check(16'hffff,16'h0001,0);
 check(16'h7fff,16'h0000,1);
 check(16'h0fff,16'h0001,0);
 check(16'h5555,16'haaaa,1);
 for(i=0;i<50000;i=i+1) begin
   r=$random(seed); a=r[15:0];
   r=$random(seed); b=r[15:0];
   check(a,b,i[0]);
 end
 $display("PASS: four standalone 16-bit adder topologies match on directed and 50000 deterministic random vectors");
 $finish;
end
endmodule
