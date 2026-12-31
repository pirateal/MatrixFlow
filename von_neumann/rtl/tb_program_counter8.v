`timescale 1ns/1ps
module tb_program_counter8;
 reg clk=0, reset=0, load=0, enable=0; reg [7:0] load_value=0;
 wire [7:0] pc_ref, pc_mf; integer cycle; reg [31:0] seed;
 conventional_program_counter8 ref_pc(clk,reset,load,enable,load_value,pc_ref);
 matrixflow_program_counter8 mf_pc(clk,reset,load,enable,load_value,pc_mf);
 task tick; begin #5 clk=1; #1; if(pc_ref !== pc_mf) begin $display("FAIL cycle=%0d conventional=%02x matrixflow=%02x",cycle,pc_ref,pc_mf); $fatal(1); end #4 clk=0; end endtask
 initial begin
  cycle=0; reset=1; tick(); reset=0; load=1; load_value=8'hFE; tick(); load=0;
  enable=1; tick(); tick(); enable=0; tick();
  load=1; enable=1; load_value=8'hA7; tick(); load=0; reset=1; tick(); reset=0;
  seed=32'h4D465043;
  for(cycle=0;cycle<10000;cycle=cycle+1) begin
   seed=seed*32'd1664525+32'd1013904223; reset=(seed[31:28]==4'h0); load=(seed[27:24]==4'h1); enable=seed[23]; load_value=seed[15:8]; tick();
  end
  $display("PASS: conventional and MatrixFlow PC8 equivalent for directed and 10000 random cycles"); $finish;
 end
endmodule
