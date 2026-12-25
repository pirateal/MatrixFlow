`timescale 1ns/1ps
module tb_matrixflow_recurrent_fp4_lattice # (parameter integer LAYERS=1);
 reg clk=0; always #5 clk=~clk;
 reg reset=1,start=0,ready=0;
 reg [8:0] step_count=0;
 reg [LAYERS*64-1:0] initial_state=0;
 reg [LAYERS*64-1:0] expected_state=0;
 reg [8*256-1:0] golden_path;
 integer golden_arg,golden_file;
 wire busy,done,error,valid,active_bank;
 wire [LAYERS*16-1:0] done_mask;
 wire [8:0] steps_completed;
 wire [LAYERS*64-1:0] result_state;
 integer events=0,k;
 matrixflow_recurrent_fp4_lattice #(.LAYERS(LAYERS)) dut(
 .clk(clk),.reset(reset),.start(start),.step_count(step_count),
 .initial_state(initial_state),.busy(busy),.done(done),.error(error),
 .step_event_valid(valid),.step_event_ready(ready),.cell_done_mask(done_mask),
 .steps_completed(steps_completed),.result_state(result_state),.active_bank(active_bank));
 always @(posedge clk) if(valid&&ready) events<=events+1;
 initial begin
   golden_arg=$value$plusargs("GOLDEN=%s",golden_path);
   if(!golden_arg) $fatal(1,"missing +GOLDEN=<file> argument");
   golden_file=$fopen(golden_path,"r");
   if(!golden_file) $fatal(1,"cannot open golden vector file");
   if($fscanf(golden_file,"%h",expected_state)!=1) $fatal(1,"cannot parse golden vector");
   $fclose(golden_file);
   initial_state[4*5 +:4]=4'h4;
   initial_state[4*10+:4]=4'h2;
   if(LAYERS>1) begin
     initial_state[64+4*6 +:4]=4'h2;
     initial_state[64+4*9 +:4]=4'h4;
   end
   if(LAYERS>2) begin
     initial_state[128+4*3 +:4]=4'h6;
     initial_state[128+4*12+:4]=4'h1;
   end
   if(LAYERS>3) begin
     initial_state[192+4*0 +:4]=4'h3;
     initial_state[192+4*15+:4]=4'h5;
   end
   repeat(3) @(negedge clk); reset=0;
   @(negedge clk); step_count=8; start=1;
   @(negedge clk); start=0;
   wait(valid); #1;
   if(done_mask!=={LAYERS*16{1'b1}}) $fatal(1,"completion mask incomplete");
   repeat(3) begin @(negedge clk); if(!valid||steps_completed!=0||active_bank!=0) $fatal(1,"state advanced under back-pressure"); end
   ready=1; wait(done); @(negedge clk);
   if(error||steps_completed!=8||events!=8) $fatal(1,"bad completion");
   if(result_state!==expected_state) $fatal(1,"golden mismatch layers=%0d expected=%h actual=%h",LAYERS,expected_state,result_state);
   $display("PASS: layers=%0d cells=%0d steps=8 events=%0d",LAYERS,LAYERS*16,events);
   $finish;
 end
 initial begin repeat(500) @(posedge clk); $fatal(1,"timeout"); end
endmodule
