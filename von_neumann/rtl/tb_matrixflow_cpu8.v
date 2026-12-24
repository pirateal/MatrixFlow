`timescale 1ns/1ps
module tb_matrixflow_cpu8;
  reg clk=0, reset=1;
  wire [7:0] pc_ref, pc_mf;
  wire halt_ref, halt_mf, zero_ref, zero_mf;
  wire we_ref, we_mf;
  wire [2:0] wa_ref, wa_mf;
  wire [7:0] wd_ref, wd_mf;
  integer cycles=0, writes_r3=0, writes_r5=0, writes_r6=0;
  reg saw_bad_r6=0;

  function [15:0] rom(input [7:0] addr);
    begin
      case(addr)
        8'd0: rom={4'h1,3'd1,1'b0,8'd5};       // LDI R1,5
        8'd1: rom={4'h1,3'd2,1'b0,8'd7};       // LDI R2,7
        8'd2: rom={4'h2,3'd3,3'd1,3'd2,3'b0};  // ADD R3,R1,R2
        8'd3: rom={4'h1,3'd4,1'b0,8'd12};      // LDI R4,12
        8'd4: rom={4'h3,3'd5,3'd3,3'd4,3'b0};  // XOR R5,R3,R4 => zero
        8'd5: rom={4'h7,4'b0,8'd7};             // JZ 7
        8'd6: rom={4'h1,3'd6,1'b0,8'hEE};      // must be skipped
        8'd7: rom={4'h1,3'd6,1'b0,8'h42};      // LDI R6,0x42
        8'd8: rom={4'hF,12'b0};                 // HALT
        default: rom={4'hF,12'b0};
      endcase
    end
  endfunction

  wire [15:0] ins_ref=rom(pc_ref);
  wire [15:0] ins_mf=rom(pc_mf);
  matrixflow_cpu8 #(.LAYOUT(0)) conventional(
    .clk(clk),.reset(reset),.instruction(ins_ref),.pc(pc_ref),
    .halted(halt_ref),.zero_flag(zero_ref),
    .debug_write_enable(we_ref),.debug_write_address(wa_ref),.debug_write_data(wd_ref));
  matrixflow_cpu8 #(.LAYOUT(1)) matrixflow(
    .clk(clk),.reset(reset),.instruction(ins_mf),.pc(pc_mf),
    .halted(halt_mf),.zero_flag(zero_mf),
    .debug_write_enable(we_mf),.debug_write_address(wa_mf),.debug_write_data(wd_mf));

  task step;
    reg pre_we;
    reg [2:0] pre_wa;
    reg [7:0] pre_wd;
    begin
      #2;
      if (pc_ref !== pc_mf || ins_ref !== ins_mf ||
          we_ref !== we_mf || wa_ref !== wa_mf || wd_ref !== wd_mf) begin
        $display("FAIL pre-edge mismatch cycle=%0d pc=%02x/%02x ins=%04x/%04x",cycles,pc_ref,pc_mf,ins_ref,ins_mf);
        $fatal(1);
      end
      pre_we=we_ref; pre_wa=wa_ref; pre_wd=wd_ref;
      #3 clk=1; #1;
      if (pc_ref !== pc_mf || halt_ref !== halt_mf || zero_ref !== zero_mf) begin
        $display("FAIL state mismatch cycle=%0d pc=%02x/%02x halt=%b/%b zero=%b/%b",cycles,pc_ref,pc_mf,halt_ref,halt_mf,zero_ref,zero_mf);
        $fatal(1);
      end
      if (pre_we) begin
        if (pre_wa==3'd3) begin writes_r3=writes_r3+1; if(pre_wd!==8'd12) $fatal(1,"R3 expected 12 got %02x",pre_wd); end
        if (pre_wa==3'd5) begin writes_r5=writes_r5+1; if(pre_wd!==8'd0) $fatal(1,"R5 expected 0 got %02x",pre_wd); end
        if (pre_wa==3'd6) begin
          writes_r6=writes_r6+1;
          if(pre_wd==8'hEE) saw_bad_r6=1;
          if(pre_wd!==8'h42) $fatal(1,"R6 expected 42 got %02x",pre_wd);
        end
      end
      #4 clk=0; cycles=cycles+1;
    end
  endtask

  initial begin
    step(); reset=0;
    while (!halt_ref && cycles<20) step();
    if (!halt_ref) $fatal(1,"CPU did not halt");
    if (writes_r3!=1 || writes_r5!=1 || writes_r6!=1 || saw_bad_r6)
      $fatal(1,"unexpected write counts r3=%0d r5=%0d r6=%0d bad=%b",writes_r3,writes_r5,writes_r6,saw_bad_r6);
    if (pc_ref!==8'd8) $fatal(1,"halt PC should remain 8, got %0d",pc_ref);
    step();
    if (pc_ref!==8'd8 || !halt_ref) $fatal(1,"halt state did not hold");
    $display("PASS: both CPU layouts executed LDI/ADD/XOR/JZ/HALT program in %0d cycles",cycles);
    $finish;
  end
endmodule
