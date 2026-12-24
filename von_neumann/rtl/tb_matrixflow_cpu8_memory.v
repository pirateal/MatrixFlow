`timescale 1ns/1ps
module tb_matrixflow_cpu8_memory;
    reg clk=0, reset=1;
    wire [7:0] pc_ref, pc_state_mf, pc_all_mf;
    wire halt_ref, halt_state_mf, halt_all_mf;
    wire zero_ref, zero_state_mf, zero_all_mf;
    wire we_ref, we_state_mf, we_all_mf;
    wire [2:0] wa_ref, wa_state_mf, wa_all_mf;
    wire [7:0] wd_ref, wd_state_mf, wd_all_mf;
    wire mw_ref, mw_state_mf, mw_all_mf;
    wire [3:0] ma_ref, ma_state_mf, ma_all_mf;
    wire [7:0] md_ref, md_state_mf, md_all_mf;
    integer cycles=0, load_r2=0, load_r4=0, xor_r5=0, xor_r7=0;
    integer stores=0;
    reg saw_bad=0;

    function [15:0] rom(input [7:0] addr);
      begin
        case(addr)
          8'd0: rom={4'h1,3'd1,1'b0,8'hA5};       // LDI R1, A5
          8'd1: rom={4'h9,3'd1,5'b0,4'd3};       // STORE R1, [3]
          8'd2: rom={4'h1,3'd1,1'b0,8'h00};      // LDI R1, 0
          8'd3: rom={4'h8,3'd2,5'b0,4'd3};       // LOAD R2, [3]
          8'd4: rom={4'h1,3'd3,1'b0,8'h5A};      // LDI R3, 5A
          8'd5: rom={4'h9,3'd3,5'b0,4'hF};       // STORE R3, [15]
          8'd6: rom={4'h8,3'd4,5'b0,4'hF};       // LOAD R4, [15]
          8'd7: rom={4'h3,3'd5,3'd2,3'd4,3'b0}; // XOR R5,R2,R4 => FF
          8'd8: rom={4'h1,3'd6,1'b0,8'hFF};      // LDI R6, FF
          8'd9: rom={4'h3,3'd7,3'd5,3'd6,3'b0};  // XOR R7,R5,R6 => 0
          8'd10: rom={4'h7,4'b0,8'd12};           // JZ 12
          8'd11: rom={4'h1,3'd6,1'b0,8'hEE};     // must be skipped
          8'd12: rom={4'hF,12'b0};                // HALT
          default: rom={4'hF,12'b0};
        endcase
      end
    endfunction

    wire [15:0] ins_ref=rom(pc_ref);
    wire [15:0] ins_state_mf=rom(pc_state_mf);
    wire [15:0] ins_all_mf=rom(pc_all_mf);

    matrixflow_cpu8 #(.LAYOUT(0),.MEM_LAYOUT(0)) conventional(
      .clk(clk),.reset(reset),.instruction(ins_ref),.pc(pc_ref),
      .halted(halt_ref),.zero_flag(zero_ref),
      .debug_write_enable(we_ref),.debug_write_address(wa_ref),.debug_write_data(wd_ref),
      .debug_mem_write_enable(mw_ref),.debug_mem_address(ma_ref),.debug_mem_write_data(md_ref));

    matrixflow_cpu8 #(.LAYOUT(1),.MEM_LAYOUT(0)) matrixflow_state(
      .clk(clk),.reset(reset),.instruction(ins_state_mf),.pc(pc_state_mf),
      .halted(halt_state_mf),.zero_flag(zero_state_mf),
      .debug_write_enable(we_state_mf),.debug_write_address(wa_state_mf),.debug_write_data(wd_state_mf),
      .debug_mem_write_enable(mw_state_mf),.debug_mem_address(ma_state_mf),.debug_mem_write_data(md_state_mf));

    matrixflow_cpu8 #(.LAYOUT(1),.MEM_LAYOUT(1)) matrixflow_memory(
      .clk(clk),.reset(reset),.instruction(ins_all_mf),.pc(pc_all_mf),
      .halted(halt_all_mf),.zero_flag(zero_all_mf),
      .debug_write_enable(we_all_mf),.debug_write_address(wa_all_mf),.debug_write_data(wd_all_mf),
      .debug_mem_write_enable(mw_all_mf),.debug_mem_address(ma_all_mf),.debug_mem_write_data(md_all_mf));

    task step;
      reg pre_we, pre_mw;
      reg [2:0] pre_wa;
      reg [7:0] pre_wd, pre_md;
      reg [3:0] pre_ma;
      begin
        #2;
        if (pc_ref!==pc_state_mf || pc_ref!==pc_all_mf ||
            ins_ref!==ins_state_mf || ins_ref!==ins_all_mf ||
            we_ref!==we_state_mf || we_ref!==we_all_mf ||
            wa_ref!==wa_state_mf || wa_ref!==wa_all_mf ||
            wd_ref!==wd_state_mf || wd_ref!==wd_all_mf ||
            mw_ref!==mw_state_mf || mw_ref!==mw_all_mf ||
            ma_ref!==ma_state_mf || ma_ref!==ma_all_mf ||
            md_ref!==md_state_mf || md_ref!==md_all_mf)
          begin $display("PRE MISMATCH cycle=%0d pc=%h/%h/%h ins=%h/%h/%h we=%b/%b/%b wa=%d/%d/%d wd=%h/%h/%h mw=%b/%b/%b ma=%h/%h/%h md=%h/%h/%h",cycles,pc_ref,pc_state_mf,pc_all_mf,ins_ref,ins_state_mf,ins_all_mf,we_ref,we_state_mf,we_all_mf,wa_ref,wa_state_mf,wa_all_mf,wd_ref,wd_state_mf,wd_all_mf,mw_ref,mw_state_mf,mw_all_mf,ma_ref,ma_state_mf,ma_all_mf,md_ref,md_state_mf,md_all_mf); $fatal(1,"pre-edge mismatch at cycle %0d",cycles); end
        pre_we=we_ref; pre_wa=wa_ref; pre_wd=wd_ref;
        pre_mw=mw_ref; pre_ma=ma_ref; pre_md=md_ref;
        #3 clk=1; #1;
        if (pc_ref!==pc_state_mf || pc_ref!==pc_all_mf ||
            halt_ref!==halt_state_mf || halt_ref!==halt_all_mf ||
            zero_ref!==zero_state_mf || zero_ref!==zero_all_mf)
          $fatal(1,"state mismatch at cycle %0d",cycles);
        if (pre_mw) begin
          stores=stores+1;
          if ((pre_ma==4'd3 && pre_md!==8'hA5) ||
              (pre_ma==4'hF && pre_md!==8'h5A))
            $fatal(1,"unexpected store addr=%0d data=%02x",pre_ma,pre_md);
        end
        if (pre_we) begin
          if (pre_wa==2) begin load_r2=load_r2+1; if(pre_wd!==8'hA5) $fatal(1,"LOAD R2 expected A5 got %02x",pre_wd); end
          if (pre_wa==4) begin load_r4=load_r4+1; if(pre_wd!==8'h5A) $fatal(1,"LOAD R4 expected 5A got %02x",pre_wd); end
          if (pre_wa==5) begin xor_r5=xor_r5+1; if(pre_wd!==8'hFF) $fatal(1,"XOR R5 expected FF got %02x",pre_wd); end
          if (pre_wa==7) begin xor_r7=xor_r7+1; if(pre_wd!==8'h00) $fatal(1,"XOR R7 expected 00 got %02x",pre_wd); end
          if (pre_wa==6 && pre_wd==8'hEE) saw_bad=1;
        end
        #4 clk=0; cycles=cycles+1;
      end
    endtask

    initial begin
      step(); reset=0;
      while (!halt_ref && cycles<24) step();
      if (!halt_ref) $fatal(1,"CPU did not halt");
      if (stores!=2 || load_r2!=1 || load_r4!=1 || xor_r5!=1 || xor_r7!=1 || saw_bad)
        $fatal(1,"bad instruction results stores=%0d load2=%0d load4=%0d xor5=%0d xor7=%0d bad=%b",stores,load_r2,load_r4,xor_r5,xor_r7,saw_bad);
      if (pc_ref!==8'd12) $fatal(1,"halt PC expected 12 got %0d",pc_ref);
      step();
      if (pc_ref!==8'd12 || !halt_ref) $fatal(1,"HALT did not hold");
      $display("PASS: conventional CPU, MatrixFlow-state CPU, and MatrixFlow-memory CPU passed LOAD/STORE/ALU/branch/HALT in %0d cycles",cycles);
      $finish;
    end
endmodule
