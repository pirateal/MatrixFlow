`timescale 1ns/1ps
module tb_matrixflow_cpu8_banked;
  reg clk=0, reset=1;
  wire [7:0] pc_ref, pc_mf_word, pc_mf_plane;
  wire halt_ref, halt_mf_word, halt_mf_plane;
  wire zero_ref, zero_mf_word, zero_mf_plane;
  wire we_ref, we_mf_word, we_mf_plane;
  wire [2:0] wa_ref, wa_mf_word, wa_mf_plane;
  wire [7:0] wd_ref, wd_mf_word, wd_mf_plane;
  wire mw_ref, mw_mf_word, mw_mf_plane;
  wire [5:0] ma_ref, ma_mf_word, ma_mf_plane;
  wire [7:0] md_ref, md_mf_word, md_mf_plane;
  integer cycles=0, stores=0, load_r5=0, load_r6=0, xor_r7=0;
  reg bad_branch=0;

  function [15:0] rom(input [7:0] a);
    begin
      case(a)
        0: rom={4'h1,3'd1,1'b0,8'h03}; // R1 = banked address 3
        1: rom={4'h1,3'd2,1'b0,8'hA5}; // R2 = A5
        2: rom={4'hB,3'd2,3'd1,6'b0};  // STORER R2,[R1] => bank0 word3
        3: rom={4'h1,3'd2,1'b0,8'h00};
        4: rom={4'hA,3'd5,3'd1,6'b0};  // LOADR R5,[R1] => A5
        5: rom={4'h1,3'd1,1'b0,8'h30}; // R1 = address 48 (bank3 word0)
        6: rom={4'h1,3'd2,1'b0,8'h5A};
        7: rom={4'hB,3'd2,3'd1,6'b0};  // store bank3 word0
        8: rom={4'h1,3'd2,1'b0,8'h00};
        9: rom={4'hA,3'd6,3'd1,6'b0};  // load bank3 word0 => 5A
        10: rom={4'h3,3'd7,3'd5,3'd6,3'b0}; // XOR => FF
        11: rom={4'h1,3'd3,1'b0,8'hFF};
        12: rom={4'h3,3'd4,3'd7,3'd3,3'b0}; // XOR => 00
        13: rom={4'h7,4'b0,8'd15}; // JZ 15
        14: rom={4'h1,3'd4,1'b0,8'hEE}; // must skip
        15: rom={4'hF,12'b0};
        default: rom={4'hF,12'b0};
      endcase
    end
  endfunction

  wire [15:0] i_ref=rom(pc_ref), i_mf_word=rom(pc_mf_word), i_mf_plane=rom(pc_mf_plane);
  matrixflow_cpu8 #(.LAYOUT(0),.MEM_LAYOUT(0),.MEM_BANKED(1)) cpu_ref(
    .clk(clk),.reset(reset),.instruction(i_ref),.pc(pc_ref),.halted(halt_ref),.zero_flag(zero_ref),
    .debug_write_enable(we_ref),.debug_write_address(wa_ref),.debug_write_data(wd_ref),
    .debug_mem_write_enable(mw_ref),.debug_mem_address(),.debug_mem_write_data(md_ref),
    .debug_mem_bank_address(ma_ref));
  matrixflow_cpu8 #(.LAYOUT(1),.MEM_LAYOUT(0),.MEM_BANKED(1)) cpu_mf_word(
    .clk(clk),.reset(reset),.instruction(i_mf_word),.pc(pc_mf_word),.halted(halt_mf_word),.zero_flag(zero_mf_word),
    .debug_write_enable(we_mf_word),.debug_write_address(wa_mf_word),.debug_write_data(wd_mf_word),
    .debug_mem_write_enable(mw_mf_word),.debug_mem_address(),.debug_mem_write_data(md_mf_word),
    .debug_mem_bank_address(ma_mf_word));
  matrixflow_cpu8 #(.LAYOUT(1),.MEM_LAYOUT(1),.MEM_BANKED(1)) cpu_mf_plane(
    .clk(clk),.reset(reset),.instruction(i_mf_plane),.pc(pc_mf_plane),.halted(halt_mf_plane),.zero_flag(zero_mf_plane),
    .debug_write_enable(we_mf_plane),.debug_write_address(wa_mf_plane),.debug_write_data(wd_mf_plane),
    .debug_mem_write_enable(mw_mf_plane),.debug_mem_address(),.debug_mem_write_data(md_mf_plane),
    .debug_mem_bank_address(ma_mf_plane));

  task step;
    reg pre_we, pre_mw;
    reg [2:0] pre_wa;
    reg [7:0] pre_wd, pre_md;
    reg [5:0] pre_ma;
    begin
      #2;
      if (pc_ref!==pc_mf_word || pc_ref!==pc_mf_plane ||
          we_ref!==we_mf_word || we_ref!==we_mf_plane ||
          wa_ref!==wa_mf_word || wa_ref!==wa_mf_plane ||
          wd_ref!==wd_mf_word || wd_ref!==wd_mf_plane ||
          mw_ref!==mw_mf_word || mw_ref!==mw_mf_plane ||
          ma_ref!==ma_mf_word || ma_ref!==ma_mf_plane ||
          md_ref!==md_mf_word || md_ref!==md_mf_plane)
        $fatal(1,"pre-edge CPU/bus mismatch at cycle %0d pc=%0d",cycles,pc_ref);
      pre_we=we_ref; pre_wa=wa_ref; pre_wd=wd_ref;
      pre_mw=mw_ref; pre_ma=ma_ref; pre_md=md_ref;
      #3 clk=1; #1;
      if (pc_ref!==pc_mf_word || pc_ref!==pc_mf_plane ||
          halt_ref!==halt_mf_word || halt_ref!==halt_mf_plane ||
          zero_ref!==zero_mf_word || zero_ref!==zero_mf_plane)
        $fatal(1,"state mismatch at cycle %0d",cycles);
      if (pre_mw) begin
        stores=stores+1;
        if ((pre_ma==6'd3 && pre_md!==8'hA5) ||
            (pre_ma==6'd48 && pre_md!==8'h5A))
          $fatal(1,"bad indirect store address=%0d data=%02x",pre_ma,pre_md);
      end
      if (pre_we) begin
        if (pre_wa==5) begin load_r5=load_r5+1; if(pre_wd!==8'hA5) $fatal(1,"LOADR R5 expected A5 got %02x",pre_wd); end
        if (pre_wa==6) begin load_r6=load_r6+1; if(pre_wd!==8'h5A) $fatal(1,"LOADR R6 expected 5A got %02x",pre_wd); end
        if (pre_wa==7 && pre_wd!==8'hFF) $fatal(1,"XOR R7 expected FF got %02x",pre_wd);
        if (pre_wa==4 && pre_wd==8'hEE) bad_branch=1;
        if (pre_wa==4 && pre_wd==8'h00) xor_r7=xor_r7+1;
      end
      #4 clk=0; cycles=cycles+1;
    end
  endtask

  initial begin
    step(); reset=0;
    while(!halt_ref && cycles<30) step();
    if(!halt_ref || pc_ref!==8'd15) $fatal(1,"CPU did not halt at expected PC");
    if(stores!=2 || load_r5!=1 || load_r6!=1 || xor_r7!=1 || bad_branch)
      $fatal(1,"bad results stores=%0d load5=%0d load6=%0d xorzero=%0d branchbad=%b",
             stores,load_r5,load_r6,xor_r7,bad_branch);
    step();
    if(pc_ref!==8'd15 || !halt_ref) $fatal(1,"HALT not stable");
    $display("PASS: CPU indirect LOADR/STORER reached bank0 and bank3 through the six-bit bus in %0d cycles",cycles);
    $finish;
  end
endmodule
