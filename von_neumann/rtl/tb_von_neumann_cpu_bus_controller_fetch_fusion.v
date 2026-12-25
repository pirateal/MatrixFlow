`timescale 1ns/1ps
module tb_von_neumann_cpu_bus_controller_fetch_fusion #(
  parameter FETCH_ADDRESS_LAYOUT = 0,
  parameter ARBITER_ADDRESS_LAYOUT = 0
);
  reg clk=0;
  always #5 clk=~clk;
  reg reset=1;
  wire [7:0] pc;
  wire [15:0] instruction;
  wire instruction_valid, halted;
  wire execute_done, execute_branch, execute_halt;
  wire [7:0] execute_branch_target;
  wire data_valid, data_write_enable;
  wire [7:0] data_address;
  wire [15:0] data_write_data;
  wire data_ready;
  wire [15:0] data_read_data;
  wire [7:0] memory_address;
  wire [15:0] memory_write_data;
  wire memory_write_enable, memory_access_kind, memory_valid, memory_ready;
  wire memory_raw_ready;
  reg [1:0] wait_remaining=2;
  reg [1:0] fetch_wait_remaining=2;
  reg saw_fetch_stall=0, saw_prefetch_hold=0;
  reg [7:0] stalled_fetch_pc=0, stalled_fetch_address=0;
  reg [15:0] stalled_instruction=0;
  reg [7:0] stalled_pc=0, stalled_address=0;
  reg [15:0] stalled_write_data=0;
  reg saw_data_stall=0;
  wire [15:0] memory_read_data;
  integer cycles=0, fetch_count=0, store_count=0, load_count=0;
  reg [15:0] load_value_0=0, load_value_1=0;
  integer i;

  // Tiny test executor: STORE [addr] <- 0xBEEF; LOAD r <- [addr];
  // branch is absolute; HALT stops the controller.
  wire [3:0] opcode = instruction[15:12];
  assign data_valid = instruction_valid && ((opcode==4'h2) || (opcode==4'h3));
  assign data_write_enable = (opcode==4'h2);
  assign data_address = instruction[7:0];
  assign data_write_data = 16'hBEEF;
  assign execute_done = instruction_valid &&
      (((opcode==4'h2) || (opcode==4'h3)) ? data_ready : 1'b1);
  assign execute_branch = instruction_valid && (opcode==4'h4);
  assign execute_branch_target = instruction[7:0];
  assign execute_halt = instruction_valid && (opcode==4'hF);

  von_neumann_cpu_bus_controller #(
    .PIPELINED_FETCH(1),
    .FETCH_ADDRESS_LAYOUT(FETCH_ADDRESS_LAYOUT),
    .ARBITER_ADDRESS_LAYOUT(ARBITER_ADDRESS_LAYOUT)
  ) dut(
    .clk(clk),.reset(reset),.pc(pc),.instruction(instruction),
    .instruction_valid(instruction_valid),.halted(halted),
    .execute_done(execute_done),.execute_branch(execute_branch),
    .execute_branch_target(execute_branch_target),.execute_halt(execute_halt),
    .data_valid(data_valid),.data_write_enable(data_write_enable),
    .data_address(data_address),.data_write_data(data_write_data),
    .data_ready(data_ready),.data_read_data(data_read_data),
    .memory_address(memory_address),.memory_write_data(memory_write_data),
    .memory_write_enable(memory_write_enable),
    .memory_access_kind(memory_access_kind),.memory_valid(memory_valid),
    .memory_ready(memory_ready),.memory_read_data(memory_read_data));

  // Model a two-cycle first data-memory wait. The memory array only sees
  // accepted requests; the arbiter must hold the pending request meanwhile.
  assign memory_ready =
      !(memory_valid && memory_access_kind && (wait_remaining != 0)) &&
      !(memory_valid && !memory_access_kind &&
        (memory_address == 8'd4) && (fetch_wait_remaining != 0));
  von_neumann_shared_memory256x16 mem(
    .clk(clk),.valid(memory_valid && memory_ready),.access_kind(memory_access_kind),
    .write_enable(memory_write_enable),.address(memory_address),
    .write_data(memory_write_data),.read_data(memory_read_data),
    .ready(memory_raw_ready));

  always @(posedge clk) begin
    // The CPU's single-cycle non-memory operations must complete whenever
    // the controller is in EXECUTE and there is no data request.
    if (!reset && dut.state == 2'd1 && !data_valid &&
        !execute_halt && !execute_done)
      $fatal(1,"non-memory instruction did not assert execute_done");

    // CPU controller guarantees fetch and data clients never request
    // simultaneously; this invariant justifies EXCLUSIVE_REQUESTS mode.
    if (!reset && dut.fetch_valid && dut.arbiter_data_valid)
      $fatal(1,"CPU issued simultaneous fetch and data requests");
    if (!reset && memory_valid && !memory_access_kind &&
        (memory_address == 8'd4) && (fetch_wait_remaining != 0)) begin
      if (!saw_fetch_stall) begin
        // The optimized controller advances PC to the request target at
        // the retirement edge, then holds that address through the stall.
        stalled_fetch_pc=memory_address;
        stalled_fetch_address=memory_address;
        stalled_instruction=instruction;
        saw_fetch_stall=1;
      end else if (pc!==stalled_fetch_pc || memory_address!==stalled_fetch_address ||
                   instruction!==stalled_instruction) begin
        $fatal(1,"prefetch request, PC or held instruction changed while successor fetch was stalled");
      end
      if (!instruction_valid)
        saw_prefetch_hold=1;
      fetch_wait_remaining <= fetch_wait_remaining-1'b1;
    end
    if (!reset && memory_valid && memory_access_kind && (wait_remaining != 0)) begin
      if (!saw_data_stall) begin
        stalled_pc=pc;
        stalled_address=memory_address;
        stalled_write_data=memory_write_data;
        saw_data_stall=1;
      end else if (pc!==stalled_pc || memory_address!==stalled_address ||
                   memory_write_data!==stalled_write_data) begin
        $fatal(1,"CPU or data request changed while shared memory was stalled");
      end
      wait_remaining <= wait_remaining-1'b1;
    end
    if (!reset && memory_valid && memory_ready) begin
      if (!memory_access_kind) begin
        if (fetch_count < 5 && memory_address !==
            ((fetch_count==0)?8'd0:
             (fetch_count==1)?8'd1:
             (fetch_count==2)?8'd2:
             (fetch_count==3)?8'd4:8'd5))
          $fatal(1,"unexpected instruction fetch address %0d at fetch %0d",memory_address,fetch_count);
        fetch_count=fetch_count+1;
      end else if (memory_write_enable) begin
        store_count=store_count+1;
      end else begin
        if (load_count==0) load_value_0=memory_read_data;
        else if (load_count==1) load_value_1=memory_read_data;
        load_count=load_count+1;
      end
    end
  end

  initial begin
    for(i=0;i<256;i=i+1) mem.mem[i]=16'h0000;
    // 0: STORE [0x0A] <- 0xBEEF
    // 1: LOAD [0x0A]
    // 2: branch to 4 (skip instruction 3)
    // 3: skipped STORE [0xAD]
    // 4: LOAD [0x0A]
    // 5: HALT
    mem.mem[0]=16'h200A;
    mem.mem[1]=16'h300A;
    mem.mem[2]=16'h4004;
    mem.mem[3]=16'h20AD;
    mem.mem[4]=16'h300A;
    mem.mem[5]=16'hF000;

    repeat(2) @(negedge clk);
    reset=0;
    while(!halted && cycles<40) begin
      @(posedge clk); #1; cycles=cycles+1;
    end
    if(!halted) $fatal(1,"controller failed to halt; PC=%0d",pc);
    if(pc!==8'd5) $fatal(1,"branch/PC result incorrect: %0d",pc);
    if(fetch_count!=5) $fatal(1,"expected 5 instruction fetches, got %0d",fetch_count);
    if(store_count!=1) $fatal(1,"expected one data store, got %0d",store_count);
    if(!saw_data_stall) $fatal(1,"test did not exercise a stalled data request");
    if(!saw_fetch_stall || !saw_prefetch_hold)
      $fatal(1,"test did not exercise a held fused successor-fetch request");
    if(load_count!=2) $fatal(1,"expected two data loads, got %0d",load_count);
    if(load_value_0!==16'hBEEF || load_value_1!==16'hBEEF)
      $fatal(1,"shared-memory load values incorrect: %04x %04x",load_value_0,load_value_1);
    if(mem.mem[8'hAD]!==16'h0000)
      $fatal(1,"branch failed to skip the unwanted store");
    if(mem.mem[8'h0A]!==16'hBEEF)
      $fatal(1,"shared data write did not persist");
    $display("PASS: fused fetch controller overlaps branch-target fetch, holds stalled prefetch once, and preserves STORE/LOAD on one shared port in %0d cycles",cycles);
    $finish;
  end
endmodule
