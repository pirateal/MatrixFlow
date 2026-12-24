`timescale 1ns/1ps
module tb_von_neumann_memory_arbiter;
  reg clk=0;
  always #5 clk=~clk;
  reg reset=1;
  reg fetch_valid=0;
  reg [7:0] fetch_address=0;
  wire fetch_ready;
  wire [15:0] fetch_read_data;
  reg data_valid=0, data_write_enable=0;
  reg [7:0] data_address=0;
  reg [15:0] data_write_data=0;
  wire data_ready;
  wire [15:0] data_read_data;
  wire [7:0] memory_address;
  wire [15:0] memory_write_data;
  wire memory_write_enable, memory_access_kind, memory_valid;
  wire memory_ready;
  wire memory_raw_ready;
  reg memory_stall=0;
  wire [15:0] memory_read_data;
  reg [7:0] held_address;
  reg [15:0] expected [0:255];
  integer i,k,fetch_accepts,data_accepts;
  reg [31:0] rng;

  von_neumann_memory_arbiter arb(
    .clk(clk),.reset(reset),
    .fetch_valid(fetch_valid),.fetch_address(fetch_address),
    .fetch_ready(fetch_ready),.fetch_read_data(fetch_read_data),
    .data_valid(data_valid),.data_write_enable(data_write_enable),
    .data_address(data_address),.data_write_data(data_write_data),
    .data_ready(data_ready),.data_read_data(data_read_data),
    .memory_address(memory_address),.memory_write_data(memory_write_data),
    .memory_write_enable(memory_write_enable),
    .memory_access_kind(memory_access_kind),.memory_valid(memory_valid),
    .memory_ready(memory_ready),.memory_read_data(memory_read_data));

  von_neumann_shared_memory256x16 mem(
    .clk(clk),.valid(memory_valid && memory_ready),.access_kind(memory_access_kind),
    .write_enable(memory_write_enable),.address(memory_address),
    .write_data(memory_write_data),.read_data(memory_read_data),
    .ready(memory_raw_ready));

  // External back-pressure models a slower memory target. The arbiter must
  // retain the selected request until this acceptance signal is released.
  assign memory_ready = !memory_stall;

  task tick;
    begin @(posedge clk); #1; @(negedge clk); end
  endtask

  initial begin
    for(i=0;i<256;i=i+1) begin
      expected[i]=16'h1000+i;
      mem.mem[i]=16'h1000+i;
    end
    @(negedge clk); reset=0;

    // A single fetch is granted immediately.
    fetch_valid=1; fetch_address=8'd2; #1;
    if(!fetch_ready || data_ready || fetch_read_data!==expected[2])
      $fatal(1,"single fetch request failed");
    tick(); fetch_valid=0;

    // A single data write is accepted and updates the shared array.
    data_valid=1; data_write_enable=1; data_address=8'hF0;
    data_write_data=16'hA55A; #1;
    if(!data_ready || fetch_ready || memory_access_kind!==1'b1)
      $fatal(1,"single data write was not granted");
    tick(); expected[8'hF0]=16'hA55A;
    if(mem.mem[8'hF0]!==16'hA55A) $fatal(1,"data write did not commit");
    data_valid=0; data_write_enable=0;

    // After a data grant, a simultaneous tie must prefer fetch.
    fetch_valid=1; fetch_address=8'd3;
    data_valid=1; data_write_enable=1; data_address=8'hF1;
    data_write_data=16'h5AA5; #1;
    if(!fetch_ready || data_ready || memory_address!==8'd3)
      $fatal(1,"round-robin did not switch to fetch after data grant");
    tick(); expected[8'hF1]=16'h1000+8'hF1;
    if(mem.mem[8'hF1]!==expected[8'hF1])
      $fatal(1,"ungranted data write occurred during fetch grant");

    // Both remain asserted: data gets the next grant, then fetch.
    #1;
    if(fetch_ready || !data_ready || memory_address!==8'hF1)
      $fatal(1,"round-robin did not grant waiting data request");
    tick(); expected[8'hF1]=16'h5AA5;
    if(mem.mem[8'hF1]!==16'h5AA5) $fatal(1,"deferred data write missing");
    if(!fetch_ready || data_ready)
      $fatal(1,"fetch should receive next grant while both remain pending");
    tick();
    fetch_valid=0; data_valid=0; data_write_enable=0;

    // Sustained contention must alternate grants and accept exactly one
    // client per cycle, demonstrating bounded wait for both requesters.
    fetch_accepts=0; data_accepts=0;
    fetch_valid=1; fetch_address=8'h20;
    data_valid=1; data_write_enable=0; data_address=8'hF0;
    for(k=0;k<20;k=k+1) begin
      #1;
      if(fetch_ready && data_ready) $fatal(1,"two clients accepted in one cycle");
      if(!fetch_ready && !data_ready) $fatal(1,"arbiter stalled despite zero-wait memory");
      if(fetch_ready) fetch_accepts=fetch_accepts+1;
      if(data_ready) data_accepts=data_accepts+1;
      tick();
    end
    if(fetch_accepts!=10 || data_accepts!=10)
      $fatal(1,"unfair sustained arbitration fetch=%0d data=%0d",
             fetch_accepts,data_accepts);
    fetch_valid=0; data_valid=0;

    // Hold both clients under back-pressure. The selected grant and address
    // must remain stable, and a pending data write must not commit early.
    fetch_valid=1; fetch_address=8'h22;
    data_valid=1; data_write_enable=1; data_address=8'hF2;
    data_write_data=16'hC33C;
    memory_stall=1; #1;
    held_address=memory_address;
    if(!memory_valid || fetch_ready || data_ready)
      $fatal(1,"arbiter accepted a request while memory was stalled");
    for(k=0;k<3;k=k+1) begin
      tick(); #1;
      if(memory_address!==held_address || fetch_ready || data_ready)
        $fatal(1,"arbiter changed grant or accepted during back-pressure");
      if(mem.mem[8'hF2]!==expected[8'hF2])
        $fatal(1,"data write committed before memory acceptance");
    end
    memory_stall=0; #1;
    if(fetch_ready==data_ready)
      $fatal(1,"exactly one client must be accepted after back-pressure");
    if(data_ready) begin
      tick(); expected[8'hF2]=16'hC33C;
    end else begin
      tick();
      #1;
      if(!data_ready || fetch_ready)
        $fatal(1,"deferred data request was not accepted after fetch");
      tick(); expected[8'hF2]=16'hC33C;
    end
    #1;
    if(mem.mem[8'hF2]!==16'hC33C)
      $fatal(1,"deferred data write did not commit after acceptance");
    if(fetch_ready) tick();
    fetch_valid=0; data_valid=0; data_write_enable=0;

    // Randomized single-client and contended reads/writes with reference checks.
    rng=32'h4D464152;
    for(k=0;k<2000;k=k+1) begin
      @(negedge clk);
      rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
      fetch_valid=rng[0]; data_valid=rng[1];
      fetch_address=rng[15:8]; data_address=rng[23:16];
      data_write_enable=rng[2]; data_write_data=rng[31:16];
      #1;
      if(fetch_ready && data_ready) $fatal(1,"dual acceptance in random test");
      if(fetch_ready && fetch_read_data!==expected[fetch_address])
        $fatal(1,"fetch read mismatch at %02x",fetch_address);
      if(data_ready && !data_write_enable &&
         data_read_data!==expected[data_address])
        $fatal(1,"data read mismatch at %02x",data_address);
      if(memory_valid && memory_ready && memory_access_kind &&
         memory_write_enable) begin
        @(posedge clk); expected[memory_address]=memory_write_data; #1;
      end else begin
        @(posedge clk); #1;
      end
    end
    fetch_valid=0; data_valid=0; data_write_enable=0;
    $display("PASS: shared-memory arbiter alternates fairly and preserves fetch/data transactions");
    $finish;
  end
endmodule
