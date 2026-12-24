// Equivalence test for the two legal exclusive-request address selectors.
// Layout 0 is a conventional mux; layout 1 is a masked OR. The CPU
// controller guarantees fetch_valid and data_valid are never both asserted.
\`timescale 1ns/1ps
module tb_von_neumann_exclusive_arbiter_layouts;
  reg clk=0;
  always #5 clk=~clk;
  reg reset=1;
  reg fetch_valid=0, data_valid=0, data_write_enable=0;
  reg [7:0] fetch_address=0, data_address=0;
  reg [15:0] data_write_data=0, memory_read_data=0;
  reg memory_ready=0;
  wire [7:0] mux_address, or_address;
  wire [15:0] mux_write_data, or_write_data;
  wire mux_write_enable, or_write_enable;
  wire mux_access_kind, or_access_kind, mux_valid, or_valid;
  wire mux_fetch_ready, or_fetch_ready, mux_data_ready, or_data_ready;
  wire [15:0] mux_fetch_data, or_fetch_data, mux_data_read, or_data_read;
  integer i;
  reg [31:0] rng;

  von_neumann_memory_arbiter #(
    .EXCLUSIVE_REQUESTS(1), .ADDRESS_LAYOUT(0)
  ) mux_dut (
    .clk(clk), .reset(reset),
    .fetch_valid(fetch_valid), .fetch_address(fetch_address),
    .fetch_ready(mux_fetch_ready), .fetch_read_data(mux_fetch_data),
    .data_valid(data_valid), .data_write_enable(data_write_enable),
    .data_address(data_address), .data_write_data(data_write_data),
    .data_ready(mux_data_ready), .data_read_data(mux_data_read),
    .memory_address(mux_address), .memory_write_data(mux_write_data),
    .memory_write_enable(mux_write_enable),
    .memory_access_kind(mux_access_kind), .memory_valid(mux_valid),
    .memory_ready(memory_ready), .memory_read_data(memory_read_data)
  );

  von_neumann_memory_arbiter #(
    .EXCLUSIVE_REQUESTS(1), .ADDRESS_LAYOUT(1)
  ) masked_or_dut (
    .clk(clk), .reset(reset),
    .fetch_valid(fetch_valid), .fetch_address(fetch_address),
    .fetch_ready(or_fetch_ready), .fetch_read_data(or_fetch_data),
    .data_valid(data_valid), .data_write_enable(data_write_enable),
    .data_address(data_address), .data_write_data(data_write_data),
    .data_ready(or_data_ready), .data_read_data(or_data_read),
    .memory_address(or_address), .memory_write_data(or_write_data),
    .memory_write_enable(or_write_enable),
    .memory_access_kind(or_access_kind), .memory_valid(or_valid),
    .memory_ready(memory_ready), .memory_read_data(memory_read_data)
  );

  task check_equivalence;
    begin
      if (fetch_valid && data_valid)
        $fatal(1,"testbench violated exclusive-request contract");
      if (mux_valid !== or_valid ||
          mux_fetch_ready !== or_fetch_ready ||
          mux_data_ready !== or_data_ready ||
          mux_write_enable !== or_write_enable ||
          mux_access_kind !== or_access_kind ||
          mux_write_data !== or_write_data ||
          mux_fetch_data !== or_fetch_data ||
          mux_data_read !== or_data_read)
        $fatal(1,"mux and masked-OR arbiter outputs differ");
      if (mux_valid) begin
        if (mux_address !== (fetch_valid ? fetch_address : data_address) ||
            or_address !== mux_address)
          $fatal(1,"address selection mismatch fetch=%b data=%b mux=%02x or=%02x",
                 fetch_valid,data_valid,mux_address,or_address);
      end
      if (mux_fetch_ready !== (fetch_valid && memory_ready) ||
          mux_data_ready !== (data_valid && memory_ready))
        $fatal(1,"exclusive ready signaling mismatch");
    end
  endtask

  initial begin
    rng=32'h4D46414C;
    repeat(2) @(negedge clk);
    reset=0;
    for(i=0;i<20000;i=i+1) begin
      rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
      @(negedge clk);
      // Generate legal one-client-or-idle traffic, with randomized stalls.
      fetch_valid=rng[0];
      data_valid=!rng[0] && rng[1];
      fetch_address=rng[15:8];
      data_address=rng[23:16];
      data_write_enable=rng[2];
      data_write_data=rng[31:16];
      memory_ready=rng[3];
      memory_read_data={rng[15:8],rng[23:16]};
      #1;
      check_equivalence();
      @(posedge clk); #1;
    end
    $display("PASS: mux and masked-OR exclusive arbiter layouts match for 20000 deterministic randomized cycles");
    $finish;
  end
endmodule
