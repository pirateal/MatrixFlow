`timescale 1ns/1ps
module tb_von_neumann_shared_memory256x16;
  reg clk=0;
  always #5 clk=~clk;
  reg valid=0, access_kind=0, write_enable=0;
  reg [7:0] address=0;
  reg [15:0] write_data=0;
  wire [15:0] read_data;
  wire ready;
  reg [15:0] expected [0:255];
  integer i,k;
  reg [31:0] rng;

  von_neumann_shared_memory256x16 dut(
    .clk(clk),.valid(valid),.access_kind(access_kind),
    .write_enable(write_enable),.address(address),
    .write_data(write_data),.read_data(read_data),.ready(ready));

  task request;
    input kind;
    input wr;
    input [7:0] addr;
    input [15:0] data;
    begin
      @(negedge clk);
      valid=1; access_kind=kind; write_enable=wr;
      address=addr; write_data=data;
      #1;
      if(!ready) $fatal(1,"valid request not ready");
      if(wr && !kind) begin
        @(posedge clk); #1;
        if(read_data !== expected[addr])
          $fatal(1,"instruction fetch write protection failed at %0d",addr);
      end else if(!wr) begin
        if(read_data !== expected[addr])
          $fatal(1,"read mismatch kind=%b address=%0d expected=%04x got=%04x",
                 kind,addr,expected[addr],read_data);
        @(posedge clk); #1;
      end else begin
        @(posedge clk); expected[addr]=data; #1;
      end
      @(negedge clk);
      valid=0; write_enable=0;
    end
  endtask

  initial begin
    // Simulate firmware image loading before the processor is released.
    // This models ROM/image initialization, not a run-time bus write.
    for(i=0;i<256;i=i+1) begin
      expected[i]=16'h0000;
      dut.mem[i]=16'h0000;
    end
    dut.mem[0]=16'h1234; expected[0]=16'h1234;
    dut.mem[1]=16'h5678; expected[1]=16'h5678;
    dut.mem[2]=16'h9ABC; expected[2]=16'h9ABC;
    dut.mem[3]=16'hDEF0; expected[3]=16'hDEF0;

    // Fetch the firmware words through the same physical address/data port.
    request(1'b0,1'b0,8'd0,16'h0000);
    request(1'b0,1'b0,8'd1,16'h0000);
    request(1'b0,1'b0,8'd2,16'h0000);
    request(1'b0,1'b0,8'd3,16'h0000);

    // Data accesses occupy high addresses in the same 256-word space.
    request(1'b1,1'b1,8'hF0,16'hA55A);
    request(1'b1,1'b1,8'hF1,16'h5AA5);
    request(1'b1,1'b0,8'hF0,16'h0000);
    request(1'b1,1'b0,8'hF1,16'h0000);

    // A data write can update a shared address; the next fetch observes it.
    request(1'b1,1'b1,8'h02,16'hBEEF);
    request(1'b0,1'b0,8'h02,16'h0000);
    // Fetches cannot write: verify protected write request is ignored.
    request(1'b0,1'b1,8'h00,16'hFFFF);
    request(1'b0,1'b0,8'h00,16'h0000);

    rng=32'h564E4D31;
    for(k=0;k<3000;k=k+1) begin
      rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
      if(rng[0])
        request(1'b1,1'b1,rng[15:8],rng[31:16]);
      else
        request(rng[1],1'b0,rng[15:8],16'h0000);
    end
    $display("PASS: unified 256x16 memory serves fetch and data requests through one shared port");
    $finish;
  end
endmodule
