// Four-bank, single-request memory bus equivalence test.
module tb_banked_memory_bus4x16x8;
  reg clk = 0;
  always #5 clk = ~clk;
  reg valid = 0;
  reg write_enable = 0;
  reg [5:0] address = 0;
  reg [7:0] write_data = 0;
  wire ready_word, ready_plane;
  wire [7:0] read_word, read_plane;
  reg [7:0] expected [0:63];
  integer i, k;
  reg [31:0] rng;

  matrixflow_banked_memory4x16x8 #(.LAYOUT(0)) word_memory(
    .clk(clk), .valid(valid), .write_enable(write_enable),
    .address(address), .write_data(write_data),
    .read_data(read_word), .ready(ready_word));
  matrixflow_banked_memory4x16x8 #(.LAYOUT(1)) plane_memory(
    .clk(clk), .valid(valid), .write_enable(write_enable),
    .address(address), .write_data(write_data),
    .read_data(read_plane), .ready(ready_plane));

  task transact;
    input wr;
    input [5:0] addr;
    input [7:0] data;
    begin
      @(negedge clk);
      valid = 1'b1;
      write_enable = wr;
      address = addr;
      write_data = data;
      #1;
      if (!ready_word || !ready_plane)
        $fatal(1, "ready must be asserted for every valid zero-wait request");
      if (!wr && (read_word !== expected[addr] || read_plane !== expected[addr]))
        $fatal(1, "read mismatch addr=%0d expected=%02x word=%02x plane=%02x",
               addr, expected[addr], read_word, read_plane);
      @(posedge clk);
      if (wr) expected[addr] = data;
      #1;
      if (read_word !== read_plane)
        $fatal(1, "layout mismatch after transaction addr=%0d", addr);
      @(negedge clk);
      valid = 1'b0;
      write_enable = 1'b0;
    end
  endtask

  initial begin
    rng = 32'h4D46424B;
    // Initialize every location; RAM contents are otherwise unspecified.
    for (i = 0; i < 64; i = i + 1) begin
      expected[i] = 8'h00;
      transact(1'b1, i[5:0], 8'h00);
    end
    // Explicitly cross all four bank boundaries and exercise data patterns.
    transact(1'b1, 6'd0, 8'h81);
    transact(1'b1, 6'd15, 8'h42);
    transact(1'b1, 6'd16, 8'h24);
    transact(1'b1, 6'd31, 8'h18);
    transact(1'b1, 6'd32, 8'hE7);
    transact(1'b1, 6'd47, 8'hDB);
    transact(1'b1, 6'd48, 8'hBD);
    transact(1'b1, 6'd63, 8'h7E);
    for (i = 0; i < 64; i = i + 1)
      transact(1'b0, i[5:0], 8'h00);
    // Deterministic mixed traffic, one accepted request per cycle.
    for (k = 0; k < 5000; k = k + 1) begin
      rng = rng ^ (rng << 13);
      rng = rng ^ (rng >> 17);
      rng = rng ^ (rng << 5);
      transact(rng[0], rng[11:6], rng[23:16]);
      if (!rng[0])
        transact(1'b0, rng[11:6], 8'h00);
    end
    // Final sweep catches bank aliasing and write decode errors.
    for (i = 0; i < 64; i = i + 1)
      transact(1'b0, i[5:0], 8'h00);
    $display("PASS: 4-bank 64x8 zero-wait bus matched word and bit-plane layouts across boundary, pattern, and randomized traffic");
    $finish;
  end
endmodule
