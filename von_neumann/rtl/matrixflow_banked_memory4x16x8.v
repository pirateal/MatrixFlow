// Four 16x8 banks behind one 6-bit, single-request memory bus.
// address[5:4] selects bank; address[3:0] selects the word within that bank.
// valid qualifies a request; ready is combinationally high (zero wait states).
// Reads are asynchronous; writes commit on the rising edge when valid && write_enable.
module matrixflow_banked_memory4x16x8 #(
    parameter LAYOUT = 0
) (
    input wire clk,
    input wire valid,
    input wire write_enable,
    input wire [5:0] address,
    input wire [7:0] write_data,
    output wire [7:0] read_data,
    output wire ready
);
    wire [3:0] bank_select;
    wire [7:0] bank_read [0:3];
    genvar b;

    assign ready = valid;
    generate
      for (b = 0; b < 4; b = b + 1) begin : g_banks
        assign bank_select[b] = (address[5:4] == b);
        if (LAYOUT == 0) begin : g_word
          conventional_data_ram16x8 ram(
            .clk(clk),
            .write_enable(valid && write_enable && bank_select[b]),
            .address(address[3:0]),
            .write_data(write_data),
            .read_data(bank_read[b]));
        end else begin : g_plane
          matrixflow_data_ram16x8 ram(
            .clk(clk),
            .write_enable(valid && write_enable && bank_select[b]),
            .address(address[3:0]),
            .write_data(write_data),
            .read_data(bank_read[b]));
        end
      end
    endgenerate

    assign read_data = bank_read[address[5:4]];
endmodule
