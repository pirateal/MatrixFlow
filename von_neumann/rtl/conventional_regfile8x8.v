// Conventional word-oriented 8 x 8-bit, 2-read/1-write register file.
// This is the synthesis baseline for the transposed MatrixFlow bit-plane layout.
module conventional_regfile8x8 (
    input wire clk, input wire reset, input wire write_enable,
    input wire [2:0] write_address, input wire [7:0] write_data,
    input wire [2:0] read_address_a, input wire [2:0] read_address_b,
    output wire [7:0] read_data_a, output wire [7:0] read_data_b
);
    reg [7:0] registers [0:7];
    integer i;
    always @(posedge clk) begin
        if (reset) begin
            for (i = 0; i < 8; i = i + 1)
                registers[i] <= 8'b0;
        end else if (write_enable && write_address != 0) begin
            registers[write_address] <= write_data;
        end
    end
    assign read_data_a = (read_address_a == 0) ? 8'b0 : registers[read_address_a];
    assign read_data_b = (read_address_b == 0) ? 8'b0 : registers[read_address_b];
endmodule
