// 16 x 8-bit MatrixFlow bit-plane data RAM.
// Each plane stores one bit position across all 16 addresses.
// Asynchronous read, synchronous write. No reset: contents are undefined until written.
module matrixflow_data_ram16x8 (
    input wire clk,
    input wire write_enable,
    input wire [3:0] address,
    input wire [7:0] write_data,
    output wire [7:0] read_data
);
    reg [15:0] planes [0:7];
    integer bit_index;

    always @(posedge clk) begin
        if (write_enable) begin
            for (bit_index = 0; bit_index < 8; bit_index = bit_index + 1)
                planes[bit_index][address] <= write_data[bit_index];
        end
    end

    assign read_data = {
        planes[7][address], planes[6][address],
        planes[5][address], planes[4][address],
        planes[3][address], planes[2][address],
        planes[1][address], planes[0][address]
    };
endmodule
