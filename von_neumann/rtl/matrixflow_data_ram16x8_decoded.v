// 16 x 8-bit decoded MatrixFlow bit-plane RAM.
// Explicit one-hot address decode avoids variable bit-select shift logic.
// Eight planes store one bit position across sixteen addresses.
module matrixflow_data_ram16x8_decoded (
    input wire clk,
    input wire write_enable,
    input wire [3:0] address,
    input wire [7:0] write_data,
    output wire [7:0] read_data
);
    reg [15:0] planes [0:7];
    wire [15:0] address_select;
    genvar a, b;

    generate
        for (a = 0; a < 16; a = a + 1) begin : g_decode
            localparam [3:0] ADDRESS_VALUE = a;
            assign address_select[a] = (address == ADDRESS_VALUE);
        end

        for (b = 0; b < 8; b = b + 1) begin : g_plane
            for (a = 0; a < 16; a = a + 1) begin : g_word
                always @(posedge clk) begin
                    if (write_enable && address_select[a])
                        planes[b][a] <= write_data[b];
                end
            end
            assign read_data[b] = |(planes[b] & address_select);
        end
    endgenerate
endmodule
