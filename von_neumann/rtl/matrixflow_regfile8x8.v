// 8 x 8-bit register file, two asynchronous read ports, one synchronous write.
 // MatrixFlow layout is transposed: each bit-plane contains one bit from
 // each register. Register 0 is hardwired to zero.
module matrixflow_regfile8x8 (
    input  wire       clk,
    input  wire       reset,
    input  wire       write_enable,
    input  wire [2:0] write_address,
    input  wire [7:0] write_data,
    input  wire [2:0] read_address_a,
    input  wire [2:0] read_address_b,
    output wire [7:0] read_data_a,
    output wire [7:0] read_data_b
);
    // planes[bit_index][register_index]
    reg [7:0] planes [0:7];
    integer bit_index;

    always @(posedge clk) begin
        if (reset) begin
            for (bit_index = 0; bit_index < 8; bit_index = bit_index + 1)
                planes[bit_index] <= 8'b0;
        end else if (write_enable && (write_address != 3'b000)) begin
            for (bit_index = 0; bit_index < 8; bit_index = bit_index + 1)
                planes[bit_index][write_address] <= write_data[bit_index];
        end
    end

    assign read_data_a = (read_address_a == 3'b000) ? 8'b0 :
        {planes[7][read_address_a], planes[6][read_address_a],
         planes[5][read_address_a], planes[4][read_address_a],
         planes[3][read_address_a], planes[2][read_address_a],
         planes[1][read_address_a], planes[0][read_address_a]};

    assign read_data_b = (read_address_b == 3'b000) ? 8'b0 :
        {planes[7][read_address_b], planes[6][read_address_b],
         planes[5][read_address_b], planes[4][read_address_b],
         planes[3][read_address_b], planes[2][read_address_b],
         planes[1][read_address_b], planes[0][read_address_b]};
endmodule
