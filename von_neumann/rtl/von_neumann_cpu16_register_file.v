// 8 x 16-bit, two-read/one-write register file.
// LAYOUT=0: conventional word-major storage.
// LAYOUT=1: MatrixFlow bit-plane storage (16 planes x 7 writable registers).
// R0 is hardwired to zero. Reset and writes are synchronous.
module von_neumann_cpu16_register_file #(
    parameter LAYOUT = 0
) (
    input wire clk, input wire reset,
    input wire write_enable, input wire [2:0] write_address,
    input wire [15:0] write_data,
    input wire [2:0] read_address_a, input wire [2:0] read_address_b,
    output wire [15:0] read_data_a, output wire [15:0] read_data_b,
    output wire [127:0] debug_registers
);
    generate
        if (LAYOUT == 0) begin : conventional
            reg [15:0] words [0:7];
            integer i;
            always @(posedge clk) begin
                if (reset) begin
                    for (i = 0; i < 8; i = i + 1)
                        words[i] <= 16'h0000;
                end else if (write_enable && (write_address != 3'd0)) begin
                    words[write_address] <= write_data;
                end
            end
            assign read_data_a = (read_address_a == 3'd0) ? 16'h0000 : words[read_address_a];
            assign read_data_b = (read_address_b == 3'd0) ? 16'h0000 : words[read_address_b];
            assign debug_registers = {
                words[7], words[6], words[5], words[4],
                words[3], words[2], words[1], 16'h0000
            };
        end else begin : matrixflow_bitplane
            reg [6:0] planes [0:15];
            reg [15:0] read_a;
            reg [15:0] read_b;
            reg [127:0] debug_pack;
            integer wb;
            integer rb;
            integer dr;
            integer db;
            always @(posedge clk) begin
                if (reset) begin
                    for (wb = 0; wb < 16; wb = wb + 1)
                        planes[wb] <= 7'b0000000;
                end else if (write_enable && (write_address != 3'd0)) begin
                    for (wb = 0; wb < 16; wb = wb + 1)
                        planes[wb][write_address - 3'd1] <= write_data[wb];
                end
            end
            always @* begin
                read_a = 16'h0000;
                read_b = 16'h0000;
                debug_pack = 128'h0;
                if (read_address_a != 3'd0)
                    for (rb = 0; rb < 16; rb = rb + 1)
                        read_a[rb] = planes[rb][read_address_a - 3'd1];
                if (read_address_b != 3'd0)
                    for (rb = 0; rb < 16; rb = rb + 1)
                        read_b[rb] = planes[rb][read_address_b - 3'd1];
                for (dr = 1; dr < 8; dr = dr + 1)
                    for (db = 0; db < 16; db = db + 1)
                        debug_pack[dr*16+db] = planes[db][dr-1];
            end
            assign read_data_a = read_a;
            assign read_data_b = read_b;
            assign debug_registers = debug_pack;
        end
    endgenerate
endmodule
