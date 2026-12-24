// 8 x 16-bit, two-read/one-write register file.
// LAYOUT=0: conventional word-major storage.
// LAYOUT=1: MatrixFlow bit planes with variable-index read selection.
// LAYOUT=2: MatrixFlow bit planes with decoded one-hot masked-OR read selection.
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
    function [6:0] decode_register_address;
        input [2:0] address;
        begin
            case (address)
                3'd1: decode_register_address = 7'b0000001;
                3'd2: decode_register_address = 7'b0000010;
                3'd3: decode_register_address = 7'b0000100;
                3'd4: decode_register_address = 7'b0001000;
                3'd5: decode_register_address = 7'b0010000;
                3'd6: decode_register_address = 7'b0100000;
                3'd7: decode_register_address = 7'b1000000;
                default: decode_register_address = 7'b0000000;
            endcase
        end
    endfunction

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
        end else if (LAYOUT == 1) begin : matrixflow_bitplane_mux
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
        end else begin : matrixflow_bitplane_onehot
            reg [6:0] planes [0:15];
            reg [15:0] read_a;
            reg [15:0] read_b;
            reg [127:0] debug_pack;
            wire [6:0] read_select_a = decode_register_address(read_address_a);
            wire [6:0] read_select_b = decode_register_address(read_address_b);
            wire [6:0] write_select = decode_register_address(write_address);
            genvar plane_bit;
            genvar register_slot;
            integer rb;
            integer dr;
            integer db;

            // Decode each write address once, then share its seven enables
            // across all sixteen physical bit planes.
            for (plane_bit = 0; plane_bit < 16; plane_bit = plane_bit + 1) begin : write_planes
                for (register_slot = 0; register_slot < 7; register_slot = register_slot + 1) begin : write_slots
                    always @(posedge clk) begin
                        if (reset)
                            planes[plane_bit][register_slot] <= 1'b0;
                        else if (write_enable && write_select[register_slot])
                            planes[plane_bit][register_slot] <= write_data[plane_bit];
                    end
                end
            end

            // Each read port masks a seven-entry bit plane with its one-hot
            // address and reduces it with OR. R0's decoder is all zero.
            always @* begin
                read_a = 16'h0000;
                read_b = 16'h0000;
                debug_pack = 128'h0;
                for (rb = 0; rb < 16; rb = rb + 1) begin
                    read_a[rb] = |(planes[rb] & read_select_a);
                    read_b[rb] = |(planes[rb] & read_select_b);
                end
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
