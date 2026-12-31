// MatrixFlow 8-bit program counter: eight 1-bit state planes.
// Priority: reset > load > increment > hold; arithmetic is modulo 256.
module matrixflow_program_counter8(input wire clk, reset, load, enable, input wire [7:0] load_value, output wire [7:0] pc);
 reg [7:0] bit_planes;
 wire [7:0] current_value = bit_planes;
 wire [7:0] next_value = reset ? 8'h00 : load ? load_value : enable ? (current_value + 8'h01) : current_value;
 always @(posedge clk) bit_planes <= next_value;
 assign pc = bit_planes;
endmodule
