// Conventional 8-bit program counter. Priority: reset > load > increment > hold.
module conventional_program_counter8(input wire clk, reset, load, enable, input wire [7:0] load_value, output reg [7:0] pc);
 always @(posedge clk) begin
  if (reset) pc <= 8'h00;
  else if (load) pc <= load_value;
  else if (enable) pc <= pc + 8'h01;
 end
endmodule
