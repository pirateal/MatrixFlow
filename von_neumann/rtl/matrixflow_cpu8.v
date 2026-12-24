// Minimal single-cycle 8-bit stored-program CPU.
// LAYOUT=0 selects conventional register-file/PC storage.
// LAYOUT=1 selects MatrixFlow bit-plane register-file/PC storage.
// Instruction ROM is external and addressed by pc.
module matrixflow_cpu8 #(
    parameter LAYOUT = 1
) (
    input wire clk,
    input wire reset,
    input wire [15:0] instruction,
    output wire [7:0] pc,
    output reg halted,
    output reg zero_flag,
    output wire debug_write_enable,
    output wire [2:0] debug_write_address,
    output wire [7:0] debug_write_data
);
    localparam OP_LDI = 4'h1;
    localparam OP_ADD = 4'h2;
    localparam OP_XOR = 4'h3;
    localparam OP_AND = 4'h4;
    localparam OP_OR  = 4'h5;
    localparam OP_JMP = 4'h6;
    localparam OP_JZ  = 4'h7;
    localparam OP_HALT= 4'hF;

    wire [3:0] opcode = instruction[15:12];
    wire [2:0] rd = instruction[11:9];
    wire [2:0] ra = instruction[8:6];
    wire [2:0] rb = instruction[5:3];
    wire [7:0] read_a, read_b;
    wire [7:0] alu_result;
    wire alu_zero, alu_negative, alu_carry, alu_overflow;
    wire [1:0] alu_op = (opcode == OP_ADD) ? 2'b00 :\n                        (opcode == OP_XOR) ? 2'b01 :\n                        (opcode == OP_AND) ? 2'b10 : 2'b11;
    wire is_alu = (opcode >= OP_ADD) && (opcode <= OP_OR);
    wire is_ldi = opcode == OP_LDI;
    wire branch_taken = (opcode == OP_JMP) || ((opcode == OP_JZ) && zero_flag);
    wire [7:0] write_data = is_ldi ? instruction[7:0] : alu_result;
    wire write_enable = !reset && !halted && (is_ldi || is_alu);
    wire [2:0] write_address = rd;
    wire pc_load = !reset && !halted && branch_taken;
    wire pc_enable = !reset && !halted && !branch_taken && (opcode != OP_HALT);

    assign debug_write_enable = write_enable;
    assign debug_write_address = write_address;
    assign debug_write_data = write_data;

    generate
      if (LAYOUT != 0) begin : g_matrixflow_state
        matrixflow_regfile8x8 rf(
          .clk(clk), .reset(reset), .write_enable(write_enable),
          .write_address(write_address), .write_data(write_data),
          .read_address_a(ra), .read_address_b(rb),
          .read_data_a(read_a), .read_data_b(read_b));
        matrixflow_program_counter8 pc_unit(
          .clk(clk), .reset(reset), .load(pc_load), .enable(pc_enable),
          .load_value(instruction[7:0]), .pc(pc));
      end else begin : g_conventional_state
        conventional_regfile8x8 rf(
          .clk(clk), .reset(reset), .write_enable(write_enable),
          .write_address(write_address), .write_data(write_data),
          .read_address_a(ra), .read_address_b(rb),
          .read_data_a(read_a), .read_data_b(read_b));
        conventional_program_counter8 pc_unit(
          .clk(clk), .reset(reset), .load(pc_load), .enable(pc_enable),
          .load_value(instruction[7:0]), .pc(pc));
      end
    endgenerate

    matrixflow_alu8 alu(
      .a(read_a), .b(read_b), .op(alu_op), .carry_in(1'b0),
      .result(alu_result), .carry_out(alu_carry),
      .zero(alu_zero), .negative(alu_negative), .overflow(alu_overflow));

    always @(posedge clk) begin
      if (reset) begin
        halted <= 1'b0;
        zero_flag <= 1'b0;
      end else if (!halted) begin
        if (is_ldi)
          zero_flag <= (instruction[7:0] == 8'h00);
        else if (is_alu)
          zero_flag <= (alu_result == 8'h00);
        if (opcode == OP_HALT)
          halted <= 1'b1;
      end
    end
endmodule
