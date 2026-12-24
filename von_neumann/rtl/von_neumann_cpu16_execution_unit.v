// Minimal 16-bit execution unit for the unified single-port von Neumann CPU.
// LAYOUT selects conventional word storage (0) or MatrixFlow bit planes (1).
// ISA: 0 NOP, 1 LDI, 2 ADD, 3 XOR, 4 AND, 5 OR,
//      6 LOAD, 7 STORE, 8 JMP, 9 JZ, F HALT.
module von_neumann_cpu16_execution_unit #(
    parameter RF_LAYOUT = 0,
    parameter ALU_LAYOUT = 0
) (
    input wire clk, input wire reset,
    input wire instruction_valid, input wire [15:0] instruction,
    output wire execute_done, output wire execute_branch,
    output wire [7:0] execute_branch_target, output wire execute_halt,
    output wire data_valid, output wire data_write_enable,
    output wire [7:0] data_address, output wire [15:0] data_write_data,
    input wire data_ready, input wire [15:0] data_read_data,
    output wire [127:0] debug_registers, output wire debug_zero_flag
);
    reg zero_flag;
    wire [3:0] opcode = instruction[15:12];
    wire [2:0] rd = instruction[11:9];
    wire [2:0] ra = instruction[8:6];
    wire [2:0] rb = instruction[5:3];
    wire [2:0] read_address_a = (opcode == 4'h7) ? rd : ra;
    wire [15:0] operand_a, operand_b;
    wire [15:0] alu_result;
    wire alu_carry_unused;
    von_neumann_cpu16_alu #(.ALU_LAYOUT(ALU_LAYOUT)) alu (
        .opcode(opcode), .operand_a(operand_a), .operand_b(operand_b),
        .result(alu_result), .carry_out(alu_carry_unused)
    );
    wire register_write_enable = instruction_valid && execute_done &&
        !execute_halt && (rd != 3'd0) &&
        ((opcode == 4'h1) || (opcode == 4'h2) || (opcode == 4'h3) ||
         (opcode == 4'h4) || (opcode == 4'h5) || (opcode == 4'h6));
    wire [15:0] register_write_data =
        (opcode == 4'h1) ? {8'h00, instruction[7:0]} :
        (opcode == 4'h6) ? data_read_data : alu_result;

    assign execute_done = instruction_valid &&
        (((opcode == 4'h6) || (opcode == 4'h7)) ? data_ready : 1'b1);
    assign execute_branch = instruction_valid &&
        ((opcode == 4'h8) || ((opcode == 4'h9) && zero_flag));
    assign execute_branch_target = instruction[7:0];
    assign execute_halt = instruction_valid && (opcode == 4'hF);
    assign data_valid = instruction_valid && ((opcode == 4'h6) || (opcode == 4'h7));
    assign data_write_enable = (opcode == 4'h7);
    assign data_address = instruction[7:0];
    assign data_write_data = operand_a;
    assign debug_zero_flag = zero_flag;

    von_neumann_cpu16_register_file #(.LAYOUT(RF_LAYOUT)) register_file (
        .clk(clk), .reset(reset), .write_enable(register_write_enable),
        .write_address(rd), .write_data(register_write_data),
        .read_address_a(read_address_a), .read_address_b(rb),
        .read_data_a(operand_a), .read_data_b(operand_b),
        .debug_registers(debug_registers)
    );

    always @(posedge clk) begin
        if (reset) begin
            zero_flag <= 1'b1;
        end else if (instruction_valid && execute_done && !execute_halt) begin
            case (opcode)
                4'h1: zero_flag <= (instruction[7:0] == 8'h00);
                4'h2, 4'h3, 4'h4, 4'h5: zero_flag <= (alu_result == 16'h0000);
                4'h6: zero_flag <= (data_read_data == 16'h0000);
                default: begin end
            endcase
        end
    end
endmodule
