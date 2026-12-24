// Minimal 16-bit execution unit for the unified single-port von Neumann CPU.
// ISA: 0 NOP, 1 LDI, 2 ADD, 3 XOR, 4 AND, 5 OR,
//      6 LOAD, 7 STORE, 8 JMP, 9 JZ, F HALT.
// Register fields: rd=[11:9], ra=[8:6], rb=[5:3].
// LDI/LOAD/STORE/branch use the low 8 bits as an immediate value/address.
module von_neumann_cpu16_execution_unit (
    input wire clk, input wire reset,
    input wire instruction_valid, input wire [15:0] instruction,
    output wire execute_done, output wire execute_branch,
    output wire [7:0] execute_branch_target, output wire execute_halt,
    output wire data_valid, output wire data_write_enable,
    output wire [7:0] data_address, output wire [15:0] data_write_data,
    input wire data_ready, input wire [15:0] data_read_data,
    output wire [127:0] debug_registers, output wire debug_zero_flag
);
    reg [15:0] registers [0:7];
    reg zero_flag;
    wire [3:0] opcode = instruction[15:12];
    wire [2:0] rd = instruction[11:9];
    wire [2:0] ra = instruction[8:6];
    wire [2:0] rb = instruction[5:3];
    wire [15:0] operand_a = (ra == 3'd0) ? 16'h0000 : registers[ra];
    wire [15:0] operand_b = (rb == 3'd0) ? 16'h0000 : registers[rb];
    wire [15:0] alu_result =
        (opcode == 4'h2) ? (operand_a + operand_b) :
        (opcode == 4'h3) ? (operand_a ^ operand_b) :
        (opcode == 4'h4) ? (operand_a & operand_b) :
        (opcode == 4'h5) ? (operand_a | operand_b) : 16'h0000;
    integer i;

    assign execute_done = instruction_valid &&
        (((opcode == 4'h6) || (opcode == 4'h7)) ? data_ready : 1'b1);
    assign execute_branch = instruction_valid &&
        ((opcode == 4'h8) || ((opcode == 4'h9) && zero_flag));
    assign execute_branch_target = instruction[7:0];
    assign execute_halt = instruction_valid && (opcode == 4'hF);
    assign data_valid = instruction_valid && ((opcode == 4'h6) || (opcode == 4'h7));
    assign data_write_enable = (opcode == 4'h7);
    assign data_address = instruction[7:0];
    assign data_write_data = (rd == 3'd0) ? 16'h0000 : registers[rd];
    assign debug_registers = {
        registers[7], registers[6], registers[5], registers[4],
        registers[3], registers[2], registers[1], 16'h0000
    };
    assign debug_zero_flag = zero_flag;

    always @(posedge clk) begin
        if (reset) begin
            for (i = 0; i < 8; i = i + 1)
                registers[i] <= 16'h0000;
            zero_flag <= 1'b1;
        end else if (instruction_valid && execute_done && !execute_halt) begin
            case (opcode)
                4'h1: begin
                    if (rd != 3'd0) registers[rd] <= {8'h00, instruction[7:0]};
                    zero_flag <= (instruction[7:0] == 8'h00);
                end
                4'h2, 4'h3, 4'h4, 4'h5: begin
                    if (rd != 3'd0) registers[rd] <= alu_result;
                    zero_flag <= (alu_result == 16'h0000);
                end
                4'h6: begin
                    if (rd != 3'd0) registers[rd] <= data_read_data;
                    zero_flag <= (data_read_data == 16'h0000);
                end
                default: begin end
            endcase
        end
    end
endmodule
