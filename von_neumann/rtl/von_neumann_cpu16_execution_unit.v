// Minimal 16-bit execution unit for the unified single-port von Neumann CPU.
// LAYOUT selects conventional word storage (0) or MatrixFlow bit planes (1).
// ISA: 0 NOP, 1 LDI, 2 ADD, 3 XOR, 4 AND, 5 OR,
//      6 LOAD, 7 STORE, 8 JMP, 9 JZ, A LOADR, B STORER,
//      C CALL, D RET, E extended (SUB/SHL/SHR/CMP), F HALT.
module von_neumann_cpu16_execution_unit #(
    parameter RF_LAYOUT = 0,
    parameter ALU_LAYOUT = 0,
    parameter STACK_TOP = 8'hFF,
    parameter STACK_BOTTOM = 8'hE0
) (
    input wire clk, input wire reset,
    input wire instruction_valid, input wire [15:0] instruction,
    input wire [7:0] program_counter,
    output wire execute_done, output wire execute_branch,
    output wire [7:0] execute_branch_target, output wire execute_halt,
    output wire data_valid, output wire data_write_enable,
    output wire [7:0] data_address, output wire [15:0] data_write_data,
    input wire data_ready, input wire [15:0] data_read_data,
    output wire [127:0] debug_registers, output wire debug_zero_flag,
    output wire [7:0] debug_stack_pointer,
    output wire debug_stack_fault, output wire debug_fault
);
    reg zero_flag;
    reg [7:0] stack_pointer;
    reg [8:0] stack_depth;
    reg stack_fault;
    reg illegal_fault;
    localparam integer STACK_CAPACITY =
        (STACK_TOP >= STACK_BOTTOM) ? (STACK_TOP - STACK_BOTTOM + 1) : 0;
    wire [3:0] opcode = instruction[15:12];
    wire [2:0] rd = instruction[11:9];
    wire [2:0] ra = instruction[8:6];
    wire [2:0] rb = instruction[5:3];
    wire [2:0] extended_operation = instruction[2:0];
    wire extended_valid = (opcode == 4'hE) && (extended_operation <= 3'd3);
    wire extended_compare = extended_valid && (extended_operation == 3'd3);
    wire illegal_instruction = (opcode == 4'hE) && !extended_valid;
    wire stack_call = (opcode == 4'hC);
    wire stack_return = (opcode == 4'hD);
    wire stack_call_valid = stack_call && (stack_depth < STACK_CAPACITY);
    wire stack_return_valid = stack_return && (stack_depth != 0);
    wire stack_fault_request =
        (stack_call && !stack_call_valid) ||
        (stack_return && !stack_return_valid);
    assign debug_stack_pointer = stack_pointer;
    assign debug_stack_fault = stack_fault;
    assign debug_fault = illegal_fault;
    // Direct STORE reads its source from rd. STORER uses read port A for
    // the source value in rd and read port B for the address held in ra.
    // LOADR reads its address base from ra through read port A.
    wire [2:0] read_address_a =
        ((opcode == 4'h7) || (opcode == 4'hB)) ? rd : ra;
    wire [2:0] read_address_b = (opcode == 4'hB) ? ra : rb;
    wire [15:0] operand_a, operand_b;
    wire [15:0] extended_result =
        (extended_operation == 3'd0) ? (operand_a - operand_b) :
        (extended_operation == 3'd1) ? (operand_a << operand_b[3:0]) :
        (extended_operation == 3'd2) ? (operand_a >> operand_b[3:0]) : 16'h0000;
    wire [15:0] alu_result;
    wire alu_carry_unused;
    von_neumann_cpu16_alu #(.ALU_LAYOUT(ALU_LAYOUT)) alu (
        .opcode(opcode), .operand_a(operand_a), .operand_b(operand_b),
        .result(alu_result), .carry_out(alu_carry_unused)
    );
    wire register_write_enable = instruction_valid && execute_done &&
        !execute_halt && (rd != 3'd0) &&
        ((opcode == 4'h1) || (opcode == 4'h2) || (opcode == 4'h3) ||
         (opcode == 4'h4) || (opcode == 4'h5) || (opcode == 4'h6) ||
         (opcode == 4'hA) || (extended_valid && !extended_compare));
    wire [15:0] register_write_data =
        (opcode == 4'h1) ? {8'h00, instruction[7:0]} :
        ((opcode == 4'h6) || (opcode == 4'hA)) ? data_read_data :
        (extended_valid ? extended_result : alu_result);

    assign execute_done = instruction_valid && (!data_valid || data_ready);
    assign execute_branch = instruction_valid &&
        ((opcode == 4'h8) || ((opcode == 4'h9) && zero_flag) ||
         stack_call_valid || stack_return_valid);
    assign execute_branch_target = (opcode == 4'hD) ? data_read_data[7:0] : instruction[7:0];
    assign execute_halt = instruction_valid &&
        ((opcode == 4'hF) || stack_fault_request || illegal_instruction);
    assign data_valid = instruction_valid &&
        ((opcode == 4'h6) || (opcode == 4'h7) || (opcode == 4'hA) || (opcode == 4'hB) ||
         stack_call_valid || stack_return_valid);
    assign data_write_enable = (opcode == 4'h7) || (opcode == 4'hB) || stack_call_valid;
    assign data_address =
        (opcode == 4'hA) ? operand_a[7:0] :
        (opcode == 4'hB) ? operand_b[7:0] :
        (opcode == 4'hC) ? stack_pointer :
        (stack_return) ? (stack_pointer + 8'd1) : instruction[7:0];
    assign data_write_data = (opcode == 4'hC) ?
        {8'h00, (program_counter + 8'd1)} : operand_a;
    assign debug_zero_flag = zero_flag;

    von_neumann_cpu16_register_file #(.LAYOUT(RF_LAYOUT)) register_file (
        .clk(clk), .reset(reset), .write_enable(register_write_enable),
        .write_address(rd), .write_data(register_write_data),
        .read_address_a(read_address_a), .read_address_b(read_address_b),
        .read_data_a(operand_a), .read_data_b(operand_b),
        .debug_registers(debug_registers)
    );

    always @(posedge clk) begin
        if (reset) begin
            stack_pointer <= STACK_TOP;
            stack_depth <= 9'd0;
            stack_fault <= 1'b0;
            illegal_fault <= 1'b0;
        end else begin
            if (instruction_valid && stack_fault_request)
                stack_fault <= 1'b1;
            if (instruction_valid && illegal_instruction)
                illegal_fault <= 1'b1;
            if (instruction_valid && execute_done && data_ready && stack_call_valid) begin
                stack_pointer <= stack_pointer - 8'd1;
                stack_depth <= stack_depth + 9'd1;
            end else if (instruction_valid && execute_done && data_ready && stack_return_valid) begin
                stack_pointer <= stack_pointer + 8'd1;
                stack_depth <= stack_depth - 9'd1;
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            zero_flag <= 1'b1;
        end else if (instruction_valid && execute_done && !execute_halt) begin
            case (opcode)
                4'h1: zero_flag <= (instruction[7:0] == 8'h00);
                4'h2, 4'h3, 4'h4, 4'h5: zero_flag <= (alu_result == 16'h0000);
                4'hE: begin
                    if (extended_valid) begin
                        if (extended_compare)
                            zero_flag <= (operand_a == operand_b);
                        else
                            zero_flag <= (extended_result == 16'h0000);
                    end
                end
                4'h6, 4'hA: zero_flag <= (data_read_data == 16'h0000);
                default: begin end
            endcase
        end
    end
endmodule
