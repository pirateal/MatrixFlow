// Minimal 8-bit stored-program CPU with optional MatrixFlow state and memory layouts.
// Instruction ROM remains external and is addressed by pc.
module matrixflow_cpu8 #(
    parameter LAYOUT = 1,
    parameter MEM_LAYOUT = 0,
    parameter MEM_BANKED = 0
) (
    input wire clk,
    input wire reset,
    input wire [15:0] instruction,
    output wire [7:0] pc,
    output reg halted,
    output reg zero_flag,
    output wire debug_write_enable,
    output wire [2:0] debug_write_address,
    output wire [7:0] debug_write_data,
    output wire debug_mem_write_enable,
    output wire [3:0] debug_mem_address,
    output wire [7:0] debug_mem_write_data,
    output wire [5:0] debug_mem_bank_address
);
    localparam OP_LDI = 4'h1;
    localparam OP_ADD = 4'h2;
    localparam OP_XOR = 4'h3;
    localparam OP_AND = 4'h4;
    localparam OP_OR  = 4'h5;
    localparam OP_JMP = 4'h6;
    localparam OP_JZ  = 4'h7;
    localparam OP_LOAD= 4'h8;
    localparam OP_STORE=4'h9;
    localparam OP_LOADR=4'hA; // LOAD rd, [register[ra][5:0]]
    localparam OP_STORER=4'hB; // STORE register[rd], [register[ra][5:0]]
    localparam OP_HALT= 4'hF;

    wire [3:0] opcode = instruction[15:12];
    wire [2:0] rd = instruction[11:9];
    wire [2:0] ra = instruction[8:6];
    wire [2:0] rb = instruction[5:3];
    wire is_indirect = (opcode == OP_LOADR) || (opcode == OP_STORER);
    wire is_store = (opcode == OP_STORE) || (opcode == OP_STORER);
    wire [7:0] read_a, read_b;
    wire [2:0] read_address_a = is_store ? rd : ra;
    wire [2:0] read_address_b = is_indirect ? ra : rb;
    wire [7:0] alu_result;
    wire [7:0] memory_read_data;
    wire [5:0] memory_bus_address = is_indirect ? read_b[5:0] : {2'b00,instruction[3:0]};
    wire memory_bus_ready;
    wire memory_bus_valid;
    wire alu_zero, alu_negative, alu_carry, alu_overflow;
    wire [1:0] alu_op = (opcode == OP_ADD) ? 2'b00 :
                        (opcode == OP_XOR) ? 2'b01 :
                        (opcode == OP_AND) ? 2'b10 : 2'b11;
    wire is_alu = (opcode >= OP_ADD) && (opcode <= OP_OR);
    wire is_ldi = opcode == OP_LDI;
    wire is_load = (opcode == OP_LOAD) || (opcode == OP_LOADR);
    wire branch_taken = (opcode == OP_JMP) || ((opcode == OP_JZ) && zero_flag);
    wire [7:0] write_data = is_ldi ? instruction[7:0] :
                            is_load ? memory_read_data : alu_result;
    wire write_enable = !reset && !halted && (is_ldi || is_alu || is_load);
    wire [2:0] write_address = rd;
    wire pc_load = !reset && !halted && branch_taken;
    wire pc_enable = !reset && !halted && !branch_taken && (opcode != OP_HALT);
    wire memory_write_enable = !reset && !halted && is_store;

    assign memory_bus_valid = !reset && !halted && (is_load || is_store);
    assign debug_write_enable = write_enable;
    assign debug_write_address = write_address;
    assign debug_write_data = write_data;
    assign debug_mem_write_enable = memory_write_enable;
    assign debug_mem_address = memory_bus_address[3:0];
    assign debug_mem_bank_address = memory_bus_address;
    assign debug_mem_write_data = read_a;

    generate
      if (LAYOUT != 0) begin : g_matrixflow_state
        matrixflow_regfile8x8 rf(
          .clk(clk), .reset(reset), .write_enable(write_enable),
          .write_address(write_address), .write_data(write_data),
          .read_address_a(read_address_a), .read_address_b(read_address_b),
          .read_data_a(read_a), .read_data_b(read_b));
        matrixflow_program_counter8 pc_unit(
          .clk(clk), .reset(reset), .load(pc_load), .enable(pc_enable),
          .load_value(instruction[7:0]), .pc(pc));
      end else begin : g_conventional_state
        conventional_regfile8x8 rf(
          .clk(clk), .reset(reset), .write_enable(write_enable),
          .write_address(write_address), .write_data(write_data),
          .read_address_a(read_address_a), .read_address_b(read_address_b),
          .read_data_a(read_a), .read_data_b(read_b));
        conventional_program_counter8 pc_unit(
          .clk(clk), .reset(reset), .load(pc_load), .enable(pc_enable),
          .load_value(instruction[7:0]), .pc(pc));
      end
      if (MEM_BANKED != 0) begin : g_banked_memory
        matrixflow_banked_memory4x16x8 #(.LAYOUT(MEM_LAYOUT)) data_memory(
          .clk(clk), .valid(memory_bus_valid), .write_enable(memory_write_enable),
          .address(memory_bus_address), .write_data(read_a),
          .read_data(memory_read_data), .ready(memory_bus_ready));
      end else if (MEM_LAYOUT != 0) begin : g_matrixflow_memory
        matrixflow_data_ram16x8 data_memory(
          .clk(clk), .write_enable(memory_write_enable),
          .address(memory_bus_address[3:0]), .write_data(read_a),
          .read_data(memory_read_data));
        assign memory_bus_ready = 1'b1;
      end else begin : g_conventional_memory
        conventional_data_ram16x8 data_memory(
          .clk(clk), .write_enable(memory_write_enable),
          .address(memory_bus_address[3:0]), .write_data(read_a),
          .read_data(memory_read_data));
        assign memory_bus_ready = 1'b1;
      end
    endgenerate

    matrixflow_alu8 alu(
      .a(read_a), .b(read_b), .op(alu_op), .carry_in(1'b0),
      .result(alu_result), .carry_out(alu_carry),
      .zero(alu_zero), .negative(alu_negative), .overflow(alu_overflow));

    // Current memory implementations are explicitly zero-wait. A future
    // variable-latency target must stall PC and writeback until ready.
    always @(posedge clk) begin
      if (reset) begin
        halted <= 1'b0;
        zero_flag <= 1'b0;
      end else if (!halted) begin
        if (is_ldi)
          zero_flag <= (instruction[7:0] == 8'h00);
        else if (is_alu)
          zero_flag <= (alu_result == 8'h00);
        else if (is_load && memory_bus_ready)
          zero_flag <= (memory_read_data == 8'h00);
        if (opcode == OP_HALT)
          halted <= 1'b1;
      end
    end
endmodule
