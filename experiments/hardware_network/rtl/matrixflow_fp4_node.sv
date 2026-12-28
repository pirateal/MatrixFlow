// MatrixFlow FP4 node: synthesizable combinational ALU + packet formatter.
// FP4 here means a four-bit MatrixFlow symbol (0..15), not IEEE FP4 float.
module matrixflow_fp4_node (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    input  logic [3:0] node_id,
    input  logic [3:0] dst_id,
    input  logic [3:0] a,
    input  logic [3:0] b,
    input  logic [1:0] opcode,
    input  logic [3:0] sequence_id,
    output logic       out_valid,
    output logic [31:0] packet,
    output logic [3:0] result
);
    logic [3:0] checksum;
    always_comb begin
        case (opcode)
            2'b00: result = a + b;                 // modulo-16 addition
            2'b01: result = a ^ b;                 // XOR plane
            2'b10: result = (a & b) ^ (a | {b[2:0],b[3]}); // nonlinear mix
            default: result = {a[2:0],a[3]} ^ b;   // rotate/XOR
        endcase
        checksum = 4'hA ^ 4'h5 ^ node_id ^ dst_id ^ opcode ^ result ^ sequence_id;
        packet = {8'hA5, node_id, dst_id, opcode, result, checksum, sequence_id};
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid <= 1'b0;
        else        out_valid <= in_valid;
    end
endmodule
