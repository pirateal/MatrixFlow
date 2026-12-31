`timescale 1ns/1ps
module tb_von_neumann_cpu16_alu;
    reg [3:0] opcode;
    reg [15:0] a, b;
    wire [15:0] ref_result, lattice_result, prefix_result, bk_result, hybrid_result;
    wire ref_carry, lattice_carry, prefix_carry, bk_carry, hybrid_carry;
    integer i;
    integer seed = 32'h4D46414C;
    reg [31:0] random_word;
    reg [15:0] expected;
    reg expected_carry;

    von_neumann_cpu16_alu #(.ALU_LAYOUT(0)) reference (
        .opcode(opcode), .operand_a(a), .operand_b(b),
        .result(ref_result), .carry_out(ref_carry)
    );
    von_neumann_cpu16_alu #(.ALU_LAYOUT(1)) lattice (
        .opcode(opcode), .operand_a(a), .operand_b(b),
        .result(lattice_result), .carry_out(lattice_carry)
    );

    von_neumann_cpu16_alu #(.ALU_LAYOUT(2)) prefix (
        .opcode(opcode), .operand_a(a), .operand_b(b),
        .result(prefix_result), .carry_out(prefix_carry)
    );

    von_neumann_cpu16_alu #(.ALU_LAYOUT(3)) brent_kung (
        .opcode(opcode), .operand_a(a), .operand_b(b),
        .result(bk_result), .carry_out(bk_carry)
    );

    // Layout 4: direct local 4-bit carry equations with parallel group prefix.
    von_neumann_cpu16_alu #(.ALU_LAYOUT(4)) hybrid (
        .opcode(opcode), .operand_a(a), .operand_b(b),
        .result(hybrid_result), .carry_out(hybrid_carry)
    );

    task check;
        input [3:0] op;
        input [15:0] x;
        input [15:0] y;
        reg [16:0] full_sum;
        begin
            opcode = op;
            a = x;
            b = y;
            full_sum = {1'b0,x} + {1'b0,y};
            case (op)
                4'h2: begin expected = full_sum[15:0]; expected_carry = full_sum[16]; end
                4'h3: begin expected = x ^ y; expected_carry = 1'b0; end
                4'h4: begin expected = x & y; expected_carry = 1'b0; end
                4'h5: begin expected = x | y; expected_carry = 1'b0; end
                default: begin expected = 16'h0000; expected_carry = 1'b0; end
            endcase
            #1;
            if (ref_result !== expected || lattice_result !== expected || prefix_result !== expected || bk_result !== expected || hybrid_result !== expected ||
                ref_carry !== expected_carry || lattice_carry !== expected_carry || prefix_carry !== expected_carry || bk_carry !== expected_carry || hybrid_carry !== expected_carry)
                $fatal(1, "ALU mismatch op=%h a=%h b=%h ref=%h lattice=%h prefix=%h brent-kung=%h hybrid=%h expected=%h carry=%b/%b/%b/%b/%b expected=%b",
                    op,x,y,ref_result,lattice_result,prefix_result,bk_result,hybrid_result,expected,ref_carry,lattice_carry,prefix_carry,bk_carry,hybrid_carry,expected_carry);
        end
    endtask

    initial begin
        check(4'h2,16'h0000,16'h0000);
        check(4'h2,16'hFFFF,16'h0001);
        check(4'h2,16'h7FFF,16'h0001);
        check(4'h2,16'h0FFF,16'h0001);
        check(4'h2,16'hFFFF,16'hFFFF);
        check(4'h3,16'hA55A,16'h5AA5);
        check(4'h4,16'hFFFF,16'h1234);
        check(4'h5,16'h8001,16'h0F0F);

        // Every single-bit pair is covered in both operand positions.
        for (i = 0; i < 16; i = i + 1) begin
            check(4'h2,16'h0001 << i,16'h0000);
            check(4'h2,16'h0000,16'h0001 << i);
            check(4'h2,16'h0001 << i,16'h0001 << i);
        end

        // Deterministic randomized arithmetic and logic verification.
        for (i = 0; i < 50000; i = i + 1) begin
            random_word = $random(seed);
            a = random_word[15:0];
            random_word = $random(seed);
            b = random_word[15:0];
            check(i[1:0] == 0 ? 4'h2 :
                  i[1:0] == 1 ? 4'h3 :
                  i[1:0] == 2 ? 4'h4 : 4'h5, a, b);
        end
        $display("PASS: five production ALU layouts (native, 4x4 group-lattice, Kogge-Stone, Brent-Kung, hybrid 4x4 prefix) match on directed and 50000 deterministic randomized cases");
        $finish;
    end
endmodule
