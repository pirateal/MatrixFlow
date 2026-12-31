`timescale 1ns/1ps
module tb_von_neumann_cpu16_alu_select_compare;
    reg [3:0] opcode;
    reg [15:0] a, b;
    wire [15:0] result [0:21];
    wire carry [0:21];
    integer i, k;
    integer seed = 32'h53454C43;
    reg [31:0] random_word;
    reg [15:0] expected;
    reg expected_carry;

    genvar layout, selector;
    generate
      for (layout=0; layout<11; layout=layout+1) begin: layouts
        for (selector=0; selector<2; selector=selector+1) begin: selectors
          localparam INDEX = layout*2+selector;
          von_neumann_cpu16_alu_select_compare #(
            .ALU_LAYOUT(layout), .SELECT_LAYOUT(selector)
          ) dut (.opcode(opcode), .operand_a(a), .operand_b(b),
                 .result(result[INDEX]), .carry_out(carry[INDEX]));
        end
      end
    endgenerate

    task check;
      input [3:0] op;
      input [15:0] x, y;
      reg [16:0] full_sum;
      begin
        opcode=op; a=x; b=y;
        full_sum={1'b0,x}+{1'b0,y};
        case(op)
          4'h2: begin expected=full_sum[15:0]; expected_carry=full_sum[16]; end
          4'h3: begin expected=x^y; expected_carry=0; end
          4'h4: begin expected=x&y; expected_carry=0; end
          4'h5: begin expected=x|y; expected_carry=0; end
          default: begin expected=0; expected_carry=0; end
        endcase
        #1;
        for(k=0;k<22;k=k+1)
          if(result[k] !== expected || carry[k] !== expected_carry)
            $fatal(1,"Mismatch instance=%0d op=%h a=%h b=%h got=%h carry=%b expected=%h carry=%b",
                   k,op,x,y,result[k],carry[k],expected,expected_carry);
      end
    endtask

    initial begin
      check(4'h2,16'h0000,16'h0000);
      check(4'h2,16'hffff,16'h0001);
      check(4'h2,16'h7fff,16'h0001);
      check(4'h2,16'h0fff,16'h0001);
      check(4'h2,16'hffff,16'hffff);
      check(4'h3,16'ha55a,16'h5aa5);
      check(4'h4,16'hffff,16'h1234);
      check(4'h5,16'h8001,16'h0f0f);
      check(4'h0,16'hffff,16'hffff);
      check(4'h1,16'haaaa,16'h5555);
      check(4'hf,16'h1234,16'h5678);
      for(i=0;i<16;i=i+1) begin
        check(4'h2,16'h0001<<i,16'h0000);
        check(4'h2,16'h0000,16'h0001<<i);
        check(4'h2,16'h0001<<i,16'h0001<<i);
      end
      for(i=0;i<50000;i=i+1) begin
        random_word=$random(seed); a=random_word[15:0];
        random_word=$random(seed); b=random_word[15:0];
        check(i[1:0]==0 ? 4'h2 : i[1:0]==1 ? 4'h3 :
              i[1:0]==2 ? 4'h4 : 4'h5,a,b);
      end
      $display("PASS: 22 combinations (11 carry networks x 2 selectors), directed/default-opcode and 50000 randomized vectors");
      $finish;
    end
endmodule
