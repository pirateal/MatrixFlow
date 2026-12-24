// Adder-only harness: isolates carry topology from ALU opcode decode/mux logic.
// LAYOUT 0 native, 1 four 4-bit group CLA, 2 bit-level Kogge-Stone, 3 Brent-Kung.
module matrixflow_adder16_compare #(
    parameter LAYOUT = 0
) (
    input wire [15:0] a, b,
    input wire carry_in,
    output wire [15:0] sum,
    output wire carry_out
);
generate
if (LAYOUT == 0) begin: native
    wire [16:0] value = {1'b0,a} + {1'b0,b} + carry_in;
    assign sum = value[15:0];
    assign carry_out = value[16];
end else if (LAYOUT == 1) begin: grouped
    matrixflow_group_prefix_adder16 core(
        .a(a), .b(b), .carry_in(carry_in), .sum(sum), .carry_out(carry_out)
    );
end else if (LAYOUT == 2) begin: kogge_stone
    wire [15:0] p0 = a ^ b;
    wire [15:0] g0 = a & b;
    wire [15:0] p1, g1, p2, g2, p3, g3, p4, g4;
    genvar i1, i2, i3, i4;
    for (i1=0; i1<16; i1=i1+1) begin: stage1
        if (i1>=1) begin
            assign g1[i1]=g0[i1] | (p0[i1]&g0[i1-1]);
            assign p1[i1]=p0[i1]&p0[i1-1];
        end else begin assign g1[i1]=g0[i1]; assign p1[i1]=p0[i1]; end
    end
    for (i2=0; i2<16; i2=i2+1) begin: stage2
        if (i2>=2) begin
            assign g2[i2]=g1[i2] | (p1[i2]&g1[i2-2]);
            assign p2[i2]=p1[i2]&p1[i2-2];
        end else begin assign g2[i2]=g1[i2]; assign p2[i2]=p1[i2]; end
    end
    for (i3=0; i3<16; i3=i3+1) begin: stage3
        if (i3>=4) begin
            assign g3[i3]=g2[i3] | (p2[i3]&g2[i3-4]);
            assign p3[i3]=p2[i3]&p2[i3-4];
        end else begin assign g3[i3]=g2[i3]; assign p3[i3]=p2[i3]; end
    end
    for (i4=0; i4<16; i4=i4+1) begin: stage4
        if (i4>=8) begin
            assign g4[i4]=g3[i4] | (p3[i4]&g3[i4-8]);
            assign p4[i4]=p3[i4]&p3[i4-8];
        end else begin assign g4[i4]=g3[i4]; assign p4[i4]=p3[i4]; end
    end
    assign sum[0] = p0[0] ^ carry_in;
    genvar bitpos;
    for (bitpos=1; bitpos<16; bitpos=bitpos+1) begin: sums
        assign sum[bitpos] = p0[bitpos] ^ (g4[bitpos-1] | (p4[bitpos-1]&carry_in));
    end
    assign carry_out = g4[15] | (p4[15]&carry_in);
end else begin: brent_kung
    matrixflow_brent_kung_adder #(.WIDTH(16)) core(
        .a(a), .b(b), .carry_in(carry_in), .sum(sum), .carry_out(carry_out)
    );
end
endgenerate
endmodule
