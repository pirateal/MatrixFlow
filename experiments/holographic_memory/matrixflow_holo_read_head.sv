// Four-bit truth-table descriptor for one two-input Boolean function.
// Index convention: truth[{a,b}], with A as the high input bit.
module mf_fp4_lut2 #(
    parameter [3:0] TRUTH = 4'h0
) (
    input wire a, input wire b, output wire y
);
    assign y = TRUTH[{a, b}];
endmodule

// Clock-free, synthesizable exact-tag validation and selection head.
module matrixflow_holo_read_head #(
    parameter integer WAYS = 8,
    parameter integer TAG_W = 16,
    parameter integer DATA_W = 32
) (
    input wire [TAG_W-1:0] query_tag,
    input wire [WAYS-1:0] valid,
    input wire [WAYS*TAG_W-1:0] tags_flat,
    input wire [WAYS*DATA_W-1:0] data_flat,
    output reg [WAYS-1:0] hit_vector,
    output reg [DATA_W-1:0] read_data,
    output reg hit,
    output reg multi_hit
);
    wire [WAYS-1:0] way_match;
    genvar w, b;
    generate
        for (w = 0; w < WAYS; w = w + 1) begin : GEN_WAY
            wire [TAG_W-1:0] equal_bits;
            for (b = 0; b < TAG_W; b = b + 1) begin : GEN_TAG_BIT
                // LUT2 descriptor 0x9 is XNOR/equality for one tag bit.
                mf_fp4_lut2 #(.TRUTH(4'h9)) u_equal (
                    .a(query_tag[b]), .b(tags_flat[w*TAG_W+b]), .y(equal_bits[b])
                );
            end
            assign way_match[w] = valid[w] & (&equal_bits);
        end
    endgenerate

    integer i;
    integer match_count;
    reg selected;
    always @* begin
        hit_vector = way_match;
        hit = |way_match;
        multi_hit = 1'b0;
        read_data = {DATA_W{1'b0}};
        match_count = 0;
        selected = 1'b0;
        for (i = 0; i < WAYS; i = i + 1) begin
            if (way_match[i]) begin
                match_count = match_count + 1;
                if (!selected) begin
                    read_data = data_flat[i*DATA_W +: DATA_W];
                    selected = 1'b1;
                end
            end
        end
        multi_hit = (match_count > 1);
    end
endmodule

module tb_matrixflow_holo_read_head;
    localparam WAYS = 8;
    localparam TAG_W = 16;
    localparam DATA_W = 32;
    reg [TAG_W-1:0] query_tag;
    reg [WAYS-1:0] valid;
    reg [WAYS*TAG_W-1:0] tags_flat;
    reg [WAYS*DATA_W-1:0] data_flat;
    wire [WAYS-1:0] hit_vector;
    wire [DATA_W-1:0] read_data;
    wire hit, multi_hit;
    integer i;
    reg a, b;
    wire [15:0] lut_outputs;
    genvar t;

    matrixflow_holo_read_head #(.WAYS(WAYS), .TAG_W(TAG_W), .DATA_W(DATA_W)) dut (
        .query_tag(query_tag), .valid(valid), .tags_flat(tags_flat),
        .data_flat(data_flat), .hit_vector(hit_vector), .read_data(read_data),
        .hit(hit), .multi_hit(multi_hit)
    );
    generate
        for (t = 0; t < 16; t = t + 1) begin : GEN_LUT_TRUTH
            mf_fp4_lut2 #(.TRUTH(t)) u_lut (.a(a), .b(b), .y(lut_outputs[t]));
        end
    endgenerate

    initial begin
        a = 0; b = 0; #1;
        for (i = 0; i < 16; i = i + 1)
            if (lut_outputs[i] !== ((i >> 0) & 1)) begin
                $display("FAIL: LUT2 %0h input 00", i); $fatal(1);
            end
        a = 0; b = 1; #1;
        for (i = 0; i < 16; i = i + 1)
            if (lut_outputs[i] !== ((i >> 1) & 1)) begin
                $display("FAIL: LUT2 %0h input 01", i); $fatal(1);
            end
        a = 1; b = 0; #1;
        for (i = 0; i < 16; i = i + 1)
            if (lut_outputs[i] !== ((i >> 2) & 1)) begin
                $display("FAIL: LUT2 %0h input 10", i); $fatal(1);
            end
        a = 1; b = 1; #1;
        for (i = 0; i < 16; i = i + 1)
            if (lut_outputs[i] !== ((i >> 3) & 1)) begin
                $display("FAIL: LUT2 %0h input 11", i); $fatal(1);
            end

        valid = 0; tags_flat = 0; data_flat = 0;
        for (i = 0; i < WAYS; i = i + 1) begin
            tags_flat[i*TAG_W +: TAG_W] = 16'h1000 + i;
            data_flat[i*DATA_W +: DATA_W] = 32'hcafe0000 + i;
        end
        query_tag = 16'hbeef; #1;
        if (hit !== 0 || read_data !== 0 || multi_hit !== 0) begin
            $display("FAIL: empty lookup"); $fatal(1);
        end

        valid[3] = 1; query_tag = 16'h1003; #1;
        if (hit !== 1 || hit_vector !== 8'b00001000 ||
            read_data !== 32'hcafe0003 || multi_hit !== 0) begin
            $display("FAIL: one-way lookup"); $fatal(1);
        end

        valid[6] = 1;
        tags_flat[6*TAG_W +: TAG_W] = 16'h1003;
        data_flat[6*DATA_W +: DATA_W] = 32'hcafe0006;
        #1;
        if (hit !== 1 || hit_vector !== 8'b01001000 ||
            read_data !== 32'hcafe0003 || multi_hit !== 1) begin
            $display("FAIL: duplicate-tag ambiguity"); $fatal(1);
        end

        $display("PASS: all 16 LUT2 functions; empty, exact and duplicate-tag read-head cases");
        $finish;
    end
endmodule
