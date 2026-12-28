module matrixflow_fp4_async_array_2x2 (
    input  wire       reset_n,

    input  wire [3:0] left0_data,
    input  wire       left0_req,
    output wire       left0_ack,

    input  wire [3:0] top0_data,
    input  wire       top0_req,
    output wire       top0_ack,

    input  wire [3:0] left1_data,
    input  wire       left1_req,
    output wire       left1_ack,

    input  wire [3:0] top1_data,
    input  wire       top1_req,
    output wire       top1_ack,

    output wire [3:0] sink_data,
    output wire       sink_req,
    input  wire       sink_ack
);
    wire [3:0] q00, q01, q10, q11;
    wire r00, r01, r10, r11;
    wire a00_left, a00_top, a01_left, a01_top;
    wire a10_left, a10_top, a11_left, a11_top;

    // Tile 00 fans its result to tile 01 and tile 10. Its downstream
    // acknowledgement is the join of both consumers' acknowledgements.
    matrixflow_fp4_async_tile t00 (
        .reset_n(reset_n),
        .left_data(left0_data), .left_req(left0_req), .left_ack(left0_ack),
        .top_data(top0_data), .top_req(top0_req), .top_ack(top0_ack),
        .out_data(q00), .out_req(r00),
        .out_ack(a01_left & a10_top)
    );

    matrixflow_fp4_async_tile t01 (
        .reset_n(reset_n),
        .left_data(q00), .left_req(r00), .left_ack(a01_left),
        .top_data(top1_data), .top_req(top1_req), .top_ack(top1_ack),
        .out_data(q01), .out_req(r01),
        .out_ack(a11_top)
    );

    matrixflow_fp4_async_tile t10 (
        .reset_n(reset_n),
        .left_data(left1_data), .left_req(left1_req), .left_ack(left1_ack),
        .top_data(q00), .top_req(r00), .top_ack(a10_top),
        .out_data(q10), .out_req(r10),
        .out_ack(a11_left)
    );

    matrixflow_fp4_async_tile t11 (
        .reset_n(reset_n),
        .left_data(q10), .left_req(r10), .left_ack(a11_left),
        .top_data(q01), .top_req(r01), .top_ack(a11_top),
        .out_data(q11), .out_req(r11),
        .out_ack(sink_ack)
    );

    assign sink_data = q11;
    assign sink_req = r11;
endmodule
