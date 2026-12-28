// MatrixFlow asynchronous FP4 tile.
// No clock port exists. Data is held stable for a four-phase req/ack transaction.
module mf_muller_c_element (
    input  wire reset_n,
    input  wire a,
    input  wire b,
    output reg  q
);
    // A Muller C-element: update only when both inputs agree.
    always_latch begin
        if (!reset_n)
            q <= 1'b0;
        else if (a == b)
            q <= a;
    end
endmodule

module matrixflow_fp4_async_tile (
    input  wire       reset_n,
    input  wire [3:0] left_data,
    input  wire       left_req,
    output wire       left_ack,
    input  wire [3:0] top_data,
    input  wire       top_req,
    output wire       top_ack,
    output wire [3:0] out_data,
    output wire       out_req,
    input  wire       out_ack
);
    wire joined_req;

    mf_muller_c_element join_control (
        .reset_n(reset_n),
        .a(left_req),
        .b(top_req),
        .q(joined_req)
    );

    // Both input senders retain their data until the downstream transaction
    // is acknowledged. The join request remains asserted until both reqs fall.
    assign out_req  = joined_req;
    assign left_ack = joined_req & out_ack;
    assign top_ack  = joined_req & out_ack;

    // Example nonlinear FP4 operation, modulo 16.
    assign out_data = left_data + top_data +
                      ((left_data ^ top_data) >> 1) + 4'd1;
endmodule
