module matrixflow_fp4_lut_async_tile #(
    parameter [1023:0] LOGIC_TABLE = 1024'hfeeddccbbaa99887eddccbbaa9988776edbacb98a9768754dca9ba8798657643dccb766598873221cbba655487762110cb986532875421feba875421764310edbaa99887feeddccba9988776eddccbbaa9768754edbacb9898657643dca9ba8798873221dccb766587762110cbba6554875421fecb986532764310edba875421
) (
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
    wire [9:0] bit_offset = {left_data, top_data, 2'b00};

    mf_muller_c_element join_control (
        .reset_n(reset_n),
        .a(left_req),
        .b(top_req),
        .q(joined_req)
    );

    // Each truth-table entry is one FP4 nibble. The address is formed
    // directly from the two FP4 inputs; no clock is used on this data path.
    assign out_data = LOGIC_TABLE[bit_offset +: 4];
    assign out_req  = joined_req;
    assign left_ack = joined_req & out_ack;
    assign top_ack  = joined_req & out_ack;
endmodule
