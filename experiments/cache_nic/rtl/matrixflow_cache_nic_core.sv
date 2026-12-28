// MatrixFlow combinational FP4 NIC datapath.
// No clock or state elements are present in this module.
module matrixflow_cache_nic_core (
    input  logic        in_valid,
    output logic        in_ready,
    input  logic        out_ready,
    output logic        out_valid,
    input  logic [63:0] in_payload,
    input  logic [3:0]  in_checksum,
    input  logic [15:0] in_destination,
    output logic [63:0] out_payload,
    output logic [3:0]  out_checksum,
    output logic [15:0] out_destination,
    output logic        drop
);
    logic [3:0] calculated_in_checksum;
    logic [3:0] calculated_out_checksum;
    logic checksum_ok;

    function automatic logic [3:0] fp4_nonlinear(input logic [3:0] x);
        logic a,b,c,d;
        logic [3:0] y;
        begin
            a=x[3]; b=x[2]; c=x[1]; d=x[0];
            y[0]=1'b1;
            y[1]=c;
            y[2]=(c & ~b) | (~b & ~d) | (b & d & ~c);
            y[3]=(b & d & ~a) | (a & ~c & ~d) |
                 (c & ~a & ~d) | (d & ~a & ~c) |
                 (a & c & d & ~b);
            fp4_nonlinear=y;
        end
    endfunction

    integer i;
    always_comb begin
        calculated_in_checksum=4'h0;
        calculated_out_checksum=4'h0;
        out_payload=64'h0;
        for (i=0;i<16;i=i+1) begin
            calculated_in_checksum=calculated_in_checksum ^ in_payload[i*4 +: 4];
            out_payload[i*4 +: 4]=fp4_nonlinear(in_payload[i*4 +: 4]);
            calculated_out_checksum=calculated_out_checksum ^ out_payload[i*4 +: 4];
        end
        checksum_ok=(calculated_in_checksum==in_checksum);
        out_checksum=calculated_out_checksum;
        out_destination=in_destination;
        out_valid=in_valid && checksum_ok;
        // Invalid packets are consumed and dropped even if the egress is stalled.
        in_ready=(!in_valid) || (!checksum_ok) || out_ready;
        drop=in_valid && (!checksum_ok) && in_ready;
    end
endmodule
