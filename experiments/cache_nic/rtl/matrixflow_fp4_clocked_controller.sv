// Clocked reference implementation of the same MatrixFlow FP4 decision core.
// One-cycle registered outputs; accepts one request per clock after reset.
module matrixflow_fp4_clocked_controller (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       req_valid,
    input  logic [3:0] opcode,
    input  logic [3:0] traffic_class,
    input  logic [3:0] qos,
    input  logic [3:0] congestion,
    input  logic [3:0] flags,
    output logic       out_valid,
    output logic       grant,
    output logic       drop,
    output logic       hold_req,
    output logic [1:0] route,
    output logic [3:0] priority_out,
    output logic [3:0] lattice_signature
);
    logic c_grant, c_drop, c_hold;
    logic [1:0] c_route;
    logic [3:0] c_priority, c_signature;

    matrixflow_fp4_async_controller core (
        .req_valid(req_valid), .opcode(opcode),
        .traffic_class(traffic_class), .qos(qos),
        .congestion(congestion), .flags(flags),
        .grant(c_grant), .drop(c_drop), .hold_req(c_hold),
        .route(c_route), .priority_out(c_priority),
        .lattice_signature(c_signature)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            grant <= 1'b0;
            drop <= 1'b0;
            hold_req <= 1'b0;
            route <= '0;
            priority_out <= '0;
            lattice_signature <= '0;
        end else begin
            out_valid <= req_valid;
            grant <= c_grant;
            drop <= c_drop;
            hold_req <= c_hold;
            route <= c_route;
            priority_out <= c_priority;
            lattice_signature <= c_signature;
        end
    end
endmodule
