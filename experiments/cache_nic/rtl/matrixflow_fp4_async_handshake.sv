// Clock-free four-phase bundled-data handshake wrapper.
// The consumer owns completion detection and may assert out_ack only after
// out_data has settled and has been captured. No clock or internal state.
module matrixflow_fp4_async_handshake (
    input  logic       in_req,
    input  logic [3:0] opcode,
    input  logic [3:0] traffic_class,
    input  logic [3:0] qos,
    input  logic [3:0] congestion,
    input  logic [3:0] flags,
    output logic       in_ack,
    output logic       out_valid,
    output logic       grant,
    output logic       drop,
    output logic       hold_req,
    output logic [1:0] route,
    output logic [3:0] priority_out,
    output logic [3:0] lattice_signature,
    input  logic       out_ack
);
    // Bundled-data contract:
    // 1) Sender raises in_req and holds all data stable.
    // 2) Receiver waits for out_valid and output settling, captures outputs,
    //    then raises out_ack.
    // 3) in_ack follows out_ack; sender lowers in_req.
    // 4) Receiver lowers out_ack; the channel returns to idle.
    assign out_valid = in_req;
    assign in_ack = in_req & out_ack;

    matrixflow_fp4_async_controller core (
        .req_valid(in_req),
        .opcode(opcode),
        .traffic_class(traffic_class),
        .qos(qos),
        .congestion(congestion),
        .flags(flags),
        .grant(grant),
        .drop(drop),
        .hold_req(hold_req),
        .route(route),
        .priority_out(priority_out),
        .lattice_signature(lattice_signature)
    );
endmodule
