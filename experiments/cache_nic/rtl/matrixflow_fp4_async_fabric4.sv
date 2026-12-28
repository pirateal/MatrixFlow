// Four-node MatrixFlow asynchronous FP4 fabric.
// Four independent clock-free decision nodes process permuted views of the
// same 4D input. A shared four-phase bundled-data handshake coordinates them.
// Receiver must wait for all data to settle before asserting out_ack.
module matrixflow_fp4_async_fabric4 (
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
    logic [3:0] node_grant, node_drop, node_hold, node_valid, node_ack;
    logic [1:0] node_route [0:3];
    logic [3:0] node_priority [0:3];
    logic [3:0] node_signature [0:3];

    matrixflow_fp4_async_handshake node0 (
        .in_req(in_req), .opcode(opcode), .traffic_class(traffic_class),
        .qos(qos), .congestion(congestion), .flags(flags),
        .in_ack(node_ack[0]), .out_valid(node_valid[0]),
        .grant(node_grant[0]), .drop(node_drop[0]), .hold_req(node_hold[0]),
        .route(node_route[0]), .priority_out(node_priority[0]),
        .lattice_signature(node_signature[0]), .out_ack(out_ack)
    );
    matrixflow_fp4_async_handshake node1 (
        .in_req(in_req), .opcode(traffic_class), .traffic_class(qos),
        .qos(congestion), .congestion(opcode), .flags({flags[2:0],flags[3]}),
        .in_ack(node_ack[1]), .out_valid(node_valid[1]),
        .grant(node_grant[1]), .drop(node_drop[1]), .hold_req(node_hold[1]),
        .route(node_route[1]), .priority_out(node_priority[1]),
        .lattice_signature(node_signature[1]), .out_ack(out_ack)
    );
    matrixflow_fp4_async_handshake node2 (
        .in_req(in_req), .opcode(qos), .traffic_class(congestion),
        .qos(opcode), .congestion(traffic_class), .flags({flags[1:0],flags[3:2]}),
        .in_ack(node_ack[2]), .out_valid(node_valid[2]),
        .grant(node_grant[2]), .drop(node_drop[2]), .hold_req(node_hold[2]),
        .route(node_route[2]), .priority_out(node_priority[2]),
        .lattice_signature(node_signature[2]), .out_ack(out_ack)
    );
    matrixflow_fp4_async_handshake node3 (
        .in_req(in_req), .opcode(congestion), .traffic_class(opcode),
        .qos(traffic_class), .congestion(qos), .flags({flags[0],flags[3:1]}),
        .in_ack(node_ack[3]), .out_valid(node_valid[3]),
        .grant(node_grant[3]), .drop(node_drop[3]), .hold_req(node_hold[3]),
        .route(node_route[3]), .priority_out(node_priority[3]),
        .lattice_signature(node_signature[3]), .out_ack(out_ack)
    );

    // Parallel reduction: all nodes must grant; any node may veto/drop.
    // Routes and signatures combine by XOR; priorities add modulo 16.
    always_comb begin
        out_valid = &node_valid;
        in_ack = &node_ack;
        grant = &node_grant;
        drop = |node_drop;
        hold_req = |node_hold;
        route = node_route[0] ^ node_route[1] ^ node_route[2] ^ node_route[3];
        priority_out = node_priority[0] + node_priority[1] +
                       node_priority[2] + node_priority[3];
        lattice_signature = node_signature[0] ^ node_signature[1] ^
                            node_signature[2] ^ node_signature[3];
    end
endmodule
