// MatrixFlow 4D FP4 asynchronous decision controller.
// Combinational only: deliberately has no clock, state, or edge-triggered storage.
module matrixflow_fp4_async_controller (
    input  logic       req_valid,
    input  logic [3:0] opcode,
    input  logic [3:0] traffic_class,
    input  logic [3:0] qos,
    input  logic [3:0] congestion,
    input  logic [3:0] flags,
    output logic       grant,
    output logic       drop,
    output logic       hold_req,
    output logic [1:0] route,
    output logic [3:0] priority_out,
    output logic [3:0] lattice_signature
);
    logic [3:0] n_opcode, n_class, n_qos, n_congestion;
    logic [3:0] cross_a, cross_b, cross_c, cross_d;
    logic [3:0] interaction;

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

    // Four independent FP4 axes feed cross-axis interactions. The
    // interaction core is intentionally small and fully combinational.
    always_comb begin
        n_opcode     = fp4_nonlinear(opcode);
        n_class      = fp4_nonlinear(traffic_class);
        n_qos        = fp4_nonlinear(qos);
        n_congestion = fp4_nonlinear(congestion);

        cross_a = n_opcode ^ {n_class[2:0],n_class[3]};
        cross_b = n_qos + {n_congestion[2:0],n_congestion[3]};
        cross_c = n_class ^ {n_qos[1:0],n_qos[3:2]};
        cross_d = n_congestion ^ {n_opcode[1:0],n_opcode[3:2]};
        interaction = (cross_a ^ cross_b) + (cross_c ^ cross_d);

        route = cross_a[1:0] ^ cross_c[3:2];
        priority_out = n_qos + n_class - n_congestion + {3'b000,flags[1]};
        lattice_signature = interaction ^ {n_opcode[0],n_class[1],n_qos[2],n_congestion[3]};

        drop = req_valid && (congestion == 4'hf) && flags[2];
        grant = req_valid && !drop && (congestion < 4'hd) &&
                ((qos >= 4'h4) || (traffic_class == 4'hf)) && flags[0];
        hold_req = req_valid && !grant && !drop;
    end
endmodule
