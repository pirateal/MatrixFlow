`timescale 1ns/1ps
module tb_matrixflow_fp4_async_controller;
    logic req_valid;
    logic [3:0] opcode, traffic_class, qos, congestion, flags;
    logic grant, drop, hold_req;
    logic [1:0] route;
    logic [3:0] priority_out, lattice_signature;
    integer op, cls, q, cong, idx, errors;
    logic [3:0] ro, rc, rq, rg, ca, cb, cc, cd, inter;
    logic [3:0] exp_priority, exp_signature;
    logic [1:0] exp_route;
    logic exp_grant, exp_drop, exp_hold;

    matrixflow_fp4_async_controller dut(.*);

    // Independent arithmetic reference for the FP4 nonlinear mapping.
    function automatic [3:0] ref_fp4(input integer x);
        integer v;
        begin v=(x*x + 3*x + 5) % 16; ref_fp4=v[3:0]; end
    endfunction

    task automatic check_one;
        begin
            ro=ref_fp4(opcode); rc=ref_fp4(traffic_class);
            rq=ref_fp4(qos); rg=ref_fp4(congestion);
            ca=ro ^ {rc[2:0],rc[3]};
            cb=(rq + {rg[2:0],rg[3]}) & 15;
            cc=rc ^ {rq[1:0],rq[3:2]};
            cd=rg ^ {ro[1:0],ro[3:2]};
            inter=((ca ^ cb) + (cc ^ cd)) & 15;
            exp_route=ca[1:0] ^ cc[3:2];
            exp_priority=(rq + rc - rg + flags[1]) & 15;
            exp_signature=inter ^ {ro[0],rc[1],rq[2],rg[3]};
            exp_drop=req_valid && (congestion==15) && flags[2];
            exp_grant=req_valid && !exp_drop && (congestion<13) &&
                      ((qos>=4) || (traffic_class==15)) && flags[0];
            exp_hold=req_valid && !exp_grant && !exp_drop;
            #1;
            if ({grant,drop,hold_req,route,priority_out,lattice_signature} !==
                {exp_grant,exp_drop,exp_hold,exp_route,exp_priority,exp_signature}) begin
                $display("MISMATCH op=%0d class=%0d qos=%0d congestion=%0d flags=%h",
                         op,cls,q,cong,flags);
                errors=errors+1;
            end
        end
    endtask

    initial begin
        errors=0; idx=0;
        // 16^4 = 65,536 points across the four FP4 dimensions.
        for(op=0;op<16;op=op+1)
          for(cls=0;cls<16;cls=cls+1)
            for(q=0;q<16;q=q+1)
              for(cong=0;cong<16;cong=cong+1) begin
                opcode=op[3:0]; traffic_class=cls[3:0];
                qos=q[3:0]; congestion=cong[3:0];
                req_valid=idx[0];
                flags={idx[3],idx[2],idx[1],idx[0]};
                check_one(); idx=idx+1;
              end
        if(errors!=0) $fatal(1,"FAIL errors=%0d",errors);
        $display("MATRIXFLOW_ASYNC_CONTROLLER_PASS vectors=%0d",idx);
        $finish;
    end
endmodule
