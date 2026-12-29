`timescale 1ns/1ps
module tb_mf_holo_read_head;
    logic [15:0] address, target_address;
    logic [3:0] current_state, event_code;
    logic address_match;
    logic [3:0] next_state;
    integer target, value, state_value, event_value;
    integer checks;
    logic expected_match;
    logic [3:0] expected_state;

    mf_holo_read_head dut (
        .address(address),
        .target_address(target_address),
        .current_state(current_state),
        .event_code(event_code),
        .address_match(address_match),
        .next_state(next_state)
    );

    function automatic [3:0] reference_transition(input [3:0] s, input [3:0] e);
        begin
            reference_transition = s;
            case (e)
                4'd0: reference_transition = s;
                4'd1: reference_transition = (s == 4'd0) ? 4'd1 : 4'd5;
                4'd2: reference_transition = ((s == 4'd1) || (s == 4'd2) || (s == 4'd4)) ? 4'd2 : 4'd5;
                4'd3: reference_transition = ((s == 4'd1) || (s == 4'd2) || (s == 4'd3) || (s == 4'd4)) ? 4'd3 : 4'd5;
                4'd4: reference_transition = (s == 4'd6) ? 4'd6 : 4'd4;
                4'd5: reference_transition = (s == 4'd6) ? 4'd6 : 4'd5;
                4'd6: reference_transition = 4'd6;
                default: reference_transition = 4'd5;
            endcase
            if (s > 4'd6)
                reference_transition = 4'd5;
        end
    endfunction

    initial begin
        checks = 0;
        // Exhaustively verify 65,536 address values against four reference targets.
        for (target = 0; target < 4; target = target + 1) begin
            case (target)
                0: target_address = 16'h0000;
                1: target_address = 16'h0001;
                2: target_address = 16'hA55A;
                3: target_address = 16'hFFFF;
            endcase
            for (value = 0; value < 65536; value = value + 1) begin
                address = value[15:0];
                #1;
                expected_match = (address == target_address);
                if (address_match !== expected_match) begin
                    $display("FAIL address target=%h value=%h got=%b expected=%b",
                             target_address, address, address_match, expected_match);
                    $fatal(1);
                end
                checks = checks + 1;
            end
        end
        // Exhaustively verify all 16x16 FP4 state/event combinations.
        for (state_value = 0; state_value < 16; state_value = state_value + 1) begin
            for (event_value = 0; event_value < 16; event_value = event_value + 1) begin
                current_state = state_value[3:0];
                event_code = event_value[3:0];
                #1;
                expected_state = reference_transition(current_state, event_code);
                if (next_state !== expected_state) begin
                    $display("FAIL state=%0d event=%0d got=%0d expected=%0d",
                             current_state, event_code, next_state, expected_state);
                    $fatal(1);
                end
                checks = checks + 1;
            end
        end
        $display("PASS: MatrixFlow holo read-head RTL; %0d exhaustive checks", checks);
        $finish;
    end
endmodule
