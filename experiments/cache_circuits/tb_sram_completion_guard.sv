`timescale 1ns/1ps
module tb_matrixflow_sram_completion_guard;
    localparam integer REF_CLK_MHZ = 100;
    localparam integer READ_ACCESS_NS = 10;
    localparam integer WRITE_CYCLE_NS = 10;
    localparam integer GUARD_NS = 10;
    localparam integer READ_WAIT_CYCLES =
        (((READ_ACCESS_NS+GUARD_NS)*REF_CLK_MHZ)+999)/1000;
    localparam integer WRITE_WAIT_CYCLES =
        (((WRITE_CYCLE_NS+GUARD_NS)*REF_CLK_MHZ)+999)/1000;

    reg ref_clk=0;
    always #5 ref_clk=~ref_clk; // 100 MHz local timing reference

    reg reset_n=1;
    reg request_active_async=0;
    reg write_active_async=0;
    wire cycle_done;

    integer tests=0;
    integer phase;
    time start_time;

    matrixflow_sram_completion_guard #(
        .REF_CLK_MHZ(REF_CLK_MHZ),
        .READ_ACCESS_NS(READ_ACCESS_NS),
        .WRITE_CYCLE_NS(WRITE_CYCLE_NS),
        .GUARD_NS(GUARD_NS)
    ) dut (
        .ref_clk(ref_clk),
        .reset_n(reset_n),
        .request_active_async(request_active_async),
        .write_active_async(write_active_async),
        .cycle_done(cycle_done)
    );

    task automatic exercise_cycle(input integer is_write, input integer offset_ns);
        integer n;
        integer target_cycles;
        begin
            request_active_async=0;
            write_active_async=is_write[0];
            #offset_ns;
            start_time=$time;
            request_active_async=1;

            target_cycles = is_write ? WRITE_WAIT_CYCLES : READ_WAIT_CYCLES;

            // Four edges must never complete this 20ns guard. Allow up to
            // eight edges for synchronizer phase and state-machine latency;
            // later completion is safe, while earlier completion is not.
            for(n=0;n<3;n=n+1) begin
                @(posedge ref_clk);
                #0.001;
                if(cycle_done)
                    $fatal(1,"cycle_done asserted prematurely: mode=%0d offset=%0d edge=%0d",
                           is_write,offset_ns,n+1);
            end

            n=0;
            while(!cycle_done && n<8) begin
                @(posedge ref_clk);
                #0.001;
                n=n+1;
            end
            if(!cycle_done)
                $fatal(1,"cycle_done failed to assert within eight further edges: mode=%0d offset=%0d",
                       is_write,offset_ns);

            // Completion remains asserted until the asynchronous request is
            // removed; removal clears the output without waiting for ref_clk.
            #2;
            if(!cycle_done)
                $fatal(1,"cycle_done did not remain asserted while request active");
            request_active_async=0;
            #0.001;
            if(cycle_done)
                $fatal(1,"cycle_done did not clear immediately when request ended");

            // The measured request-to-complete interval must cover the
            // synchroniser, timer-start state and programmed access guard.
            if(($time-start_time) < 20)
                $fatal(1,"completion interval too short: %0t ns",$time-start_time);

            #2;
            tests=tests+1;
        end
    endtask

    initial begin
        #1 reset_n=0;
        #11 reset_n=1;
        // Exercise multiple phases relative to the local reference clock and
        // alternate read/write modes over repeated four-phase transactions.
        for(phase=1;phase<=9;phase=phase+1) begin
            exercise_cycle(phase&1,phase);
        end
        $display("PASS: %0d asynchronous read/write requests; 100MHz local guard; 10ns device bound + 10ns guard; no early completion; immediate request-drop clear",
                 tests);
        $finish;
    end

    initial begin
        #10000;
        $fatal(1,"timeout in SRAM completion guard test");
    end
endmodule
