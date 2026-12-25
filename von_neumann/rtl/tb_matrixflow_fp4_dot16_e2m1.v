// File-driven self-checking testbench for the FP4 E2M1 dot-product unit.
`timescale 1ns/1ps
module tb_matrixflow_fp4_dot16_e2m1;
    reg [63:0] activations;
    reg [63:0] weights;
    wire signed [15:0] accum_q2;
    wire [3:0] fp4_result;
    wire overflow;
    wire inexact;
    wire underflow;

    reg [15:0] expected_accum;
    reg [3:0] expected_result;
    reg [2:0] expected_flags;
    reg [1023:0] vector_path;
    integer vector_fd;
    integer scan_result;
    integer vector_count;

    matrixflow_fp4_dot16_e2m1 #(.LANES(16)) dut (
        .activations(activations),
        .weights(weights),
        .accum_q2(accum_q2),
        .fp4_result(fp4_result),
        .overflow(overflow),
        .inexact(inexact),
        .underflow(underflow)
    );

    initial begin
        activations = 64'd0;
        weights = 64'd0;
        expected_accum = 16'd0;
        expected_result = 4'd0;
        expected_flags = 3'd0;
        vector_count = 0;

        if (!$value$plusargs("vectors=%s", vector_path))
            $fatal(1, "missing +vectors=<file> argument");

        vector_fd = $fopen(vector_path, "r");
        if (vector_fd == 0)
            $fatal(1, "could not open vector file: %0s", vector_path);

        while (!$feof(vector_fd)) begin
            scan_result = $fscanf(vector_fd, "%h %h %h %h %h\n",
                                   activations, weights, expected_accum,
                                   expected_result, expected_flags);
            if (scan_result == 5) begin
                #1;
                if (accum_q2 !== expected_accum)
                    $fatal(1, "accumulator mismatch vector %0d: got %h expected %h",
                           vector_count, accum_q2, expected_accum);
                if (fp4_result !== expected_result)
                    $fatal(1, "FP4 result mismatch vector %0d: got %h expected %h",
                           vector_count, fp4_result, expected_result);
                if ({overflow, inexact, underflow} !== expected_flags)
                    $fatal(1, "flag mismatch vector %0d: got %b expected %b",
                           vector_count, {overflow, inexact, underflow}, expected_flags);
                vector_count = vector_count + 1;
            end else if (scan_result != -1) begin
                $fatal(1, "malformed vector file at vector %0d", vector_count);
            end
        end
        $fclose(vector_fd);

        if (vector_count == 0)
            $fatal(1, "no vectors were checked");

        $display("FP4_DOT16_PASS vectors=%0d", vector_count);
        $finish;
    end
endmodule
