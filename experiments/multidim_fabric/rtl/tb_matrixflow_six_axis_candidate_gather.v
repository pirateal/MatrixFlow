module tb_matrixflow_six_axis_candidate_gather;
    localparam DEPTH=3, LIMIT=4, IDW=8;
    reg [6*DEPTH-1:0] bucket_valid;
    reg [6*DEPTH*IDW-1:0] bucket_candidate_ids;
    reg [5:0] bucket_overflow;
    wire [LIMIT-1:0] candidate_valid;
    wire [LIMIT*IDW-1:0] candidate_ids;
    wire [2:0] candidate_count;
    wire overflow;
    matrixflow_six_axis_candidate_gather #(
        .BUCKET_DEPTH(DEPTH), .CANDIDATE_LIMIT(LIMIT), .ID_WIDTH(IDW)
    ) dut (.*);

    task put_id(input integer axis, input integer slot, input [7:0] id);
        begin
            bucket_valid[axis*DEPTH+slot]=1'b1;
            bucket_candidate_ids[(axis*DEPTH+slot)*IDW +: IDW]=id;
        end
    endtask

    initial begin
        bucket_valid=0; bucket_candidate_ids=0; bucket_overflow=0;
        // Same pattern appears in multiple axis buckets; emit it once.
        put_id(0,0,8'd7); put_id(1,0,8'd7); put_id(2,0,8'd9);
        put_id(4,1,8'd11);
        #1;
        if (overflow || candidate_count != 3 || candidate_valid != 4'b0111 ||
            candidate_ids[0 +: 8] != 7 || candidate_ids[8 +: 8] != 9 ||
            candidate_ids[16 +: 8] != 11) begin
            $display("FAIL deduplicate/compact: count=%0d overflow=%b ids=%h",candidate_count,overflow,candidate_ids); $fatal(1);
        end

        // A fifth unique ID must be explicitly flagged, never silently accepted.
        put_id(3,0,8'd13); put_id(5,0,8'd15);
        #1;
        if (!overflow || candidate_count != LIMIT) begin
            $display("FAIL capacity overflow: count=%0d overflow=%b",candidate_count,overflow); $fatal(1);
        end

        // Any upstream bucket truncation/overflow poisons the whole candidate set.
        bucket_valid=0; bucket_overflow=6'b000100;
        #1;
        if (!overflow || candidate_count != 0) begin
            $display("FAIL upstream bucket overflow propagation"); $fatal(1);
        end
        $display("PASS: six-axis candidate gather, deduplication and explicit overflow");
        $finish;
    end
endmodule
