module tb_matrixflow_six_axis_lookup_engine;
    localparam DEPTH=2, LIMIT=4, STORE=16, IDW=8, AXW=8, PW=8;
    reg [6*DEPTH-1:0] bucket_valid;
    reg [6*DEPTH*IDW-1:0] bucket_candidate_ids;
    reg [5:0] bucket_overflow;
    reg [STORE-1:0] store_valid;
    reg [STORE*6-1:0] store_masks;
    reg [STORE*6*AXW-1:0] store_values;
    reg [STORE*PW-1:0] store_payloads;
    reg [6*AXW-1:0] query_coordinate;
    wire hit, ambiguous, overflow;
    wire [PW-1:0] payload;
    wire [2:0] comparisons, matching_patterns, candidate_count;

    matrixflow_six_axis_lookup_engine #(
        .BUCKET_DEPTH(DEPTH), .CANDIDATE_LIMIT(LIMIT),
        .PATTERN_STORE_SIZE(STORE), .ID_WIDTH(IDW),
        .AXIS_WIDTH(AXW), .PAYLOAD_WIDTH(PW)
    ) dut (.*);

    task put_bucket(input integer axis, input integer slot, input [7:0] id);
        begin
            bucket_valid[axis*DEPTH+slot]=1'b1;
            bucket_candidate_ids[(axis*DEPTH+slot)*IDW +: IDW]=id;
        end
    endtask

    initial begin
        bucket_valid=0; bucket_candidate_ids=0; bucket_overflow=0;
        store_valid=0; store_masks=0; store_values=0; store_payloads=0;
        query_coordinate=0;
        // Pattern 7 matches X=5,Y=3 (specificity 2); pattern 9 matches Y=3 (specificity 1).
        store_valid[7]=1; store_masks[7*6 +: 6]=6'b000011;
        store_values[(7*6+0)*AXW +: AXW]=5;
        store_values[(7*6+1)*AXW +: AXW]=3;
        store_payloads[7*PW +: PW]=8'hA5;
        store_valid[9]=1; store_masks[9*6 +: 6]=6'b000010;
        store_values[(9*6+1)*AXW +: AXW]=3; store_payloads[9*PW +: PW]=8'hB6;
        store_valid[11]=1; store_masks[11*6 +: 6]=6'b000001;
        store_values[(11*6+0)*AXW +: AXW]=99; store_payloads[11*PW +: PW]=8'hCC;
        query_coordinate[0 +: AXW]=5; query_coordinate[AXW +: AXW]=3;
        put_bucket(0,0,8'd7); put_bucket(1,0,8'd7);
        put_bucket(2,0,8'd9); put_bucket(5,1,8'd11);
        #2;
        if (overflow || !hit || ambiguous || payload !== 8'hA5 ||
            candidate_count != 3 || comparisons != 3 || matching_patterns != 2) begin
            $display("FAIL unique most-specific lookup: hit=%b amb=%b ovf=%b payload=%h candidates=%0d compares=%0d matches=%0d",hit,ambiguous,overflow,payload,candidate_count,comparisons,matching_patterns); $fatal(1);
        end

        // Equal-specificity matching records must be reported as ambiguous.
        store_masks[7*6 +: 6]=6'b000001;
        #2;
        if (overflow || hit || !ambiguous || payload !== 0 || matching_patterns != 2) begin
            $display("FAIL equal-specificity ambiguity: hit=%b amb=%b ovf=%b payload=%h matches=%0d",hit,ambiguous,overflow,payload,matching_patterns); $fatal(1);
        end

        // A missing pattern record is a corrupt directory pointer, not a miss.
        bucket_valid=0; put_bucket(4,0,8'd12);
        #2;
        if (!overflow || hit || payload !== 0) begin
            $display("FAIL invalid record pointer must poison result"); $fatal(1);
        end

        // A bucket overflow must prevent a false authoritative miss/hit.
        bucket_valid=0; bucket_overflow=6'b000001;
        #2;
        if (!overflow || hit) begin
            $display("FAIL bucket overflow propagation"); $fatal(1);
        end
        $display("PASS: six-axis bucket gather, record fetch and comparator integration");
        $finish;
    end
endmodule
