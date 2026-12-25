module tb_matrixflow_six_axis_lookup_pipeline;
    localparam DEPTH=2, LIMIT=4, STORE=16, IDW=8, AXW=8, PW=8;
    reg clk=0, rst=1, req_valid=0, resp_ready=0;
    always #5 clk=~clk;
    wire req_ready, resp_valid, resp_hit, resp_ambiguous, resp_overflow;
    wire [PW-1:0] resp_payload;
    wire [2:0] resp_comparisons, resp_matching_patterns, resp_candidate_count;
    reg [6*DEPTH-1:0] bucket_valid=0;
    reg [6*DEPTH*IDW-1:0] bucket_candidate_ids=0;
    reg [5:0] bucket_overflow=0;
    reg [STORE-1:0] store_valid=0;
    reg [STORE*6-1:0] store_masks=0;
    reg [STORE*6*AXW-1:0] store_values=0;
    reg [STORE*PW-1:0] store_payloads=0;
    reg [6*AXW-1:0] query_coordinate=0;

    matrixflow_six_axis_lookup_pipeline #(
        .BUCKET_DEPTH(DEPTH), .CANDIDATE_LIMIT(LIMIT),
        .PATTERN_STORE_SIZE(STORE), .ID_WIDTH(IDW),
        .AXIS_WIDTH(AXW), .PAYLOAD_WIDTH(PW)
    ) dut (
        .clk(clk), .rst(rst), .req_valid(req_valid), .req_ready(req_ready),
        .req_bucket_valid(bucket_valid), .req_bucket_candidate_ids(bucket_candidate_ids),
        .req_bucket_overflow(bucket_overflow), .req_store_valid(store_valid),
        .req_store_masks(store_masks), .req_store_values(store_values),
        .req_store_payloads(store_payloads), .req_query_coordinate(query_coordinate),
        .resp_valid(resp_valid), .resp_ready(resp_ready), .resp_hit(resp_hit),
        .resp_ambiguous(resp_ambiguous), .resp_overflow(resp_overflow),
        .resp_payload(resp_payload), .resp_comparisons(resp_comparisons),
        .resp_matching_patterns(resp_matching_patterns), .resp_candidate_count(resp_candidate_count)
    );

    task put_bucket(input integer axis, input integer slot, input [7:0] id);
        begin
            bucket_valid[axis*DEPTH+slot]=1'b1;
            bucket_candidate_ids[(axis*DEPTH+slot)*IDW +: IDW]=id;
        end
    endtask

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst=0;
        store_valid[7]=1; store_masks[7*6 +: 6]=6'b000011;
        store_values[(7*6+0)*AXW +: AXW]=5;
        store_values[(7*6+1)*AXW +: AXW]=3;
        store_payloads[7*PW +: PW]=8'hA5;
        store_valid[9]=1; store_masks[9*6 +: 6]=6'b000010;
        store_values[(9*6+1)*AXW +: AXW]=3; store_payloads[9*PW +: PW]=8'hB6;
        query_coordinate[0 +: AXW]=5; query_coordinate[AXW +: AXW]=3;
        put_bucket(0,0,8'd7); put_bucket(2,0,8'd9);

        // Request 1: specific match. It is captured, then returned one cycle later.
        req_valid=1;
        if (!req_ready) $fatal(1,"request 1 should be ready");
        @(posedge clk); #1;
        @(negedge clk); req_valid=0;
        if (resp_valid) $fatal(1,"response arrived without pipeline latency");
        @(posedge clk); #1;
        if (!resp_valid || !resp_hit || resp_ambiguous || resp_overflow || resp_payload!==8'hA5)
            $fatal(1,"first pipelined response incorrect");
        if (resp_candidate_count!=2 || resp_comparisons!=2 || resp_matching_patterns!=2)
            $fatal(1,"first response counters incorrect");

        // Hold response 1 while a second request enters the input stage.
        @(negedge clk); resp_ready=0;
        store_masks[7*6 +: 6]=6'b000001; // now both records match at equal specificity
        req_valid=1;
        if (!req_ready) $fatal(1,"pipeline should accept one buffered request under response stall");
        @(posedge clk); #1;
        @(negedge clk); req_valid=0;
        if (!resp_valid || resp_payload!==8'hA5 || !resp_hit)
            $fatal(1,"stalled response changed");
        if (req_ready) $fatal(1,"pipeline accepted beyond its one-entry input stage");
        repeat (2) begin
            @(posedge clk); #1;
            if (!resp_valid || resp_payload!==8'hA5 || !resp_hit)
                $fatal(1,"response was not stable under back-pressure");
            if (req_ready) $fatal(1,"request ready asserted while both stages blocked");
        end

        // Retire response 1; response 2 replaces it on the same edge.
        @(negedge clk); resp_ready=1;
        @(posedge clk); #1;
        if (!resp_valid || resp_hit || !resp_ambiguous || resp_overflow || resp_payload!==0)
            $fatal(1,"second ambiguous response incorrect");
        if (resp_matching_patterns!=2) $fatal(1,"ambiguity match count incorrect");

        // Drain the final response.
        @(negedge clk); resp_ready=1;
        @(posedge clk); #1;
        if (resp_valid) $fatal(1,"response did not retire");
        $display("PASS: registered six-axis pipeline latency, throughput and back-pressure");
        $finish;
    end
endmodule
