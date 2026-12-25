module tb_matrixflow_hierarchy_lookup_port;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst, req_valid, resp_ready;
    wire req_ready, resp_valid, resp_hit, resp_ambiguous;
    reg [3:0] req_pattern_valid;
    reg [23:0] req_pattern_mask;
    reg [191:0] req_pattern_values;
    reg [31:0] req_pattern_payloads;
    reg [47:0] req_query_coordinate;
    wire [7:0] resp_payload;
    wire [2:0] resp_comparisons, resp_matching_patterns;

    matrixflow_hierarchy_lookup_port #(
        .CANDIDATES(4), .AXIS_WIDTH(8), .PAYLOAD_WIDTH(8)
    ) dut (.*);

    task issue_request;
        begin
            @(negedge clk);
            req_valid = 1'b1;
            while (!req_ready) @(negedge clk);
            @(posedge clk);
            #1 req_valid = 1'b0;
        end
    endtask

    initial begin
        rst=1; req_valid=0; resp_ready=0;
        req_pattern_valid=4'b0001;
        req_pattern_mask=24'b0;
        req_pattern_values=192'b0;
        req_pattern_payloads=32'b0;
        req_query_coordinate=48'b0;
        req_pattern_mask[0]=1'b1;
        req_pattern_values[0 +: 8]=8'd5;
        req_pattern_payloads[0 +: 8]=8'hA5;
        req_query_coordinate[0 +: 8]=8'd5;
        repeat (2) @(posedge clk);
        @(negedge clk); rst=0;

        issue_request();
        if (!resp_valid || !resp_hit || resp_payload !== 8'hA5) begin
            $display("FAIL initial response"); $fatal(1);
        end

        // Hold the response under back-pressure and prove the next request
        // cannot overwrite its captured request state.
        @(negedge clk);
        req_valid=1'b1;
        req_query_coordinate[0 +: 8]=8'd9;
        #1;
        if (req_ready || !resp_valid || !resp_hit || resp_payload !== 8'hA5) begin
            $display("FAIL response stability under back-pressure"); $fatal(1);
        end
        repeat (3) begin
            @(posedge clk); #1;
            if (!resp_valid || !resp_hit || resp_payload !== 8'hA5) begin
                $display("FAIL held response changed"); $fatal(1);
            end
        end

        // Consume old response and accept the queued request on the same edge.
        @(negedge clk); resp_ready=1'b1;
        @(posedge clk); #1;
        if (!resp_valid || resp_hit) begin
            $display("FAIL replacement miss response"); $fatal(1);
        end
        // The replacement response is now valid. Consume it explicitly.
        @(negedge clk); req_valid=0; resp_ready=1;
        @(posedge clk); #1;
        if (resp_valid) begin
            $display("FAIL response did not retire"); $fatal(1);
        end
        @(negedge clk); resp_ready=0;

        $display("PASS: ready/valid lookup port and back-pressure");
        $finish;
    end
endmodule
