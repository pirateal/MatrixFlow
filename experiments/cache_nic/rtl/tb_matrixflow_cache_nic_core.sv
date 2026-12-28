module tb_matrixflow_cache_nic_core;
    logic in_valid,in_ready,out_ready,out_valid;
    logic [63:0] in_payload,out_payload;
    logic [3:0] in_checksum,out_checksum;
    logic [15:0] in_destination,out_destination;
    logic drop;
    integer i,k,t;
    logic [63:0] expected_payload;
    logic [3:0] expected_checksum;

    matrixflow_cache_nic_core dut(.*);

    function automatic logic [3:0] fp4_ref(input logic [3:0] x);
        logic [4:0] v;
        begin v=(x*x)+(3*x)+5; fp4_ref=v[3:0]; end
    endfunction

    function automatic logic [3:0] payload_xor(input logic [63:0] p);
        integer n;
        logic [3:0] v;
        begin
            v=0;
            for(n=0;n<16;n=n+1) v=v^p[n*4 +: 4];
            payload_xor=v;
        end
    endfunction

    task automatic check_good_packet(input logic [63:0] p);
        integer n;
        begin
            in_payload=p;
            in_checksum=payload_xor(p);
            in_destination=16'hA520;
            in_valid=1;
            out_ready=1;
            #1;
            expected_payload=0;
            for(n=0;n<16;n=n+1) expected_payload[n*4 +: 4]=fp4_ref(p[n*4 +: 4]);
            expected_checksum=payload_xor(expected_payload);
            if(out_valid!==1 || in_ready!==1 || drop!==0) $fatal(1,"valid/ready handshake failure");
            if(out_payload!==expected_payload) $fatal(1,"payload mismatch input=%h got=%h expected=%h",p,out_payload,expected_payload);
            if(out_checksum!==expected_checksum) $fatal(1,"checksum mismatch");
            if(out_destination!==16'hA520) $fatal(1,"destination mismatch");
        end
    endtask

    initial begin
        in_valid=0; out_ready=0; in_payload=0; in_checksum=0; in_destination=0;
        #1;
        // Exhaust every FP4 symbol at every position.
        for(k=0;k<16;k=k+1) begin
            for(i=0;i<16;i=i+1) begin
                in_payload=0;
                in_payload[i*4 +: 4]=k[3:0];
                check_good_packet(in_payload);
            end
        end
        // Deterministic multi-symbol packet patterns.
        for(t=0;t<512;t=t+1) begin
            in_payload=0;
            for(i=0;i<16;i=i+1) in_payload[i*4 +: 4]=(t*7+i*11+(t>>2)) & 15;
            check_good_packet(in_payload);
        end
        // A corrupt ingress checksum must be consumed and dropped.
        in_payload=64'h0123456789abcdef;
        in_checksum=payload_xor(in_payload)^4'h1;
        in_valid=1; out_ready=0; #1;
        if(out_valid!==0 || in_ready!==1 || drop!==1) $fatal(1,"bad packet was not dropped cleanly");
        // A valid packet must respect downstream backpressure.
        in_checksum=payload_xor(in_payload);
        in_valid=1; out_ready=0; #1;
        if(out_valid!==1 || in_ready!==0 || drop!==0) $fatal(1,"backpressure handshake failure");
        $display("MATRIXFLOW_CACHE_NIC_RTL_PASS exhaustive_symbols=256 patterned_packets=512 checksum_drop=PASS backpressure=PASS");
        $finish;
    end
endmodule
