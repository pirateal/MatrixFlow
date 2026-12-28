`timescale 1ns/1ps

module mf_async_sram_programmable_128x8_model #(
    parameter integer FUNCTION_ID = 0
) (
    input wire [6:0] address,
    input wire [7:0] data_in,
    input wire ce_n,
    input wire oe_n,
    input wire we_n,
    output reg [7:0] data_out,
    output reg cycle_done,
    output reg [31:0] write_count,
    output reg [31:0] read_count
);
    reg [7:0] mem [0:127];
    integer i;

    function [3:0] table_fn(input integer index);
        integer x, y;
        begin
            x = (index >> 4) & 15;
            y = index & 15;
            case (FUNCTION_ID)
                0: table_fn = (x + y + ((x ^ y) >> 1) + 1) & 15;
                1: table_fn = ((x ^ y) ^ ((x * y) >> 2)) & 15;
                2: table_fn = (x + y) & 15;
                3: table_fn = (x * y) & 15;
                default: table_fn = 4'h0;
            endcase
        end
    endfunction

    initial begin
        data_out = 8'h00;
        cycle_done = 1'b0;
        write_count = 0;
        read_count = 0;
        for (i=0; i<128; i=i+1)
            mem[i] = 8'h00;
    end

    // Simulation-only programmable asynchronous SRAM model. These delays
    // model a completion adapter; they are not clock cycles or a device spec.
    always @(negedge ce_n) begin
        cycle_done = 1'b0;
        if (!we_n) begin
            #5;
            if (!ce_n && oe_n && !we_n) begin
                mem[address] = data_in;
                write_count = write_count + 1;
                cycle_done = 1'b1;
            end
        end else begin
            #4;
            if (!ce_n && !oe_n && we_n) begin
                data_out = mem[address];
                read_count = read_count + 1;
                cycle_done = 1'b1;
            end
        end
    end

    always @(posedge ce_n) begin
        cycle_done = 1'b0;
        data_out = 8'h00;
    end
endmodule

module tb_matrixflow_fp4_sram_loader_array_2x2;
    reg reset_n = 0;
    reg config_mode = 1;

    reg [3:0] cfg_req = 4'b0000;
    wire [3:0] cfg_ack;
    reg [27:0] cfg_addr = 0;
    reg [31:0] cfg_data = 0;

    reg [3:0] left0_data=0, top0_data=0, left1_data=0, top1_data=0;
    reg left0_req=0, top0_req=0, left1_req=0, top1_req=0;
    wire left0_ack, top0_ack, left1_ack, top1_ack;
    wire [3:0] sink_data;
    wire sink_req;
    reg sink_ack=0;

    wire [6:0] a00,a01,a10,a11;
    wire [7:0] di00,di01,di10,di11;
    wire [7:0] do00,do01,do10,do11;
    wire ce00,oe00,we00,done00;
    wire ce01,oe01,we01,done01;
    wire ce10,oe10,we10,done10;
    wire ce11,oe11,we11,done11;
    wire [31:0] wr00,wr01,wr10,wr11;
    wire [31:0] rd00,rd01,rd10,rd11;

    integer a,b,c,d,phase,transactions,i;
    reg [3:0] v00,v01,v10,expected;

    matrixflow_fp4_sram_loader_array_2x2 dut (
        .reset_n(reset_n), .config_mode(config_mode),

        .cfg_req00(cfg_req[0]), .cfg_ack00(cfg_ack[0]),
        .cfg_addr00(cfg_addr[6:0]), .cfg_data00(cfg_data[7:0]),
        .cfg_req01(cfg_req[1]), .cfg_ack01(cfg_ack[1]),
        .cfg_addr01(cfg_addr[13:7]), .cfg_data01(cfg_data[15:8]),
        .cfg_req10(cfg_req[2]), .cfg_ack10(cfg_ack[2]),
        .cfg_addr10(cfg_addr[20:14]), .cfg_data10(cfg_data[23:16]),
        .cfg_req11(cfg_req[3]), .cfg_ack11(cfg_ack[3]),
        .cfg_addr11(cfg_addr[27:21]), .cfg_data11(cfg_data[31:24]),

        .left0_data(left0_data), .left0_req(left0_req), .left0_ack(left0_ack),
        .top0_data(top0_data), .top0_req(top0_req), .top0_ack(top0_ack),
        .left1_data(left1_data), .left1_req(left1_req), .left1_ack(left1_ack),
        .top1_data(top1_data), .top1_req(top1_req), .top1_ack(top1_ack),

        .sink_data(sink_data), .sink_req(sink_req), .sink_ack(sink_ack),

        .sram_addr00(a00), .sram_din00(di00), .sram_dout00(do00),
        .sram_ce_n00(ce00), .sram_oe_n00(oe00), .sram_we_n00(we00), .sram_done00(done00),

        .sram_addr01(a01), .sram_din01(di01), .sram_dout01(do01),
        .sram_ce_n01(ce01), .sram_oe_n01(oe01), .sram_we_n01(we01), .sram_done01(done01),

        .sram_addr10(a10), .sram_din10(di10), .sram_dout10(do10),
        .sram_ce_n10(ce10), .sram_oe_n10(oe10), .sram_we_n10(we10), .sram_done10(done10),

        .sram_addr11(a11), .sram_din11(di11), .sram_dout11(do11),
        .sram_ce_n11(ce11), .sram_oe_n11(oe11), .sram_we_n11(we11), .sram_done11(done11)
    );

    mf_async_sram_programmable_128x8_model #(.FUNCTION_ID(0)) mem00(
        .address(a00),.data_in(di00),.ce_n(ce00),.oe_n(oe00),.we_n(we00),
        .data_out(do00),.cycle_done(done00),.write_count(wr00),.read_count(rd00)
    );
    mf_async_sram_programmable_128x8_model #(.FUNCTION_ID(1)) mem01(
        .address(a01),.data_in(di01),.ce_n(ce01),.oe_n(oe01),.we_n(we01),
        .data_out(do01),.cycle_done(done01),.write_count(wr01),.read_count(rd01)
    );
    mf_async_sram_programmable_128x8_model #(.FUNCTION_ID(2)) mem10(
        .address(a10),.data_in(di10),.ce_n(ce10),.oe_n(oe10),.we_n(we10),
        .data_out(do10),.cycle_done(done10),.write_count(wr10),.read_count(rd10)
    );
    mf_async_sram_programmable_128x8_model #(.FUNCTION_ID(3)) mem11(
        .address(a11),.data_in(di11),.ce_n(ce11),.oe_n(oe11),.we_n(we11),
        .data_out(do11),.cycle_done(done11),.write_count(wr11),.read_count(rd11)
    );

    function [3:0] f0(input [3:0] x,input [3:0] y);
        begin f0=(x+y+((x^y)>>1)+1)&15; end
    endfunction
    function [3:0] f1(input [3:0] x,input [3:0] y);
        begin f1=((x^y)^((x*y)>>2))&15; end
    endfunction
    function [3:0] f2(input [3:0] x,input [3:0] y);
        begin f2=(x+y)&15; end
    endfunction
    function [3:0] f3(input [3:0] x,input [3:0] y);
        begin f3=(x*y)&15; end
    endfunction
    function [3:0] f0_entry(input integer index);
        begin f0_entry=f0((index>>4)&15,index&15); end
    endfunction
    function [3:0] f1_entry(input integer index);
        begin f1_entry=f1((index>>4)&15,index&15); end
    endfunction
    function [3:0] f2_entry(input integer index);
        begin f2_entry=f2((index>>4)&15,index&15); end
    endfunction
    function [3:0] f3_entry(input integer index);
        begin f3_entry=f3((index>>4)&15,index&15); end
    endfunction

    // Load one byte into all four banks, but each bank gets its own function.
    task automatic program_byte(input integer address);
        begin
            cfg_addr[6:0]   = address[6:0];
            cfg_addr[13:7]  = address[6:0];
            cfg_addr[20:14] = address[6:0];
            cfg_addr[27:21] = address[6:0];

            cfg_data[7:0]   = {f0_entry(2*address+1), f0_entry(2*address)};
            cfg_data[15:8]  = {f1_entry(2*address+1), f1_entry(2*address)};
            cfg_data[23:16] = {f2_entry(2*address+1), f2_entry(2*address)};
            cfg_data[31:24] = {f3_entry(2*address+1), f3_entry(2*address)};

            #1;
            cfg_req = 4'b1111;
            wait (cfg_ack === 4'b1111);
            #1;
            cfg_req = 4'b0000;
            wait (cfg_ack === 4'b0000 &&
                  ce00 && ce01 && ce10 && ce11);
            #1;
        end
    endtask

    task automatic run_one(
        input integer x0,input integer y0,input integer x1,input integer y1,input integer order
    );
        integer stall,n;
        begin
            left0_data=x0&15; top0_data=y0&15;
            left1_data=x1&15; top1_data=y1&15;
            case(order&3)
                0: begin left0_req=1; #1; top1_req=1; #1; top0_req=1; #1; left1_req=1; end
                1: begin top0_req=1; #1; left1_req=1; #1; left0_req=1; #1; top1_req=1; end
                2: begin left1_req=1; #1; top1_req=1; #1; left0_req=1; #1; top0_req=1; end
                3: begin top1_req=1; #1; left0_req=1; #1; left1_req=1; #1; top0_req=1; end
            endcase

            wait(sink_req===1'b1);
            v00=f0(left0_data,top0_data);
            v01=f1(v00,top1_data);
            v10=f2(left1_data,v00);
            expected=f3(v10,v01);
            if(sink_data!==expected)
                $fatal(1,"programmed SRAM array mismatch (%0d,%0d,%0d,%0d): got %0d expected %0d",
                       x0,y0,x1,y1,sink_data,expected);

            for(stall=0;stall<((order%7)+1);stall=stall+1) begin
                #1;
                if(sink_req!==1'b1 || sink_data!==expected)
                    $fatal(1,"sink data/request changed during backpressure");
                if(left0_ack || top0_ack || left1_ack || top1_ack)
                    $fatal(1,"boundary input acknowledged before sink acceptance");
            end

            sink_ack=1;
            wait(left0_ack && top0_ack && left1_ack && top1_ack);
            #1;
            left0_req=0; top0_req=0; left1_req=0; top1_req=0; sink_ack=0;
            wait(sink_req===1'b0);
            wait(!left0_ack && !top0_ack && !left1_ack && !top1_ack);
            #1;
            transactions=transactions+1;
        end
    endtask

    initial begin
        transactions=0;
        #2 reset_n=1;

        // Every bank receives 128 acknowledged writes before compute mode.
        for(i=0;i<128;i=i+1)
            program_byte(i);

        if(wr00!=128 || wr01!=128 || wr10!=128 || wr11!=128)
            $fatal(1,"write totals wrong: %0d,%0d,%0d,%0d",wr00,wr01,wr10,wr11);
        if(!ce00 || !ce01 || !ce10 || !ce11)
            $fatal(1,"one or more SRAM banks not idle after configuration");

        #1 config_mode=0;
        #1;
        phase=0;
        for(a=0;a<16;a=a+1)
          for(b=0;b<16;b=b+1)
            for(c=0;c<16;c=c+1)
              for(d=0;d<16;d=d+1) begin
                run_one(a,b,c,d,phase);
                phase=phase+1;
              end

        if(transactions!=65536)
            $fatal(1,"expected 65536 completed transactions, got %0d",transactions);
        if(rd00!=65536 || rd01!=65536 || rd10!=65536 || rd11!=65536)
            $fatal(1,"read totals wrong: %0d,%0d,%0d,%0d",rd00,rd01,rd10,rd11);

        $display("PASS: 512 SRAM writes loaded four different FP4 functions; 65536 end-to-end combinations; 262144 SRAM reads; fork/join; variable backpressure; no clock");
        $finish;
    end

    initial begin
        #10000000;
        $fatal(1,"timeout: SRAM programming or asynchronous array deadlock");
    end
endmodule
