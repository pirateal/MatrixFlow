// Parameterised recurrent FP4 lattice: LAYERS x 4x4 cells.
// Each layer reads itself and the next layer (cyclic cross-layer feedback).
// All layer outputs write inactive banks; one global handshake commits all.
module matrixflow_recurrent_fp4_lattice #(
    parameter integer LAYERS = 1
) (
    input wire clk, reset, start,
    input wire [8:0] step_count,
    input wire [LAYERS*64-1:0] initial_state,
    output reg busy, done, error,
    output wire step_event_valid,
    input wire step_event_ready,
    output wire [LAYERS*16-1:0] cell_done_mask,
    output reg [8:0] steps_completed,
    output wire [LAYERS*64-1:0] result_state,
    output reg active_bank
);
    localparam [1:0] IDLE=0, COMPUTE=1, WAIT_EVENT=2;
    reg [1:0] state;
    reg [8:0] remaining_steps;
    reg [3:0] banks [0:LAYERS*32-1];
    wire [LAYERS*64-1:0] computed;
    assign step_event_valid=(state==WAIT_EVENT);
    assign cell_done_mask=step_event_valid ? {LAYERS*16{1'b1}} : {LAYERS*16{1'b0}};

    genvar l,i;
    generate for(l=0;l<LAYERS;l=l+1) begin: gen_layer
        localparam integer P=(l+1)%LAYERS;
        localparam [63:0] W=(l%2==0)?64'h0000009129119192:64'h0000001912991912;
        for(i=0;i<16;i=i+1) begin: gen_cell
            localparam integer X=i%4;
            localparam integer Y=i/4;
            localparam integer OWN=l*32;
            localparam integer OTHER=P*32;
            wire [3:0] c, left_v, right_v, up_v, down_v;
            wire [3:0] pc, pl, pr, pu, pd;
            wire [63:0] lanes;
            wire [3:0] result_fp4;
            wire signed [15:0] accum;
            assign c=banks[OWN+(active_bank?16:0)+i];
            assign pc=banks[OTHER+(active_bank?16:0)+i];
            if(X==0) begin assign left_v=c; assign pl=pc; end
            else begin assign left_v=banks[OWN+(active_bank?16:0)+i-1]; assign pl=banks[OTHER+(active_bank?16:0)+i-1]; end
            if(X==3) begin assign right_v=c; assign pr=pc; end
            else begin assign right_v=banks[OWN+(active_bank?16:0)+i+1]; assign pr=banks[OTHER+(active_bank?16:0)+i+1]; end
            if(Y==0) begin assign up_v=c; assign pu=pc; end
            else begin assign up_v=banks[OWN+(active_bank?16:0)+i-4]; assign pu=banks[OTHER+(active_bank?16:0)+i-4]; end
            if(Y==3) begin assign down_v=c; assign pd=pc; end
            else begin assign down_v=banks[OWN+(active_bank?16:0)+i+4]; assign pd=banks[OTHER+(active_bank?16:0)+i+4]; end
            assign lanes={24'b0,pd,pu,pr,pl,pc,down_v,up_v,right_v,left_v,c};
            matrixflow_fp4_dot16_e2m1 dot (
                .activations(lanes), .weights(W), .accum_q2(accum),
                .fp4_result(result_fp4), .overflow(), .inexact(), .underflow()
            );
            assign computed[l*64+4*i +:4]=result_fp4;
            assign result_state[l*64+4*i +:4]=banks[OWN+(active_bank?16:0)+i];
        end
    end endgenerate

    integer k;
    always @(posedge clk) begin
        if(reset) begin
            state<=IDLE; remaining_steps<=0; steps_completed<=0;
            active_bank<=0; busy<=0; done<=0; error<=0;
            for(k=0;k<LAYERS*32;k=k+1) banks[k]<=0;
        end else begin
            case(state)
                IDLE: begin
                    busy<=0;
                    if(start) begin
                        done<=0; error<=0; steps_completed<=0;
                        if(step_count==0 || step_count>256) error<=1;
                        else begin
                            for(k=0;k<LAYERS*16;k=k+1)
                                banks[(k/16)*32+(k%16)]<=initial_state[4*k +:4];
                            active_bank<=0; remaining_steps<=step_count;
                            busy<=1; state<=COMPUTE;
                        end
                    end
                end
                COMPUTE: begin
                    for(k=0;k<LAYERS*16;k=k+1)
                        banks[(k/16)*32+(active_bank?0:16)+(k%16)]<=computed[4*k +:4];
                    state<=WAIT_EVENT;
                end
                WAIT_EVENT: if(step_event_ready) begin
                    active_bank<=~active_bank;
                    steps_completed<=steps_completed+1'b1;
                    if(remaining_steps==1) begin
                        remaining_steps<=0; busy<=0; done<=1; state<=IDLE;
                    end else begin
                        remaining_steps<=remaining_steps-1'b1; state<=COMPUTE;
                    end
                end
                default: begin state<=IDLE; busy<=0; error<=1; end
            endcase
        end
    end
endmodule
