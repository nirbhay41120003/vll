// xor_model.v
// Behavioral Verilog model that loads quantized weights and a sigmoid LUT
// Expects files `weights.hex` and `sig_lut.hex` in the same directory when simulating.
// Fixed-point: signed 16-bit, Q2.13 (scale = 2^13)

module xor_model(
    input wire [1:0] in_bits, // {x1, x0}
    output reg out_bit
);
    // parameters
    parameter SCALE = 13;
    parameter LUT_SIZE = 1024;

    // memories for weights and sigmoid LUT
    // We have 9 weight words for a 2-2-1 network: W1 (2*3) + W2 (3)
    reg [15:0] weights_mem [0:8];
    reg [15:0] sig_lut [0:LUT_SIZE-1];

    initial begin
        $readmemh("weights.hex", weights_mem);
        $readmemh("sig_lut.hex", sig_lut);
    end

    // Top-level registers (declare at module scope for Verilog-2001 compatibility)
    reg signed [15:0] x0, x1, b;
    reg signed [15:0] w00, w01, wb0, w10, w11, wb1, w2_0, w2_1, wb_out;
    reg signed [31:0] mul0a, mul0b, mul0c, sum0;
    reg signed [31:0] mul1a, mul1b, mul1c, sum1;
    reg signed [31:0] mul_out0, mul_out1, mul_out2, sum_out;
    reg signed [15:0] h0, h1, o;
    integer idx0, idx1, idx_out;
    integer numerator0, numerator1, numerator_out;
    integer offset;

    always @(*) begin
        // fixed-point inputs (Q2.SCALE)
        x0 = in_bits[0] ? (1 << SCALE) : 0;
        x1 = in_bits[1] ? (1 << SCALE) : 0;
        b = (1 << SCALE);

        // Extract weights (ordering must match python: W1_row0 w00,w01,b0, W1_row1 w10,w11,b1, W2 w0,w1,b)
        w00 = $signed(weights_mem[0]);
        w01 = $signed(weights_mem[1]);
        wb0 = $signed(weights_mem[2]);
        w10 = $signed(weights_mem[3]);
        w11 = $signed(weights_mem[4]);
        wb1 = $signed(weights_mem[5]);
        w2_0 = $signed(weights_mem[6]);
        w2_1 = $signed(weights_mem[7]);
        wb_out = $signed(weights_mem[8]);

        // compute hidden neuron sums: multiply (sx16 * sx16) -> 32 bits, then shift right by SCALE to keep Q2.SCALE
        mul0a = w00 * x0;
        mul0b = w01 * x1;
        mul0c = wb0 * b;
        sum0 = (mul0a + mul0b + mul0c) >>> SCALE; // sum in Q2.SCALE

        mul1a = w10 * x0;
        mul1b = w11 * x1;
        mul1c = wb1 * b;
        sum1 = (mul1a + mul1b + mul1c) >>> SCALE; // Q2.SCALE

        // Map sums into LUT index range. LUT covers [-8,8]. Input sum is in Q2.SCALE format.
        offset = (8 << SCALE);
        numerator0 = sum0 + offset;
        numerator1 = sum1 + offset;
        // clamp
        if (numerator0 < 0) numerator0 = 0;
        if (numerator0 > (16 << SCALE)) numerator0 = (16 << SCALE);
        if (numerator1 < 0) numerator1 = 0;
        if (numerator1 > (16 << SCALE)) numerator1 = (16 << SCALE);
        idx0 = (numerator0 * (LUT_SIZE - 1)) / (16 << SCALE);
        idx1 = (numerator1 * (LUT_SIZE - 1)) / (16 << SCALE);

        // read LUT (gives Q2.SCALE value)
        h0 = $signed(sig_lut[idx0]);
        h1 = $signed(sig_lut[idx1]);

        // compute output neuron sum: w2_0*h0 + w2_1*h1 + wb_out*b
        mul_out0 = w2_0 * h0;
        mul_out1 = w2_1 * h1;
        mul_out2 = wb_out * b;
        sum_out = (mul_out0 + mul_out1 + mul_out2) >>> SCALE; // Q2.SCALE

        // map sum_out into LUT for output activation
        numerator_out = sum_out + offset;
        if (numerator_out < 0) numerator_out = 0;
        if (numerator_out > (16 << SCALE)) numerator_out = (16 << SCALE);
        idx_out = (numerator_out * (LUT_SIZE - 1)) / (16 << SCALE);
        o = $signed(sig_lut[idx_out]);

        // Decision: output bit is 1 if o >= 0.5 (0.5 in Q2.SCALE = 1 << (SCALE-1))
        if (o >= (1 << (SCALE-1))) out_bit = 1'b1; else out_bit = 1'b0;
    end
endmodule
