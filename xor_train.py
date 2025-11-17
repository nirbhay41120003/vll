#!/usr/bin/env python3
"""
Simple XOR trainer (pure Python, no numpy dependency).
Trains a 2-2-1 feedforward network with sigmoid activations.
After training writes:
 - weights.hex : concatenated 16-bit signed hex values (W1 row0, W1 row1, W2)
 - sig_lut.hex : sigmoid lookup table (Q2.13 signed 16-bit values) covering range [-8,8]
 - weights_info.txt : description of ordering and scaling
"""
from math import exp
import random

# Configuration
INPUTS = [(0.0,0.0),(0.0,1.0),(1.0,0.0),(1.0,1.0)]
TARGETS = [0.0,1.0,1.0,0.0]
HIDDEN = 2
LR = 0.5
EPOCHS = 12000
SCALE_BITS = 13  # fixed point fractional bits (Q2.13)
SCALE = 1 << SCALE_BITS
LUT_SIZE = 1024  # sigmoid LUT entries
LUT_MIN = -8.0
LUT_MAX = 8.0

random.seed(0)

# Utility functions
def sigmoid(x):
    # numerically stable sigmoid
    if x >= 0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = exp(x)
        return z / (1.0 + z)

# Initialize weights small random
# W1: HIDDEN x (2 inputs + bias)
W1 = [[(random.random()*2-1)*0.5 for _ in range(3)] for _ in range(HIDDEN)]
# W2: 1 x (HIDDEN + bias)
W2 = [[(random.random()*2-1)*0.5 for _ in range(HIDDEN+1)]]

# Training loop (batch gradient descent)
for epoch in range(EPOCHS):
    total_loss = 0.0
    # gradients accumulators
    dW1 = [[0.0]*3 for _ in range(HIDDEN)]
    dW2 = [[0.0]*(HIDDEN+1) for _ in range(1)]
    for x, y in zip(INPUTS, TARGETS):
        # forward
        x0, x1 = x
        inputs = [x0, x1, 1.0]  # bias
        h_net = []
        h_out = []
        for j in range(HIDDEN):
            s = sum(W1[j][i]*inputs[i] for i in range(3))
            h_net.append(s)
            h_out.append(sigmoid(s))
        out_inputs = h_out + [1.0]
        o_net = sum(W2[0][j]*out_inputs[j] for j in range(HIDDEN+1))
        o_out = sigmoid(o_net)
        # loss
        e = y - o_out
        total_loss += 0.5 * e * e
        # backprop
        delta_o = e * o_out * (1.0 - o_out)
        for j in range(HIDDEN+1):
            dW2[0][j] += delta_o * out_inputs[j]
        for j in range(HIDDEN):
            delta_h = h_out[j] * (1.0 - h_out[j]) * W2[0][j] * delta_o
            for i in range(3):
                dW1[j][i] += delta_h * inputs[i]
    # update weights
    for j in range(HIDDEN):
        for i in range(3):
            W1[j][i] += LR * dW1[j][i]
    for j in range(HIDDEN+1):
        W2[0][j] += LR * dW2[0][j]
    if epoch % 2000 == 0:
        print(f"epoch {epoch}, loss={total_loss:.6f}")

# Final evaluation
print("\nFinal evaluation on XOR:")
for x, y in zip(INPUTS, TARGETS):
    x0, x1 = x
    inputs = [x0, x1, 1.0]
    h_out = [sigmoid(sum(W1[j][i]*inputs[i] for i in range(3))) for j in range(HIDDEN)]
    o_out = sigmoid(sum(W2[0][j]* (h_out + [1.0])[j] for j in range(HIDDEN+1)))
    print(f"in={x}, target={y}, pred={o_out:.6f}")

# Quantize weights to signed 16-bit Q2.13
def quantize_to_int16(v):
    # clamp to signed 16-bit
    iv = int(round(v * SCALE))
    if iv < -32768:
        iv = -32768
    if iv > 32767:
        iv = 32767
    return iv

hex_lines = []
# Before quantizing, ensure weights fit in representable range for Q2.SCALE
max_fp = 32767.0 / SCALE  # maximum representable float
# gather all float weights
all_weights = []
for j in range(HIDDEN):
    for i in range(3):
        all_weights.append(W1[j][i])
for j in range(HIDDEN+1):
    all_weights.append(W2[0][j])
max_abs = max(abs(w) for w in all_weights)
scale_down = 1.0
if max_abs > max_fp:
    scale_down = max_fp / max_abs
    print(f"Scaling weights by {scale_down:.6f} to fit Q2.{SCALE_BITS} range (max {max_fp:.6f})")
    for j in range(HIDDEN):
        for i in range(3):
            W1[j][i] *= scale_down
    for j in range(HIDDEN+1):
        W2[0][j] *= scale_down

# W1 rows
for j in range(HIDDEN):
    for i in range(3):
        q = quantize_to_int16(W1[j][i])
        hex_lines.append(f"{(q & 0xFFFF):04x}")
# W2
for j in range(HIDDEN+1):
    q = quantize_to_int16(W2[0][j])
    hex_lines.append(f"{(q & 0xFFFF):04x}")

with open('weights.hex','w') as f:
    for h in hex_lines:
        f.write(h + '\n')

# Write a human-readable info file
with open('weights_info.txt','w') as f:
    f.write('Format: signed 16-bit two\'s complement, Q2.' + str(SCALE_BITS) + " (scale = %d)\n" % SCALE)
    f.write('Ordering: W1_row0 (w00,w01,b0), W1_row1 (w10,w11,b1), W2 (w0,w1,b)\n')
    f.write('\nFloat weights:\n')
    for j in range(HIDDEN):
        f.write('W1[%d] = %s\n' % (j, ', '.join(f"{W1[j][i]:.6f}" for i in range(3))))
    f.write('W2 = %s\n' % (', '.join(f"{W2[0][j]:.6f}" for j in range(HIDDEN+1))))

print('\nQuantized weights written to weights.hex and weights_info.txt')

# Build sigmoid LUT
lut = []
for i in range(LUT_SIZE):
    x = LUT_MIN + (LUT_MAX - LUT_MIN) * i / (LUT_SIZE - 1)
    y = sigmoid(x)
    # convert to signed Q2.13
    iv = quantize_to_int16(y)
    lut.append(f"{(iv & 0xFFFF):04x}")
with open('sig_lut.hex','w') as f:
    for h in lut:
        f.write(h + '\n')

print('Sigmoid LUT written to sig_lut.hex (size=%d range=[%g,%g])' % (LUT_SIZE, LUT_MIN, LUT_MAX))

# Also write a small CSV for verification
with open('weights.csv','w') as f:
    f.write('name,float,hex\n')
    idx = 0
    for j in range(HIDDEN):
        for i in range(3):
            f.write(f"W1_{j}{i},{W1[j][i]:.8f},{hex_lines[idx]}\n")
            idx += 1
    for j in range(HIDDEN+1):
        f.write(f"W2_{j},{W2[0][j]:.8f},{hex_lines[idx]}\n")
        idx += 1

print('\nDone.')
