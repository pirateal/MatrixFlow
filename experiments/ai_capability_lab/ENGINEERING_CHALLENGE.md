# Exhaustive 4-bit ALU engineering challenge

The Qwen 3.5 4B agent must generate a C11 implementation of ADD, SUB, XOR, AND and OR for two 4-bit operands. It must compile under GCC with -Wall -Wextra -Werror -pedantic, execute, and emit all 1,280 operation/input combinations.

The host verifier independently checks every result, carry, borrow and zero flag. A passing model must create source, compile and run through actual tool calls; text that merely resembles a tool call does not count.
