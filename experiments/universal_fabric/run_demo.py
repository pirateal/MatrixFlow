"""Small CPU-only Universal Fabric demonstration."""
from fabric import make_full_adder, make_ripple_adder, pack_sum


def main() -> None:
    full = make_full_adder()
    print("Full adder: 1 + 1 + 1 =", full.evaluate({"a": 1, "b": 1, "cin": 1}))
    print("Full-adder LUT evaluations:", full.last_evaluation_count)

    width = 8
    adder = make_ripple_adder(width)
    a, b, cin = 173, 91, 1
    values = {
        **{f"a{i}": (a >> i) & 1 for i in range(width)},
        **{f"b{i}": (b >> i) & 1 for i in range(width)},
        "cin": cin,
    }
    result = adder.evaluate(values)
    total = pack_sum(result, width) + (result["cout"] << width)
    print(f"{a} + {b} + {cin} = {total}")
    print("LUT2 nodes:", len(adder.nodes))
    print("LUT evaluations:", adder.last_evaluation_count)
    print("Descriptor bytes (minimum):", len(adder.nodes))


if __name__ == "__main__":
    main()
