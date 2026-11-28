# Mul Pipeline Schedule

## File Description

`mul_pipeline_schedule.csv` is the pipeline schedule table for the **Mul operator**.

---

## Input Variables

| Variable | Meaning | Description |
|----------|---------|-------------|
| **I** | Input | input_tensor (multiplicand) |
| **O** | Other | other_tensor (multiplier) |

---

## Computation

```
output = input * other
```

Very simple - just one FPMUL operation!

---

## Pipeline Schedule (batch=4)

### Symbol Legend

| Symbol | Meaning |
|--------|---------|
| `I0, I1, I2, I3` | 4 input data elements (batch) |
| `O0, O1, O2, O3` | 4 other data elements |
| `I0*O0` | Result of batch 0 |

### Hardware Units

| Unit | Function | Latency |
|------|----------|---------|
| **FPMUL** | Floating-point multiply | 4 cycles |

### Data Flow

```
IN -> DL1 -> DL2 -> OUT
 |     |      |      |
Cyc0  Cyc1  Cyc2   Cyc3
```

---

## Timing Summary

| Phase | Cycle Range | Description |
|-------|-------------|-------------|
| Compute | 0-6 | I*O for all 4 batches |

### Total Cycles

- **First batch completion**: 4 cycles
- **All 4 batches**: 7 cycles (pipeline mode)
- **Throughput**: 1 result per cycle after initial latency

---

## Comparison with Div

| Operator | Computation | Cycles (4 batches) |
|----------|-------------|-------------------|
| **Mul** | I * O | ~7 |
| **Div** | N / D (Newton iteration) | ~28 |

Mul is much simpler and faster!

---

## Related Code

- [`mul_op.cpp`](./mul_op.cpp) - Mul operator implementation
- [`mul_op.h`](./mul_op.h) - Mul operator header
