# Results

Made by `tools/report/report.py`. Intervals: 10,000 draws of the questions with replacement, seed 1.

## Right answers

A missing answer counts as wrong.

| Benchmark | Model | Share | 95 % interval |
| --- | --- | --- | --- |
| MATH-500 | Original | 7.3 % | 5.7 to 9.0 % |
| MATH-500 | Our edit | 54.5 % | 50.9 to 58.2 % |

## Loops

An answer that was stopped as a loop or that reached the token limit. A missing answer counts too, because it didn't finish.

| Benchmark | Model | Share | 95 % interval |
| --- | --- | --- | --- |
| MATH-500 | Original | 92.7 % | 91.0 to 94.3 % |
| MATH-500 | Our edit | 24.2 % | 21.3 to 27.2 % |

## Right answers among the finished ones

| Benchmark | Model | Finished | Right | 95 % interval |
| --- | --- | --- | --- | --- |
| MATH-500 | Original | 146 of 2,000 | 100.0 % | 100.0 to 100.0 % |
| MATH-500 | Our edit | 1,515 of 2,000 | 71.3 % | 67.8 to 74.7 % |

## Answer lengths

In tokens. An answer that was stopped as a loop counts up to where it was stopped.

| Benchmark | Model | Average | Median | Average of finished | Median of finished |
| --- | --- | --- | --- | --- | --- |
| MATH-500 | Original | 9,480 | 8,215 | 6,156 | 5,208 |
| MATH-500 | Our edit | 14,204 | 8,762 | 8,261 | 5,848 |

Where all answers are alike, the interval has no width and says little: right among finished, Original on MATH-500.

## Differences

On the same questions, in percentage points. The last column is roughly the smallest true difference that such a test would notice 8 times out of 10.

### Our edit minus Original

| Benchmark | Measure | Difference | 95 % interval | Result | Would be noticed |
| --- | --- | --- | --- | --- | --- |
| MATH-500 | Right | +47.2 points | +43.9 to +50.7 | higher | 4.8 points |
| MATH-500 | Loops | -68.5 points | -71.4 to -65.5 | lower | 4.1 points |
| MATH-500 | Right among finished | -28.7 points | -32.2 to -25.3 | lower | 4.9 points |

Note on MATH-500: loops were stopped early in only one of the two runs, so answer lengths can't be compared.

## Runs

| Benchmark | Model | Run | Scored as | Stopped as loops | Reached the limit | Missing | Checker failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MATH-500 | Original | `20261223-041247-generate-base` | final | 1796 | 58 | 0 | counted as wrong because the checker failed (whole, too slow): 1 of 2000 |
| MATH-500 | Our edit | `20261228-140341-generate-7477163ba2c2` | final | 0 | 485 | 0 | counted as wrong because the checker failed (whole, too slow): 1 of 2000 |

## Charts

![right](right.png)

![loops](loops.png)

![difference-1-our-edit-minus-original](difference-1-our-edit-minus-original.png)
