# Results

Made by `tools/report/report.py`. Intervals: 10,000 draws of the questions with replacement, seed 1.

## Right answers

A missing answer counts as wrong.

| Benchmark | Model | Share | 95 % interval |
| --- | --- | --- | --- |
| Practice set 2 | Original | 7.0 % | 4.9 to 9.2 % |
| Practice set 2 | Our edit | 55.3 % | 51.0 to 59.6 % |
| Practice set 2 | clock-calm | 54.5 % | 50.2 to 58.8 % |

## Loops

An answer that was stopped as a loop or that reached the token limit. A missing answer counts too, because it didn't finish.

| Benchmark | Model | Share | 95 % interval |
| --- | --- | --- | --- |
| Practice set 2 | Original | 93.0 % | 90.8 to 95.1 % |
| Practice set 2 | Our edit | 18.8 % | 15.4 to 22.3 % |
| Practice set 2 | clock-calm | 12.5 % | 9.6 to 15.4 % |

## Right answers among the finished ones

| Benchmark | Model | Finished | Right | 95 % interval |
| --- | --- | --- | --- | --- |
| Practice set 2 | Original | 36 of 512 | 100.0 % | 100.0 to 100.0 % |
| Practice set 2 | Our edit | 416 of 512 | 67.3 % | 62.8 to 71.8 % |
| Practice set 2 | clock-calm | 448 of 512 | 61.8 % | 57.3 to 66.3 % |

## Answer lengths

In tokens. An answer that was stopped as a loop counts up to where it was stopped.

| Benchmark | Model | Average | Median | Average of finished | Median of finished |
| --- | --- | --- | --- | --- | --- |
| Practice set 2 | Original | 8,405 | 7,340 | 4,219 | 3,072 |
| Practice set 2 | Our edit | 8,044 | 5,284 | 5,898 | 3,830 |
| Practice set 2 | clock-calm | 5,749 | 3,683 | 4,578 | 3,064 |

Where all answers are alike, the interval has no width and says little: right among finished, Original on Practice set 2.

## Differences

On the same questions, in percentage points. The last column is roughly the smallest true difference that such a test would notice 8 times out of 10.

### Our edit minus Original

| Benchmark | Measure | Difference | 95 % interval | Result | Would be noticed |
| --- | --- | --- | --- | --- | --- |
| Practice set 2 | Right | +48.2 points | +43.9 to +52.5 | higher | 6.2 points |
| Practice set 2 | Loops | -74.2 points | -77.9 to -70.5 | lower | 5.3 points |
| Practice set 2 | Right among finished | -32.7 points | -37.2 to -28.2 | lower | 6.5 points |

### clock-calm minus Our edit

| Benchmark | Measure | Difference | 95 % interval | Result | Would be noticed |
| --- | --- | --- | --- | --- | --- |
| Practice set 2 | Right | -0.8 points | -4.7 to +2.9 | no difference found | 5.5 points |
| Practice set 2 | Loops | -6.2 points | -9.8 to -2.9 | lower | 4.9 points |
| Practice set 2 | Right among finished | -5.5 points | -9.9 to -1.0 | lower | 6.5 points |

## Runs

| Benchmark | Model | Run | Scored as | Stopped as loops | Reached the limit | Missing | Checker failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Practice set 2 | Original | `20261227-132620-generate-base` | final | 470 | 6 | 0 | none |
| Practice set 2 | Our edit | `20261227-132624-generate-7477163ba2c2` | final | 79 | 17 | 0 | none |
| Practice set 2 | clock-calm | `20261227-132628-generate-6987882ea4cd` | final | 59 | 5 | 0 | none |

## Charts

![right](right.png)

![loops](loops.png)

![difference-1-our-edit-minus-original](difference-1-our-edit-minus-original.png)

![difference-2-clock-calm-minus-our-edit](difference-2-clock-calm-minus-our-edit.png)
