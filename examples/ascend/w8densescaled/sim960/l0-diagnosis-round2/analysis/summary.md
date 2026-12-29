# Round-2 summary

| experiment | tile | L0 stages | L0A/L0B data offset | pipeline | MTE1/MMAD overlap (trace) | int | kA | kA rule | kdiag | kdiag rule | random FP8 | warnings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 | 128x128 (mad 128x128x128) | 2 | 0 + j*16384 | original (double-buffered, overlapped) | 72.4% (39.63us) | PASS | FAIL | model_2 | wrong 12/26 | model_2 | FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0) | {"Checkpoint": 2} |
| A1 | 256x256 (mad 256x256x128) | 1 | 32768 + j*0 | single-buffer (serial by construction) | n/a | FAIL | FAIL | other(closest model_1 0.001) | wrong 26/26 | other(closest model_1 0.002) | FAIL (status=failed, calc_diff=1.00000, mism=36352, nonfinite=0) | {"Checkpoint": 2} |
| S2 | 256x256 (mad 256x256x128) | 2 | 0 + j*32768 | serialised via explicit M->MTE1 event 2 | 0.0% (0.00us) | PASS | FAIL | model_2 | wrong 12/26 | model_2 | FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0) | {"Checkpoint": 2} |
| baseline-L0-2 | 256x256 (mad 256x256x128) | 2 | 0 + j*32768 | original (double-buffered, overlapped) | 97.0% (88.08us) | PASS | FAIL | model_2 | wrong 12/26 | model_2 | FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0) | {"Checkpoint": 2} |
| baseline-L0-1 | 256x256 (mad 256x256x128) | 1 | 0 + j*0 | single-buffer (serial by construction) | 0.0% (0.00us) | PASS | PASS | correct | wrong 0/26 | correct | PASS (status=pass, exit=0) | {"Checkpoint": 2} |

## B2
```json
{
 "experiment": "B2",
 "tile": "128x128 (mad 128x128x128)",
 "l0_stages": 2,
 "data_offset": "0 + j*16384",
 "pipeline": "original (double-buffered, overlapped)",
 "mte1_mmad_overlap": "72.4% (39.63us)",
 "grid": 8,
 "tasks": 2,
 "compile": "3/3 OK",
 "int_result": "PASS",
 "kA_result": "FAIL",
 "kA_rule": "model_2",
 "kdiag_result": "wrong 12/26",
 "kdiag_rule": "model_2",
 "random_precision": "FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0)",
 "max_abs": 15360.0,
 "warnings": "{\"Checkpoint\": 2}"
}
```
- int/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- int/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kA/expert0: FAIL exact=0.0016 mism=36293 calc_diff=0.40516 max_abs=15360  rule=model_2
- kA/expert1: FAIL exact=0.0016 mism=15846 calc_diff=0.40594 max_abs=14112  rule=model_2
- kdiag/expert0: FAIL exact=0.0009 mism=36319 calc_diff=0.72316 max_abs=7822  rule=model_2
- kdiag/expert1: FAIL exact=0.0012 mism=15853 calc_diff=0.71206 max_abs=5769  rule=model_2
- kdiag table (expert0): q0:-0.00->0 (exp 0), q1:+1.00->1 (exp 1), q2:+2.00->2 (exp 2), q3:+3.00->3 (exp 3), q4:+0.00->0 (exp 4), q5:+1.00->1 (exp 5), q6:+2.00->2 (exp 6), q7:+3.00->3 (exp 0), q8:+1.00->1 (exp 1), q9:+2.00->2 (exp 2), q10:+3.00->3 (exp 3), q11:+4.00->4 (exp 4), q12:+1.00->1 (exp 5), q13:+2.00->2 (exp 6), q14:+3.00->3 (exp 0), q15:+4.00->4 (exp 1), q17:+3.00->3 (exp 3), q20:+2.00->2 (exp 6), q24:+3.00->3 (exp 3), q28:+3.00->3 (exp 0), q31:+6.00->6 (exp 3), q32:+4.00->4 (exp 4), q40:+5.00->5 (exp 5), q64:+1.00->1 (exp 1), q128:+2.00->2 (exp 2), q159:+1.00->1 (exp 5)
- bench: FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0); device=Ascend960DT_968B7 cores=64 scale_bytes=pass
    errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    cached_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    main_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    first AssertionError: raise AssertionError(f"expected finite output and calc_diff < {DIFF_THRESHOLD} for {failed}")
## A1
```json
{
 "experiment": "A1",
 "tile": "256x256 (mad 256x256x128)",
 "l0_stages": 1,
 "data_offset": "32768 + j*0",
 "pipeline": "single-buffer (serial by construction)",
 "mte1_mmad_overlap": "n/a",
 "grid": 4,
 "tasks": 2,
 "compile": "3/3 OK",
 "int_result": "FAIL",
 "kA_result": "FAIL",
 "kA_rule": "other(closest model_1 0.001)",
 "kdiag_result": "wrong 26/26",
 "kdiag_rule": "other(closest model_1 0.002)",
 "random_precision": "FAIL (status=failed, calc_diff=1.00000, mism=36352, nonfinite=0)",
 "max_abs": 16640.0,
 "warnings": "{\"Checkpoint\": 2}"
}
```
- int/expert0: FAIL exact=0.0026 mism=36259 calc_diff=1 max_abs=608  rule=other(closest correct 0.003)
- int/expert1: FAIL exact=0.0023 mism=15836 calc_diff=1 max_abs=592  rule=other(closest correct 0.002)
- kA/expert0: FAIL exact=0.0001 mism=36347 calc_diff=1 max_abs=16640  rule=other(closest model_1 0.001)
- kA/expert1: FAIL exact=0.0002 mism=15869 calc_diff=1 max_abs=15040  rule=other(closest model_1 0.001)
- kdiag/expert0: FAIL exact=0.0002 mism=36345 calc_diff=1 max_abs=7424  rule=other(closest model_1 0.002)
- kdiag/expert1: FAIL exact=0.0003 mism=15868 calc_diff=1 max_abs=6016  rule=other(closest model_1 0.002)
- kdiag table (expert0): q0:-99.66->-100 (exp 0), q1:-99.66->-100 (exp 1), q2:-99.66->-100 (exp 2), q3:-99.66->-100 (exp 3), q4:-99.66->-100 (exp 4), q5:-99.66->-100 (exp 5), q6:-99.66->-100 (exp 6), q7:-99.66->-100 (exp 0), q8:-99.66->-100 (exp 1), q9:-99.66->-100 (exp 2), q10:-99.66->-100 (exp 3), q11:-99.66->-100 (exp 4), q12:-99.66->-100 (exp 5), q13:-99.66->-100 (exp 6), q14:-99.66->-100 (exp 0), q15:-99.66->-100 (exp 1), q17:-99.66->-100 (exp 3), q20:-99.66->-100 (exp 6), q24:-99.66->-100 (exp 3), q28:-99.66->-100 (exp 0), q31:-99.66->-100 (exp 3), q32:-99.66->-100 (exp 4), q40:-99.66->-100 (exp 5), q64:-99.66->-100 (exp 1), q128:-99.66->-100 (exp 2), q159:-99.66->-100 (exp 5)
- bench: FAIL (status=failed, calc_diff=1.00000, mism=36352, nonfinite=0); device=Ascend960DT_968B7 cores=64 scale_bytes=pass
    errors: idx0 calc_diff=1.00000 mism=36352 max_abs=94.5; idx1 calc_diff=1.00000 mism=15872 max_abs=79.5
    cached_errors: idx0 calc_diff=1.00000 mism=36352 max_abs=94.5; idx1 calc_diff=1.00000 mism=15872 max_abs=79.5
    main_errors: idx0 calc_diff=1.00000 mism=36352 max_abs=94.5; idx1 calc_diff=1.00000 mism=15872 max_abs=79.5
    first AssertionError: raise AssertionError(f"expected finite output and calc_diff < {DIFF_THRESHOLD} for {failed}")
## S2
```json
{
 "experiment": "S2",
 "tile": "256x256 (mad 256x256x128)",
 "l0_stages": 2,
 "data_offset": "0 + j*32768",
 "pipeline": "serialised via explicit M->MTE1 event 2",
 "mte1_mmad_overlap": "0.0% (0.00us)",
 "grid": 4,
 "tasks": 2,
 "compile": "3/3 OK",
 "int_result": "PASS",
 "kA_result": "FAIL",
 "kA_rule": "model_2",
 "kdiag_result": "wrong 12/26",
 "kdiag_rule": "model_2",
 "random_precision": "FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0)",
 "max_abs": 15360.0,
 "warnings": "{\"Checkpoint\": 2}"
}
```
- int/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- int/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kA/expert0: FAIL exact=0.0016 mism=36293 calc_diff=0.40516 max_abs=15360  rule=model_2
- kA/expert1: FAIL exact=0.0016 mism=15846 calc_diff=0.40594 max_abs=14112  rule=model_2
- kdiag/expert0: FAIL exact=0.0009 mism=36319 calc_diff=0.72316 max_abs=7822  rule=model_2
- kdiag/expert1: FAIL exact=0.0012 mism=15853 calc_diff=0.71206 max_abs=5769  rule=model_2
- kdiag table (expert0): q0:-0.00->0 (exp 0), q1:+1.00->1 (exp 1), q2:+2.00->2 (exp 2), q3:+3.00->3 (exp 3), q4:+0.00->0 (exp 4), q5:+1.00->1 (exp 5), q6:+2.00->2 (exp 6), q7:+3.00->3 (exp 0), q8:+1.00->1 (exp 1), q9:+2.00->2 (exp 2), q10:+3.00->3 (exp 3), q11:+4.00->4 (exp 4), q12:+1.00->1 (exp 5), q13:+2.00->2 (exp 6), q14:+3.00->3 (exp 0), q15:+4.00->4 (exp 1), q17:+3.00->3 (exp 3), q20:+2.00->2 (exp 6), q24:+3.00->3 (exp 3), q28:+3.00->3 (exp 0), q31:+6.00->6 (exp 3), q32:+4.00->4 (exp 4), q40:+5.00->5 (exp 5), q64:+1.00->1 (exp 1), q128:+2.00->2 (exp 2), q159:+1.00->1 (exp 5)
- bench: FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0); device=Ascend960DT_968B7 cores=64 scale_bytes=pass
    errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    cached_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    main_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    first AssertionError: raise AssertionError(f"expected finite output and calc_diff < {DIFF_THRESHOLD} for {failed}")
## baseline-L0-2
```json
{
 "experiment": "baseline-L0-2",
 "tile": "256x256 (mad 256x256x128)",
 "l0_stages": 2,
 "data_offset": "0 + j*32768",
 "pipeline": "original (double-buffered, overlapped)",
 "mte1_mmad_overlap": "97.0% (88.08us)",
 "grid": 4,
 "tasks": 2,
 "compile": "3/3 OK",
 "int_result": "PASS",
 "kA_result": "FAIL",
 "kA_rule": "model_2",
 "kdiag_result": "wrong 12/26",
 "kdiag_rule": "model_2",
 "random_precision": "FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0)",
 "max_abs": 15360.0,
 "warnings": "{\"Checkpoint\": 2}"
}
```
- int/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- int/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kA/expert0: FAIL exact=0.0016 mism=36293 calc_diff=0.40516 max_abs=15360  rule=model_2
- kA/expert1: FAIL exact=0.0016 mism=15846 calc_diff=0.40594 max_abs=14112  rule=model_2
- kdiag/expert0: FAIL exact=0.0009 mism=36319 calc_diff=0.72316 max_abs=7822  rule=model_2
- kdiag/expert1: FAIL exact=0.0012 mism=15853 calc_diff=0.71206 max_abs=5769  rule=model_2
- kdiag table (expert0): q0:-0.00->0 (exp 0), q1:+1.00->1 (exp 1), q2:+2.00->2 (exp 2), q3:+3.00->3 (exp 3), q4:+0.00->0 (exp 4), q5:+1.00->1 (exp 5), q6:+2.00->2 (exp 6), q7:+3.00->3 (exp 0), q8:+1.00->1 (exp 1), q9:+2.00->2 (exp 2), q10:+3.00->3 (exp 3), q11:+4.00->4 (exp 4), q12:+1.00->1 (exp 5), q13:+2.00->2 (exp 6), q14:+3.00->3 (exp 0), q15:+4.00->4 (exp 1), q17:+3.00->3 (exp 3), q20:+2.00->2 (exp 6), q24:+3.00->3 (exp 3), q28:+3.00->3 (exp 0), q31:+6.00->6 (exp 3), q32:+4.00->4 (exp 4), q40:+5.00->5 (exp 5), q64:+1.00->1 (exp 1), q128:+2.00->2 (exp 2), q159:+1.00->1 (exp 5)
- bench: FAIL (status=failed, calc_diff=0.19927, mism=36263, nonfinite=0); device=Ascend960DT_968B7 cores=64 scale_bytes=pass
    errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    cached_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    main_errors: idx0 calc_diff=0.19927 mism=36263 max_abs=55.375; idx1 calc_diff=0.19596 mism=15826 max_abs=53.5
    first AssertionError: raise AssertionError(f"expected finite output and calc_diff < {DIFF_THRESHOLD} for {failed}")
## baseline-L0-1
```json
{
 "experiment": "baseline-L0-1",
 "tile": "256x256 (mad 256x256x128)",
 "l0_stages": 1,
 "data_offset": "0 + j*0",
 "pipeline": "single-buffer (serial by construction)",
 "mte1_mmad_overlap": "0.0% (0.00us)",
 "grid": 4,
 "tasks": 2,
 "compile": "3/3 OK",
 "int_result": "PASS",
 "kA_result": "PASS",
 "kA_rule": "correct",
 "kdiag_result": "wrong 0/26",
 "kdiag_rule": "correct",
 "random_precision": "PASS (status=pass, exit=0)",
 "max_abs": 0.25,
 "warnings": "{\"Checkpoint\": 2}"
}
```
- int/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- int/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kA/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kA/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kdiag/expert0: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kdiag/expert1: PASS(bit-exact) exact=1.0000 mism=0 calc_diff=0 max_abs=0  rule=correct
- kdiag table (expert0): q0:-0.00->0 (exp 0), q1:+1.00->1 (exp 1), q2:+2.00->2 (exp 2), q3:+3.00->3 (exp 3), q4:+4.00->4 (exp 4), q5:+5.00->5 (exp 5), q6:+6.00->6 (exp 6), q7:+0.00->0 (exp 0), q8:+1.00->1 (exp 1), q9:+2.00->2 (exp 2), q10:+3.00->3 (exp 3), q11:+4.00->4 (exp 4), q12:+5.00->5 (exp 5), q13:+6.00->6 (exp 6), q14:-0.00->0 (exp 0), q15:+1.00->1 (exp 1), q17:+3.00->3 (exp 3), q20:+6.00->6 (exp 6), q24:+3.00->3 (exp 3), q28:-0.00->0 (exp 0), q31:+3.00->3 (exp 3), q32:+4.00->4 (exp 4), q40:+5.00->5 (exp 5), q64:+1.00->1 (exp 1), q128:+2.00->2 (exp 2), q159:+5.00->5 (exp 5)
- bench: PASS (status=pass, exit=0); device=Ascend960DT_968B7 cores=64 scale_bytes=pass
    errors: idx0 calc_diff=0.00000 mism=141 max_abs=0.25; idx1 calc_diff=0.00000 mism=69 max_abs=0.125
    cached_errors: idx0 calc_diff=0.00000 mism=141 max_abs=0.25; idx1 calc_diff=0.00000 mism=69 max_abs=0.125
    main_errors: idx0 calc_diff=0.00000 mism=141 max_abs=0.25; idx1 calc_diff=0.00000 mism=69 max_abs=0.125
    first AssertionError: none
