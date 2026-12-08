# Embedded Sensor Intelligence: Real-Time Activity Recognition and Algorithm Deployment on STM32H7

STM32H743 firmware that streams raw MPU-6050 samples (accelerometer, temperature, gyroscope)
over USART1 as 24-byte binary packets at 100 Hz, plus the host-side tools to check the stream.

- MCU: STM32H743, project generated with STM32CubeMX (CMake + Ninja presets)
- Sensor: MPU-6050 on I2C1 (SCL = PB8, SDA = PB9), DATA_RDY interrupt on EXTI line 3
- Link: USART1, 115200 baud, 8N1, one-way (MCU to host)
- Debug probe: CMSIS-DAP over SWD, flashed with OpenOCD

## Milestones

The project grew in stages. The dates are those of the commits; "result" means what was measured, with
the conditions in the sections further down. The numbers are for one subject, one board and one
placement (see "Known limits").

| Stage | Dates | What was done | Result | Commits |
|-------|-------|---------------|--------|---------|
| Bring-up | 2026-10-26 to 10-29 | I2C probe and DATA_RDY timestamps at 100 Hz; 24-byte binary packet with CRC-16; `main.c` split into `App/` modules with host tests; I2C bus recovery; packet numbering by DATA_RDY event in the ISR; Raspberry Pi receiver, recorder and converter | 3013 packets with 0 loss on the first packet run; bus recovery survived 60 of 60 and 300 of 300 resets (the failures before it are in "Reset stress test") | `007c535` `10e810a` `5a5f724` `308d381` `f0b1231` `91262c4` |
| Pipeline on simulated data | 2026-11-09 to 11-17 | Detached recording script; simulated sessions in the recorded format; window features and a numpy decision tree with session-wise evaluation and C export; the same features and tree on the MCU with a cycle counter; timing pin and logic-analyzer tool | First-version classifier: 318.8 us worst of 1496 windows (see "Measured cost, first version"). The tree was trained on simulated data, so no accuracy claim comes from this stage | `a45eddb` `9a290f1` `083b892` `dafb0c0` `1c350ee` (tag `baremetal-baseline-v1`) |
| M0 to M2: real-time work | 2026-11-19 to 11-26 | Bare-metal baseline measurement, UART TX by DMA, I2C 400 kHz and I2C by DMA with fault injection | Done on the branch `realtime-baremetal` (tags `m0-reference`, `m1-uart-dma`, `m2a`). Put aside on purpose on 2026-11-26: it is not part of the results on `master` and nothing in this README depends on it | branch `realtime-baremetal` |
| M3: data collection | 2026-11-26 to 12-01 | Collection protocol and session quality check; accelerometer range raised to +-4 g after the first run clipped at +-2 g, scale stored per session; recordings made with the board taped to the chest | 30 sessions of 90-120 s: 6 each of still, sit, stand, walk, run; one subject, one placement | `9617a38` `e793830` `620ca1f` |
| M4: algorithms on real data | 2026-12-01 to 12-03 | 6 band-energy features (23 in total); analysis tools (orientation check, feature ablation, band probe, band eval, tree against forest); tilt-dependent means zeroed; session-wise cross-validation; sit and stand merged into one class | 5 classes: sit and stand did not separate (recall 0.69 and 0.74). 4 classes: accuracy 0.983, macro recall 0.982, walk 0.936. The CV is optimistic because the choices were made on the same folds. A forest and prediction smoothing were evaluated offline only | `9c1f6e2` `dd6f58b` `b25069e` |
| M5: deployment and live verification | 2026-12-03 to 12-05 | Result frame ported to `master`; real-data trees flashed; fresh 120 s chest recordings classified live; `live_view.py` | 5-class tree `0xEB94`: sit 59/60, stand 11/61, which led to the merge. 4-class tree `0x5B0B`: still 120/120, sit and stand 240/240 as upright, run 120/120, walk 86/120 (34 judged run). Window computation at most 3.39 ms, DATA_RDY to class 7.08 ms, stream with 0 loss (see "Measured cost") | `00b4faf` `b25069e` `a99b95c` `c142a48` `18005ad` |
| M6: 1D CNN (optional) | 2026-12-05 to 12-06 | Offline CNN on the raw windows; ONNX export and int8 quantization; ST Edge AI analysis; built into the firmware with a boot-time self-test | Offline 0.943 against the tree's 0.983 on the same folds (the comparison is not level; no evidence the CNN is better). int8 against float: 45 of 3030 held-out windows changed class. ST's Model Bench: 0.808 ms, about 20 KB Flash, about 7 KB RAM (ST's board, not this one). On this board: 16 of 16 stored windows gave the host int8 model's class, network 2.85 ms. Not in the live data path | `6179e08` `a94cc65` |
| M7: verification report | 2026-12-04 to 12-06 | A written report with the method, the results above, the limitations and how to reproduce them | A document outside this repository; its numbers are the ones in this README | none |

"Done" here means what the Result column says and no more. In particular: the live test is one
subject, the CNN was only run on stored windows on the board, and the real-time work of M0 to M2 is not
finished. Open points and what was deliberately not done are in "Known limits".

## Layout

| Path | What it is |
|------|------------|
| `Core/` | CubeMX-generated code. Own code in `main.c` lives only inside `USER CODE` blocks, so regenerating from CubeMX keeps it. |
| `App/packet/` | CRC-16/CCITT-FALSE and the 24-byte packet encoder. |
| `App/imu/` | MPU-6050 driver (init, 14-byte burst read). |
| `App/sampling/` | ISR to main-loop queue of DATA_RDY events (timestamp + sequence number). |
| `App/bus/` | I2C bus recovery (clocks + STOP) used at boot and when sensor init fails. |
| `App/classify/` | On-board activity classifier: 200-sample window, 23 features, decision tree (`imu_tree.h` is generated), cycle counter and a debug pin for timing. |
| `App/nn/` | Optional 1D CNN: input preprocessing in plain C (always built), wrapper for ST's generated code and a boot-time self-test (only with `ST_EDGEAI_DIR`, see "Optional: 1D CNN"). |
| `docs/packet_protocol.md` | The packet format and what `seq` can and cannot detect. |
| `docs/data_format.md` | Format of recorded sessions (`frames.bin`, `meta.json`, CSV / NPZ). |
| `tools/parse_imu.py` | Reads the stream, checks CRC / `seq` / timestamps, prints a summary. |
| `tools/imu_record.py` | Records a labelled session to disk (run it on the Raspberry Pi). |
| `tools/imu_convert.py` | Turns a recorded session into CSV / NumPy. |
| `tools/imu_proto.py` | Packet decoder shared by the tools above. |
| `tools/rec.sh` | Starts a delayed, detached recording in tmux (survives an SSH drop). |
| `tools/imu_sim.py` | Simulated sessions in the recorded format (for pipeline tests only, see below). |
| `tools/imu_features.py` | Cuts sessions into windows and computes the 23 features (needs numpy). |
| `tools/imu_train.py` | Session-wise evaluation, decision tree training, C export (needs numpy). |
| `tools/imu_mask_features.py` | Zeroes chosen features in a features file (used for the tilt-dependent means). |
| `tools/imu_merge_eval.py` | Merges classes (sit + stand), session-wise CV with the original folds, writes the merged features file. |
| `tools/live_check.sh` | On the Pi: records the result frames of one activity for a given time into `data/live_<activity>.log` (detached in tmux). |
| `tools/live_view.py` | Prints one line per result frame as it arrives (run it on the Pi). |
| `tools/imu_cnn_cv.py` | 1D CNN on the raw windows, same windows and folds as the tree (needs PyTorch). |
| `tools/imu_cnn_export.py` | ONNX export and int8 quantization of that CNN, float against int8 comparison (needs PyTorch, ONNX, ONNX Runtime). |
| `tools/imu_cnn_selftest_gen.py` | Writes the local header with stored windows for the on-board CNN self-test. |
| `tools/logic_pulses.py` | Measures the classifier pulse width and its delay after DRDY in a logic-analyzer capture. |
| `tools/reset_stress.sh` | Resets the MCU at random moments and checks it keeps streaming. |
| `tests/host/` | Host-side tests of the firmware code (no board needed). |
| `tests/py/` | Tests of the Python tools. |

`App/*/*.c` is picked up by a glob in `CMakeLists.txt`; add new modules as `App/<dir>/<file>.c`.

## How it works

1. At boot, before the I2C peripheral is initialised, the I2C bus is put back to idle:
   up to 9 clock pulses if SDA is held low, then a STOP (`App/bus`).
2. The sensor is configured for 100 Hz with DATA_RDY interrupts (`SMPLRT_DIV = 9`, `DLPF_CFG = 3`).
   If initialisation fails with a bus error, the I2C peripheral is released, the bus is cleared
   again, the peripheral is re-initialised and the init is retried (3 attempts in total).
   A wrong `WHO_AM_I` is not retried.
3. In the EXTI ISR each DATA_RDY event gets a timestamp (TIM2, 1 us per tick) and a sequence
   number and is pushed into a small lock-free queue.
4. The main loop pops an event, reads the 14 sensor bytes over I2C, builds the packet and sends
   it over USART1.

Because `seq` is assigned in the ISR, events dropped on a full queue or lost to a failed I2C
read leave a hole in `seq`. Events merged by the hardware (interrupts masked or the core halted
longer than 10 ms) do not; those show up only as a gap in `ts_us`. Details in
`docs/packet_protocol.md`.

## Build and flash

```bash
cmake --build --preset Debug

openocd -f interface/cmsis-dap.cfg -f target/stm32h7x.cfg \
  -c "adapter speed 1000" \
  -c "program build/Debug/MPU6050_probe.elf verify reset exit"
```

Use `build/Release/` and `--preset Release` for timing measurements (`-Os`; Debug is `-O0`).

If OpenOCD fails with `Error connecting DP: cannot read IDR`, this variant connects under reset
at a lower speed and worked on this board:

```bash
openocd -f interface/cmsis-dap.cfg -f target/stm32h7x.cfg \
  -c "adapter speed 500" \
  -c "reset_config srst_only srst_nogate connect_assert_srst" \
  -c "program build/Debug/MPU6050_probe.elf verify reset exit"
```

## Check the stream

```bash
pip install pyserial
python3 tools/parse_imu.py /dev/ttyUSB0 30      # port, seconds
```

Healthy output on this board:

```
packets ok=3015  crc_bad=0  seq_gaps=0  lost=0  resync_bytes=0
dt(us): min=9979 max=9980 mean=9979.2
```

- `crc_bad`: packets whose CRC failed. `resync_bytes`: bytes skipped to find the next `AA 55`;
  a small number right after opening the port is normal (the tool starts mid-packet).
- `seq_gaps` / `lost`: number of holes in `seq` / number of missing sequence numbers.
- `dt(us)`: time between consecutive packets, from the MCU timestamps.

The firmware also sends one 26-byte result frame per 100 samples (about once a second; each result
is for the newest 2 s). `parse_imu.py` only counts them. To watch the decisions as they arrive, one line
per result frame, run this on the Pi (the board streams to its header UART):

```bash
python3 tools/live_view.py /dev/ttyAMA0 60      # port, seconds (Ctrl-C also stops it)
```

```
09:49:03  window   293  run       latency  7.08 ms  compute  3.39 ms
```

It prints the window number, the class name, the time from the last sample's DATA_RDY edge to the
class being ready, and the window computation time (cycles at 400 MHz). Class names and the expected
tree id come from `App/classify/imu_tree.h`; if the board reports a different `tree_id` it warns,
because the names may then be wrong. After a change of activity the class follows 2-3 s later, because a
window is 2 s long.

## Record data

```bash
python3 tools/imu_record.py /dev/ttyUSB0 --label walking --subject kelvin \
        --note "right wrist, strap" --duration 120
python3 tools/imu_convert.py data/<session dir>            # samples.csv in physical units
python3 tools/imu_convert.py data/<session dir> --npz      # also samples.npz (needs numpy)
```

Each run creates `data/<UTC time>_<label>/` with `frames.bin` (the valid packets, unchanged)
and `meta.json` (label, subject, note, start time, reception statistics). A healthy run has
`crc_bad`, `seq_gaps` and `lost_events` all 0. Format and time handling: `docs/data_format.md`.
Add `data/` to `.gitignore`; recordings do not belong in the repository.

The recorder only needs a serial port, so it runs the same on a laptop or on a Raspberry Pi
(pyserial and Python 3.8+; no other dependency). How the Pi is wired to the board is not part of this repo.

## Activity classifier on the MCU

`App/classify/` keeps the newest 200 samples (2 s), and every 100 samples computes 23 features and
runs a decision tree on them. The features are 17 time-domain ones (means, standard deviations,
|a| and |w| statistics, jerk, zero crossings of gy) and 6 band energies (log10 of the power in
1-3, 4-9 and 10-29 Hz, for the acceleration and for the gyro, from a direct DFT with a Hann window).
It is the same code path as `tools/imu_features.py`, checked against it in
`tests/py/test_classify_c.py`. A window never spans lost events: after a hole in `seq` it restarts.

Every completed window is sent as one 26-byte result frame (sync `AA 5A`: window number, last
sample, class, tree id, cycle count; see `docs/packet_protocol.md`), and `tools/parse_imu.py` prints
a summary of them. The `volatile` globals `g_act_class`, `g_act_windows`, `g_act_cycles_window_max`
and `g_act_cycles_push_max` of `main.c` can still be read with a debugger. Class indices are in the
header comment of `App/classify/imu_tree.h`.

### The tree in the repository

It was trained on real recordings: 30 sessions (6 each of still, sit, stand, walk, run; 90-120 s
each), one subject, one placement (MPU-6050 taped to the chest, board horizontal; `still` is the
board lying flat on a desk, not worn). It has 4 classes: run, still, upright, walk. `upright` is
sit and stand merged. That merge was decided after a live test of a 5-class tree on the board:
session-wise cross-validation had already shown that sit and stand do not separate (recall 0.69 and
0.74), and the live test confirmed it (sit 59/60 windows, stand 11/61). The means of ax, ay, az and
|a| are zeroed before training, so that the tree does not depend on how the board is tilted
(removing them did not lower the session-wise accuracy). Depth 6, minimum leaf 20 windows.

| Evaluation | Result |
|------------|--------|
| Session-wise CV, 6 folds (one sit and one stand session held out per fold) | accuracy 0.983, macro recall 0.982; walk 0.936, the others 0.996-1.000 |
| Live on the board, fresh chest recordings, 120 s each (not used for any tuning) | still 120/120, sit 120/120 and stand 120/120 as upright, run 120/120, walk 86/120 (34 judged run) |

Read these numbers with care. The features, the depth and the 4-class merge were chosen on the same
sessions that the cross-validation scores, so the CV figure is optimistic. The live test is
independent of those choices, but it is one subject, on one board, in one placement. During the
live walk the pace increased at turns in a small room, which is consistent with the walk windows
judged as run (not verified window by window); the walk/run boundary depends on the intensity of the gait.

Retrain on your own recordings:

```bash
python3 tools/imu_convert.py data/<session> --npz              # once per session
python3 tools/imu_features.py data/<sessions...> --out data/features.npz
python3 tools/imu_mask_features.py data/features.npz data/features_masked.npz \
        --drop ax_mean ay_mean az_mean amag_mean
python3 tools/imu_merge_eval.py data/features_masked.npz data/features_merged.npz \
        --merge sit stand --into upright --depth 6 --min-leaf 20     # CV with the merge
python3 tools/imu_train.py data/features_merged.npz --depth 6 --min-leaf 20 \
        --export-c App/classify/imu_tree.h
```

`imu_train.py` evaluates by session (a held-out session of every class per fold), because the
windows of one session overlap and a random split would leak. It prints a warning first when
the data is simulated, and the exported header carries the same warning. `imu_merge_eval.py` takes
its folds from the original labels, so that every sit and stand session is held out once. The
simulated sessions of `tools/imu_sim.py` are for testing the pipeline only; no accuracy claim may
come from them.

### Measured cost

Release build (`-Os`), 400 MHz, **CPU caches not enabled** (the firmware never turns them on, so
code runs straight from Flash), one board. Current firmware (23 features with the DFT, result frame,
4-class tree `0x5B0B`):

| Item | Result | How |
|------|--------|-----|
| Flash, whole firmware | 24,464 B of 2 MB | `cmake --build` size report |
| DTCMRAM (static) | 12,736 B of 128 KB | same |
| Window completed (every 100 samples) | maximum observed 1,354,551 cycles = 3.39 ms, over five 120 s runs (1,354,517-1,354,551) | DWT cycle counter, read in the result frame |
| DATA_RDY edge to class ready | 7080-7081 us, in all five runs | timestamps in the result frame |
| Stream with the classifier and result frames | 12,030-12,031 sample packets per 120 s run, `crc_bad`, `seq_gaps`, `lost`, `win_gaps`, `uart_dropped` all 0 | `tools/parse_imu.py` on the Pi |

The window computation is dominated by the DFT (bins 1-29, tables in DTCMRAM). The same code built
in earlier firmware versions measured 1,255,639 cycles (3.14 ms) and 1,678,527 cycles (4.20 ms) for
the window maximum; the differences between builds are not explained (consistent with code
placement in Flash, but not verified). The result frame is sent with a blocking `HAL_UART_Transmit`
(26 bytes, about 2.3 ms at 115200 baud) in the main loop. The worst case under every kind of
motion has not been measured; "maximum observed" means over the runs listed, not a bound.

### Measured cost, first version (17 features, simulated tree, no result frame)

Same conditions, board standing still on a desk:

| Item | Result | How |
|------|--------|-----|
| Flash, `App/classify` code and tree | 1237 B (whole firmware 18.6 KB of 2 MB) | `arm-none-eabi-size` on the two objects |
| RAM, window buffer | 4800 B (static) | 200 samples x 6 floats |
| Stack, classifier frames | 1728 B (features) + 184 B (push), plus the callers; `_Min_Stack_Size` is 4 KB | `-fstack-usage` |
| Window completed (about once per second) | 318.8 us worst of 1496 windows (127,519 cycles) | DWT cycle counter |
| Same, other instruments | 319 us (oscilloscope), 318.6 us (logic analyzer, 2 windows) | pulse width on PB0 |
| Ordinary sample | 1.09 us mean (logic analyzer), 511 cycles = 1.28 us worst (DWT) | |
| DRDY to classifier start | 3.686 ms (I2C read about 1.6 ms, UART frame about 2.1 ms) | logic analyzer, 208 events |
| Stream with the classifier running | 6014 frames in 60 s, `crc_bad`, `seq_gaps`, `lost` all 0 | `tools/imu_record.py` on the Pi |

The classifier runs after the UART transmit, so the packet stream does not wait for it. These
are elapsed times: an interrupt that arrives during a window computation is included. The same
classifier code measured 309 us (DWT, 196 windows) in an earlier build of the firmware, so
expect a few percent from code placement alone (cause not verified; with the caches off, code
alignment in Flash can matter). The worst case under real motion has not been measured.

PB0 is high while the classifier runs (`App/classify/debug_pin.h`; define `IMU_NO_DEBUG_PIN` to
switch it off). To reproduce the logic-analyzer numbers with a 24 MHz, 8-channel analyzer
(D0 = PB0, D1 = PC3 = DRDY, D2 = PA9 = UART TX; close PulseView first):

```bash
sigrok-cli -d fx2lafw --config samplerate=24m --samples 50m -O binary -o /tmp/cap.bin
python3 tools/logic_pulses.py /tmp/cap.bin --rate 24e6
```

## Optional: 1D CNN with ST Edge AI

A small int8 1D CNN (three Conv1d with stride 2, global average pooling, one linear layer, 2268
parameters) on the raw 200 x 6 windows. Offline, on the same windows and the same session-wise folds
as the tree, it scores 0.943 against the tree's 0.983. The comparison is not level (the tree's choices
were made on those folds, the CNN was not tuned), so there is no evidence on this data that the CNN is
better than the tree. The tree stays the firmware's classifier; the CNN is not in the live data path.

```bash
# in a virtual environment with PyTorch, ONNX and ONNX Runtime
python tools/imu_cnn_cv.py data/features_merged4.npz                  # cross-validation
python tools/imu_cnn_export.py data/features_merged4.npz --out data/cnn   # ONNX, int8 QDQ, validation inputs
```

**ST files are not in this repository.** The C code that ST Edge AI Core generates and ST's runtime
library are under ST's licence (SLA0044); read it before putting any of it into a repository. Install
ST Edge AI Core yourself and generate the code for `data/cnn/cnn_int8_qdq.onnx` with
`stedgeai generate --target stm32h7`; the output directory must contain `network.c`, `network_data.c`
and `network.h` (tested with 4.1.0-20732). Without the CMake variables below the firmware is built
without the CNN and without any ST file; `App/nn/imu_cnn_prep.c` (mean removal, gyroscope / 100, int8
quantization) is plain C and always built, so a normal build contains that one small function and the
`Measured cost` figures above were taken before it existed.

```bash
python3 tools/imu_cnn_selftest_gen.py data/cnn/validation_inputs.npz data/cnn/imu_cnn_selftest.h
cmake -S . -B build/ReleaseCNN -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=cmake/gcc-arm-none-eabi.cmake \
      -DST_EDGEAI_DIR=$HOME/stedgeai-4.1.0 -DST_EDGEAI_GEN_DIR=$PWD/data/cnn/st_gen \
      -DIMU_CNN_SELFTEST_HEADER=$PWD/data/cnn/imu_cnn_selftest.h
cmake --build build/ReleaseCNN
```

Flash `build/ReleaseCNN/MPU6050_probe.elf`. At start-up the board runs 16 stored windows (4 per
class, from the training sessions, raw values) through the preprocessing and the network once; the
result is in the `volatile` struct `g_cnn_selftest` (find its address with `arm-none-eabi-nm`, read it
with OpenOCD `mdw`; field order in `App/nn/imu_cnn_selftest.c`).

On the author's board (400 MHz, caches off, code in Flash): 16 of 16 windows gave the same class as the
host int8 ONNX model (and the float model), no errors; preprocessing at most 73,830 cycles (0.18 ms),
network 1,140,365 to 1,140,821 cycles (2.85 ms) over the 16 runs; firmware Flash 122,992 B (about
77 KB of it the stored windows), DTCMRAM 23,912 B. This shows that the model runs and that the
preprocessing and ST's quantization agree with the host at the level of the predicted class. It is not
an accuracy: the windows come from the training sessions, only the class was compared and not the
logit values, and the CNN has not been tried on live recordings.

## Reset stress test

```bash
tools/reset_stress.sh 60        # number of resets, optional serial port as 2nd argument
```

Resets the MCU a second time 150-400 ms after the first (while it is streaming), waits, and
requires at least 150 packets in 2 s. It stops at the first failure.

This exists because a reset in the middle of an I2C transfer can leave the MPU-6050 stuck,
after which every boot failed with `Error_Handler` (`hi2c1.ErrorCode = 0x2`, arbitration lost)
until the board was power cycled. Results on this board:

| Firmware | Result |
|----------|--------|
| no bus recovery | failed at reset #4 and #2 |
| bus clear only when SDA is low | failed at reset #17 |
| STOP at boot + retry (current) | 60 of 60 and 300 of 300 resets recovered |

The failure mechanism (the sensor stopped mid-transfer) is inferred from the symptoms and from
the fix working; it was not captured on a logic analyser.

## Tests

Python tools (the receiver tools use only the standard library and the recorder is driven through a
fake serial port; the feature, training and pulse tools need numpy, and some tests also use
scikit-learn or a C compiler and are skipped when those are missing):

```bash
python3 -m unittest discover -s tests/py -v
```

Firmware code on the host, needs only `gcc`, `make`, `python3` and `git`:

```bash
make -C tests/host clean
make -C tests/host test OLD_REV=<commit before the App/ split>
```

- `units`: the `App/` modules against the original code (CRC, packet layout, queue), the driver
  against a simulated MPU-6050, and the bus recovery against a simulated stuck slave.
- `glue`: the USER CODE of `main.c` before and after the refactor is compiled for the host and run
  against the same simulated sensor; UART bytes and HAL call traces are compared, and the output
  goes through the real `tools/parse_imu.py`. Scenarios cover steady streaming, bursts, failed
  reads, wrong chip ID, stuck and confused bus, and a bus that never recovers.
- The classifier's C code is also compiled with the host compiler by `tests/py/test_classify_c.py`
  and compared with numpy (double build: rounding noise; float build, as on the MCU: below 2e-4).
  `gy_zcr` can differ by a few counts in a window where samples sit exactly on the mean
  (a nearly still, quantised gyro); the test accepts that only in such windows.

The Makefile does not track header changes, so run `make clean` first after pulling changes.
These tests use a mock HAL; they do not replace testing on the board.

## Known limits

- Raw sensor data only: no calibration, filtering or unit conversion in the firmware.
  The gyro stays at its reset range (+-250 deg/s); the accelerometer is set to +-4 g (`App/imu/mpu6050_cfg.h`).
- One-way link, no flow control: if the host does not read, the MCU does not notice.
- The queue's `dropped` counter is kept in RAM but not transmitted.
- Classifier: measured on one subject, one board, one placement (chest). sit and stand are not
  separable with this sensor and placement and are one class. The walk/run boundary depends on the
  intensity of the gait. The tree uses `amag_max` (1.038 g) as its first split, so a single bump can
  look like walking (a tap test of the earlier 5-class tree: 4 of 60 windows judged walk; the 4-class
  tree was not tap-tested). The accelerometer scale is the nominal one, not calibrated.
- CNN (optional): only the boot-time self-test on 16 stored windows has run on the board; it is not
  in the live data path and was not tested on live recordings.
