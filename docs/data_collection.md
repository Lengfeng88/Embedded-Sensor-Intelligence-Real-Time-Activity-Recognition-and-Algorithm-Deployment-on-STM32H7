# Collecting the real dataset

Everything before this was built and measured on simulated data (`tools/imu_sim.py`).  A simulated
session shows that the pipeline works; it says nothing about real activities.  This page is the
protocol for the real recordings, so that sessions are comparable and the evaluation means something.

## What is being recorded

Five activities, one label per recording: `still`, `sit`, `stand`, `walk`, `run`.

| Label | What to do | Notes |
|-------|------------|-------|
| `still` | the rig lies on a table, nobody touches it | also gives the gyro bias, see below |
| `sit` | seated, rig in a pocket or bag, normal small movements | no walking |
| `stand` | standing, rig in a pocket or bag | no walking |
| `walk` | normal pace on flat ground | |
| `run` | easy jog | check the clipping report: the gyro range is +-250 deg/s |

The rig is the STM32 board with the sensor, the Raspberry Pi and its power supply, all in one box
that moves together (the sensor cannot be unsoldered from the board).  The sensor therefore is not on a
limb but inside a pocket, a bag or a hand; what is recorded is "motion of a carried box", and every
statement about the results is about that, not about a sensor strapped to a body.

## How many sessions

At least **6 sessions per label, 90 to 120 s each**, so 30 sessions.  The numbers matter less than the
rules that make the sessions independent of each other:

* Take the rig out and put it back (a different orientation and position) between two sessions.
  The evaluation holds out whole sessions; if every session has the same mounting, it cannot tell you
  whether the model survives a different one.
* For `sit`, `stand`, `walk` and `run`, use at least two placements (for example 3 sessions in a pocket
  and 3 in a bag) and write the placement in the note.
* Spread the sessions over more than one sitting if you can (different day, different time).
* One person, one rig.  Say so wherever results are reported: the model is subject-dependent until
  more people have been recorded.

## Recording one session

On the Pi, in the repository (the recorder keeps running if the SSH connection drops):

```bash
tools/rec.sh walk 120 15 "pocket, screen side out"      # label, seconds, delay before it starts, note
```

The delay (15 s by default) is the time to close the box and get into position.  Do the activity for the
whole duration; the first and last seconds are cut off later.  `IMU_SUBJECT` sets the subject name
(default `kelvin`).  Every session ends with a line `recorder exit code: 0` in `data/rec_<label>.log`.

Afterwards, on the machine with numpy (copy the data over first):

```bash
rsync -av <pi>:~/projects/MPU6050_probe/data/ data/
for d in data/2026-*; do python3 tools/imu_convert.py "$d" --npz; done
python3 tools/imu_session_check.py data/2026-*
```

## Quality report

`tools/imu_session_check.py` prints one line per session and the reasons for each WARN or FAIL:

* **FAIL**: the recorder did not finish (`status` is not `complete`), or more than 1 % of events were lost.
* **WARN**: any lost event or CRC error, shorter than 60 s, a sample rate outside 99 to 101.5 Hz,
  samples at the sensor's rail (more than 0.5 %), or motion that does not fit the label (a `still` session
  whose gyro or |a| is not quiet, a `walk` or `run` session that barely moves).

A WARN does not delete a session; look at the reason and decide.  Redo a session that FAILs.

**Clipping on `run`.**  The first `run` recording (waist strap, jog) had the accelerometer on the +-2 g rail
in 7.9 % of samples, so the firmware now sets +-4 g (`MPU6050_ACCEL_FS_SEL` in `App/imu/mpu6050_cfg.h`;
the gyro stays at +-250 deg/s and did not clip).  The recorder stores the scale in `meta.json` and the
converter and the QC tool read it from there, so +-2 g sessions stay valid.  If a `run` session still reports
clipping at +-4 g, set `MPU6050_ACCEL_FS_SEL` to 2, reflash and record with `--accel-range-g 8`.
`rec.sh` uses the default (4); for another range set `IMU_ACCEL_RANGE_G`.

**Gyro bias.**  For real `still` sessions the report ends with the mean gyro reading in deg/s.  That is
the zero offset of this sensor; the algorithm stage uses it for calibration.

## Keep with the data

Nothing about the dataset is worth less than the note that says how it was recorded: placement,
orientation, surface, shoes, anything unusual.  `meta.json` keeps the label, subject, note and the
reception statistics of every session.  Recordings stay out of git (`data/` is in `.gitignore`).
