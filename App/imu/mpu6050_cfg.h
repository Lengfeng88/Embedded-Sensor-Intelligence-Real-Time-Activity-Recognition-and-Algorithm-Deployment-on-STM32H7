#ifndef APP_IMU_MPU6050_CFG_H
#define APP_IMU_MPU6050_CFG_H

/* Sensor ranges: the single place the accelerometer scale is defined.
 * No HAL include, so the classifier and the host tests can use it too.
 *
 * MPU6050_ACCEL_FS_SEL  ACCEL_CONFIG AFS_SEL: 0 = +-2 g, 1 = +-4 g, 2 = +-8 g, 3 = +-16 g
 * Sensitivity is 16384 >> AFS_SEL LSB/g.
 *
 * Waist-worn running reaches more than 2 g (7.9 % of the samples of a first run recording
 * were on the +-2 g rail), so +-4 g is the default.  When you change this, pass the matching
 * --accel-range-g to tools/imu_record.py (it is stored in meta.json). */
#ifndef MPU6050_ACCEL_FS_SEL
#define MPU6050_ACCEL_FS_SEL   1
#endif

#if (MPU6050_ACCEL_FS_SEL < 0) || (MPU6050_ACCEL_FS_SEL > 3)
#error "MPU6050_ACCEL_FS_SEL must be 0..3"
#endif

#define MPU6050_ACCEL_LSB_PER_G   (16384 >> MPU6050_ACCEL_FS_SEL)
#define MPU6050_GYRO_LSB_PER_DPS  131      /* gyro stays at the reset range, +-250 deg/s */

#endif
