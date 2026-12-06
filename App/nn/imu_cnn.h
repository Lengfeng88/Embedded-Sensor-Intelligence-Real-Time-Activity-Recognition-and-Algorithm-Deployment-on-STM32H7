#ifndef APP_NN_IMU_CNN_H
#define APP_NN_IMU_CNN_H
#include <stdint.h>
#include "classify/imu_window.h"
#ifdef __cplusplus
extern "C" {
#endif
/*
 * 1D CNN on the raw window (M6c).  tools/imu_cnn_cv.py trains it, tools/imu_cnn_export.py exports and
 * quantizes it, ST Edge AI Core generates the C code.  The generated code and the ST runtime library are
 * NOT in this repository (ST licence SLA0044, see README); CMake builds the ST part only when
 * ST_EDGEAI_DIR and ST_EDGEAI_GEN_DIR are given.
 *
 * Input of the network: (6, 200) int8, channel-major, per channel the window's mean removed, gyroscope
 * channels divided by 100 (as in imu_cnn_cv.py prep()), then quantized with the scale and zero point of
 * the model input.  imu_cnn_prepare() does that and does not depend on ST code.
 */
#define IMU_CNN_CH        6u
#define IMU_CNN_LEN       IMU_WIN_SIZE
#define IMU_CNN_GYRO_DIV  100.0f

/** window (oldest sample first, as the ring is read by imu_window_features) -> int8 input */
void imu_cnn_prepare(const imu_window_t *w, float scale, int zero_point, int8_t out[IMU_CNN_CH * IMU_CNN_LEN]);

#ifdef IMU_CNN_ST
/** @return 0 on success */
int imu_cnn_init(void);
/** @return class index, or -1 on error; cycles (DWT) of the preprocessing and of the network run */
int imu_cnn_classify(const imu_window_t *w, uint32_t *cyc_prep, uint32_t *cyc_run);
/** the network's last output (int8 logits) */
const int8_t *imu_cnn_output(void);
/** runs the stored windows of the self-test header once; result in the volatile g_cnn_selftest */
void imu_cnn_selftest(void);
#endif

#ifdef __cplusplus
}
#endif
#endif /* APP_NN_IMU_CNN_H */
