#include "nn/imu_cnn.h"
#include <math.h>

void imu_cnn_prepare(const imu_window_t *w, float scale, int zero_point, int8_t out[IMU_CNN_CH * IMU_CNN_LEN])
{
    for (unsigned c = 0; c < IMU_CNN_CH; c++) {
        float sum = 0.0f;
        for (unsigned i = 0; i < IMU_CNN_LEN; i++) sum += w->buf[i][c];
        const float mean = sum / (float)IMU_CNN_LEN;
        const float mul = (c >= 3u ? 1.0f / IMU_CNN_GYRO_DIV : 1.0f) / scale;
        int8_t *o = out + c * IMU_CNN_LEN;
        for (unsigned i = 0; i < IMU_CNN_LEN; i++) {
            const float *s = w->buf[(w->head + i) % IMU_CNN_LEN];
            int q = (int)floorf((s[c] - mean) * mul + 0.5f) + zero_point;
            o[i] = (int8_t)(q > 127 ? 127 : (q < -128 ? -128 : q));
        }
    }
}
